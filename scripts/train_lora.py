"""Fine-tuning LoRA do Qwen3-0.6B em trajetórias verificadas (destilação de comportamento de agente).

O prompt de treino é montado exatamente como na inferência: ferramentas recuperadas +
trajetórias parecidas da memória (excluindo a própria tarefa). A loss é calculada só nos
tokens do plano, e o lm_head só é aplicado nessas posições (economiza ~3 GB de VRAM).
"""
import argparse
import json
import math
import pathlib
import random
import sys
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tinyagent.agent import Agent, AgentConfig  # noqa: E402
from tinyagent.env import TOOLS  # noqa: E402
from tinyagent.model import BASE_MODEL  # noqa: E402
from tinyagent.plan import dumps_plan  # noqa: E402
from tinyagent.prompts import build_messages  # noqa: E402
from tinyagent.retrieval import Embedder, TrajectoryMemory  # noqa: E402


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def build_examples(tasks, agent, tok, rng, p_no_examples, p_leave_phrasing, p_leave_template, p_shuffle):
    """Simula no treino o ruído de recuperação do teste:
    - leave-phrasing-out: a memória não tem a mesma frase (como no teste, que só tem frases novas);
    - leave-template-out: a memória não tem nenhuma tarefa do mesmo tipo (o modelo planeja sozinho);
    - ordem dos exemplos embaralhada, para a posição não virar atalho."""
    qvecs = agent.embedder.queries([t["request"] for t in tasks])
    out, modes = [], {"normal": 0, "phrasing": 0, "template": 0, "none": 0}
    for t, q in zip(tasks, qvecs):
        r = rng.random()
        k, excl, mode = agent.cfg.k_examples, None, "normal"
        if r < p_no_examples:
            k, mode = 0, "none"
        elif r < p_no_examples + p_leave_template:
            excl, mode = (lambda it, t=t: it["template"] == t["template"]), "template"
        elif r < p_no_examples + p_leave_template + p_leave_phrasing:
            excl, mode = (lambda it, t=t: it["template"] == t["template"] and it["phrasing"] == t["phrasing"]), "phrasing"
        modes[mode] += 1
        gold = [s["tool"] for s in t["plan"]["steps"]]
        tools, examples = agent.context(t["request"], q, exclude_id=t["id"], force_tools=gold, k_examples=k, exclude_fn=excl)
        if rng.random() < p_shuffle:
            examples = examples[:]
            rng.shuffle(examples)
        prompt = tok.apply_chat_template(build_messages(t["request"], tools, examples), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(dumps_plan(t["plan"]) + "<|im_end|>", add_special_tokens=False)["input_ids"]
        out.append((p_ids, t_ids))
    print("modos de recuperação no treino:", modes)
    return out


def batches(examples, bs, rng):
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]) + len(examples[i][1]))
    chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    rng.shuffle(chunks)
    return chunks


def collate(examples, idx, pad_id, device):
    seqs = [examples[i][0] + examples[i][1] for i in idx]
    labs = [[-100] * len(examples[i][0]) + examples[i][1] for i in idx]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
    lab = torch.full((len(idx), L), -100, dtype=torch.long)
    am = torch.zeros((len(idx), L), dtype=torch.long)
    for j, (s, l) in enumerate(zip(seqs, labs)):
        ids[j, :len(s)] = torch.tensor(s)
        lab[j, :len(l)] = torch.tensor(l)
        am[j, :len(s)] = 1
    return ids.to(device), am.to(device), lab.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="checkpoints/lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--p-no-examples", type=float, default=0.10)
    ap.add_argument("--p-leave-phrasing", type=float, default=0.50)
    ap.add_argument("--p-leave-template", type=float, default=0.20)
    ap.add_argument("--p-shuffle", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--vram-fraction", type=float, default=0.6)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    # No Windows (WDDM), passar da VRAM não dá OOM: o driver usa a RAM do sistema e o treino fica ~4x
    # mais lento. Limitar a fração faz o alocador do PyTorch liberar cache antes disso.
    torch.cuda.set_per_process_memory_fraction(a.vram_fraction)

    tasks = load("data/train.jsonl")
    embedder = Embedder()
    memory = TrajectoryMemory(tasks, embedder)
    agent = Agent(None, embedder, TOOLS, memory, AgentConfig())
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    train = tasks[: a.n] if a.n else tasks
    examples = build_examples(train, agent, tok, rng, a.p_no_examples, a.p_leave_phrasing, a.p_leave_template, a.p_shuffle)
    lens = [len(p) + len(t) for p, t in examples]
    print(f"{len(examples)} exemplos | tokens médios {sum(lens) / len(lens):.0f} | máx {max(lens)}")

    # use_kernels=False: não baixar kernels compilados do Hub (transformers 5.x faz isso no .train())
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, use_kernels=False).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    base = model.get_base_model()

    steps_per_epoch = math.ceil(len(examples) / a.bs)
    total = int(steps_per_epoch * a.epochs)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, min(30, total // 10), total)

    model.train()
    step, t0, run_loss = 0, time.time(), 0.0
    while step < total:
        for idx in batches(examples, a.bs, rng):
            if step >= total:
                break
            ids, am, lab = collate(examples, idx, tok.pad_token_id, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = base.model(input_ids=ids, attention_mask=am).last_hidden_state
                tgt = lab[:, 1:]
                mask = tgt != -100
                logits = base.lm_head(h[:, :-1][mask]).float()
            loss = F.cross_entropy(logits, tgt[mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run_loss += loss.item()
            if step % 25 == 0 or step == total:
                el = time.time() - t0
                print(f"passo {step}/{total} | loss {run_loss / 25:.4f} | {el / 60:.1f} min | eta {(total - step) * el / step / 60:.1f} min", flush=True)
                run_loss = 0.0
            if a.save_every and step % a.save_every == 0 and step < total:
                model.save_pretrained(f"{a.out}-step{step}")
                print(f"checkpoint salvo: {a.out}-step{step}", flush=True)
    pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out)
    print(f"adaptador salvo em {a.out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
