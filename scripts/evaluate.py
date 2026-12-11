"""Avalia o agente: sucesso = estado final do ambiente confere com o pedido.

Exemplos:
  python scripts/evaluate.py --name base-zero --no-traj --no-tool-rag
  python scripts/evaluate.py --name lora --adapter checkpoints/lora
"""
import argparse
import collections
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tinyagent.agent import Agent, AgentConfig  # noqa: E402
from tinyagent.env import TOOLS  # noqa: E402
from tinyagent.model import Planner  # noqa: E402
from tinyagent.retrieval import Embedder, TrajectoryMemory  # noqa: E402
from tinyagent.tasks import TEMPLATES, build_task_env  # noqa: E402


class EnvBackend:
    def __init__(self, env):
        self.env = env

    def call(self, name, args):
        return self.env.call(name, args)


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=0, help="0 = todas")
    ap.add_argument("--no-traj", action="store_true")
    ap.add_argument("--no-tool-rag", action="store_true")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--k-examples", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--vram-fraction", type=float, default=0.7)
    a = ap.parse_args()
    import torch

    if torch.cuda.is_available():  # evita o "transbordo" silencioso da VRAM no Windows (WDDM)
        torch.cuda.set_per_process_memory_fraction(a.vram_fraction)

    tasks = load(f"data/{a.split}.jsonl")
    if a.n:
        tasks = tasks[: a.n]
    embedder = Embedder()
    memory = None if a.no_traj else TrajectoryMemory(load("data/train.jsonl"), embedder)
    cfg = AgentConfig(use_tool_rag=not a.no_tool_rag, use_traj_rag=not a.no_traj, rounds=a.rounds, k_examples=a.k_examples)
    agent = Agent(Planner(adapter=a.adapter, batch_size=a.batch_size), embedder, TOOLS, memory, cfg)

    envs = [build_task_env(t) for t in tasks]
    t0 = time.time()
    outs = agent.run_batch([t["request"] for t in tasks], [EnvBackend(e) for e, _ in envs], verbose=True)
    secs = time.time() - t0

    rows, by_steps, by_tpl = [], collections.defaultdict(list), collections.defaultdict(list)
    first_try = recall = 0
    for t, (env, slots), o in zip(tasks, envs, outs):
        success = bool(o.ok and TEMPLATES[t["template"]].verify(env, o.answer, slots))
        gold_tools = {s["tool"] for s in t["plan"]["steps"]}
        recall += len(gold_tools & set(o.tools_shown)) / len(gold_tools)
        first_try += int(success and o.attempts == 1)
        by_steps[t["n_steps"]].append(success)
        by_tpl[t["template"]].append(success)
        rows.append({"id": t["id"], "template": t["template"], "n_steps": t["n_steps"], "request": t["request"],
                     "success": success, "exec_ok": o.ok, "attempts": o.attempts, "error": o.error,
                     "plan": o.plan_text, "gold": t["plan"], "answer": (o.answer or "")[:200]})

    n = len(tasks)
    multi = [r["success"] for r in rows if r["n_steps"] >= 2]
    summary = {
        "name": a.name, "split": a.split, "n": n, "adapter": a.adapter,
        "tool_rag": not a.no_tool_rag, "traj_rag": not a.no_traj, "rounds": a.rounds,
        "success": round(sum(r["success"] for r in rows) / n, 4),
        "multi_step_success": round(sum(multi) / max(1, len(multi)), 4),
        "first_try_success": round(first_try / n, 4),
        "tool_recall": round(recall / n, 4),
        "by_steps": {k: {"n": len(v), "success": round(sum(v) / len(v), 4)} for k, v in sorted(by_steps.items())},
        "by_template": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_tpl.items())},
        "seconds": round(secs, 1), "sec_per_task": round(secs / n, 3),
    }
    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
