"""Demo ponta a ponta via MCP de verdade: sobe o servidor devsim por stdio, descobre as
ferramentas com list_tools e deixa o modelo pequeno planejar e executar.

  python scripts/demo_mcp.py --adapter checkpoints/lora --task 5
  python scripts/demo_mcp.py --adapter checkpoints/lora --seed 42 --request "Cria a branch fix/demo e muda pra ela"
"""
import argparse
import json
import pathlib
import sys
import textwrap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tinyagent.agent import Agent, AgentConfig  # noqa: E402
from tinyagent.mcp_client import devsim_backend  # noqa: E402
from tinyagent.model import Planner  # noqa: E402
from tinyagent.retrieval import Embedder, TrajectoryMemory  # noqa: E402
from tinyagent.tasks import TEMPLATES, build_task_env  # noqa: E402


def short(v, n=90):
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= n else s[: n - 3] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--task", type=int, default=None, help="índice em data/test.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--request", default=None)
    a = ap.parse_args()

    task = None
    if a.task is not None:
        task = [json.loads(l) for l in open(f"data/{a.split}.jsonl", encoding="utf-8")][a.task]
        request, seed, tpl = task["request"], task["seed"], task["template"]
    else:
        request, seed, tpl = a.request, a.seed, None

    backend = devsim_backend(seed, tpl)
    print(f"servidor MCP 'devsim' conectado: {len(backend.tools)} ferramentas via list_tools")
    embedder = Embedder()
    memory = TrajectoryMemory([json.loads(l) for l in open("data/train.jsonl", encoding="utf-8")], embedder)
    agent = Agent(Planner(adapter=a.adapter), embedder, backend.tools, memory, AgentConfig())
    try:
        out = agent.run(request, backend)
    finally:
        backend.close()

    print(f"\nPedido: {request}")
    print(f"Ferramentas no prompt: {', '.join(out.tools_shown)}")
    print(f"Plano ({out.attempts} tentativa(s)):\n  {out.plan_text}")
    print("Execução:")
    for st in out.trace:
        status = short(st["result"]) if st["ok"] else "ERRO: " + st["error"]
        print(f"  {st['id']} {st['tool']}({short(st['args'], 70)})\n      -> {status}")
    if out.answer:
        print("Resposta:\n" + textwrap.indent(out.answer, "  "))
    if not out.ok:
        print(f"Falhou: {out.error}")
    if task:  # reexecuta o trace no ambiente local idêntico e confere o estado final
        env, slots = build_task_env(task)
        for st in out.trace:
            if st["ok"]:
                env.call(st["tool"], st["args"])
        print("Verificação de estado:", "OK" if out.ok and TEMPLATES[tpl].verify(env, out.answer, slots) else "FALHOU")


if __name__ == "__main__":
    main()
