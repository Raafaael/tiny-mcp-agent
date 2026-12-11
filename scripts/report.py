"""Junta results/*.json numa tabela Markdown (usada no README)."""
import json
import pathlib
import sys

ORDER = sys.argv[1:] or None


def pct(x):
    return f"{100 * x:.1f}%"


rows = []
for p in sorted(pathlib.Path("results").glob("*.json")):
    s = json.loads(p.read_text(encoding="utf-8"))["summary"]
    rows.append(s)
if ORDER:
    rows = [r for name in ORDER for r in rows if r["name"] == name]

print("| Configuração | Split | Sucesso (2–4 passos) | 2 passos | 3 passos | 4 passos | De primeira | s/tarefa |")
print("|---|---|---|---|---|---|---|---|")
for s in rows:
    bs = s["by_steps"]
    get = lambda k: pct(bs[k]["success"]) if k in bs else "–"  # noqa: E731
    print(f"| {s['name']} | {s['split']} (n={s['n']}) | **{pct(s['multi_step_success'])}** | {get('2')} | {get('3')} | {get('4')} "
          f"| {pct(s['first_try_success'])} | {s['sec_per_task']} |")
