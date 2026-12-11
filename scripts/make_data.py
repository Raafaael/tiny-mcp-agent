"""Gera os conjuntos de tarefas.

train   : templates principais, frases de treino, seeds 0..           (memória de trajetórias + fine-tuning)
test    : templates principais, frases EXCLUSIVAS de teste, seeds 100000..  (métrica principal)
heldout : templates que nunca aparecem no treino nem na memória, seeds 200000..  (generalização)
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tinyagent.tasks import generate, heldout_templates, main_templates  # noqa: E402


def dump(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} tarefas")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--test", type=int, default=400)
    ap.add_argument("--heldout", type=int, default=160)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    dump(out / "train.jsonl", generate("train", a.train, 0, main_templates()))
    dump(out / "test.jsonl", generate("test", a.test, 100_000, main_templates()))
    dump(out / "heldout.jsonl", generate("heldout", a.heldout, 200_000, heldout_templates()))
