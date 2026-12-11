"""RAG em duas camadas: índice de ferramentas e memória de trajetórias resolvidas."""
from __future__ import annotations

import numpy as np

from .env import ToolSpec
from .schema import render

EMBED_MODEL = "intfloat/multilingual-e5-small"


class Embedder:
    def __init__(self, model_id: str = EMBED_MODEL, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_id, device=device)

    def _enc(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=128,
                                 convert_to_numpy=True, show_progress_bar=False)

    def queries(self, texts: list[str]) -> np.ndarray:
        return self._enc(["query: " + t for t in texts])

    def passages(self, texts: list[str]) -> np.ndarray:
        return self._enc(["passage: " + t for t in texts])


def tool_text(spec: ToolSpec) -> str:
    return (f"{spec.name.replace('_', ' ')} ({spec.server}): {spec.description} "
            f"Inputs: {', '.join(spec.params) or 'none'}. Outputs: {render(spec.returns)}")


class ToolIndex:
    def __init__(self, specs: list[ToolSpec], embedder: Embedder):
        self.specs = specs
        self.names = [s.name for s in specs]
        self.vecs = embedder.passages([tool_text(s) for s in specs])

    def search(self, qvec: np.ndarray, k: int) -> list[str]:
        scores = self.vecs @ qvec
        return [self.names[i] for i in np.argsort(-scores)[:k]]


def plan_shape(plan: dict) -> tuple:
    return tuple(st["tool"] for st in plan["steps"])


class TrajectoryMemory:
    """Pedidos já resolvidos (pedido -> plano). Cresce com o uso: add() guarda sucessos verificados."""

    def __init__(self, items: list[dict], embedder: Embedder):
        self.embedder = embedder
        self.items = list(items)
        self.vecs = embedder.queries([it["request"] for it in items]) if items else np.zeros((0, 384), dtype=np.float32)

    def add(self, item: dict, vec: np.ndarray | None = None):
        vec = self.embedder.queries([item["request"]])[0] if vec is None else vec
        self.items.append(item)
        self.vecs = np.vstack([self.vecs, vec[None, :]])

    def search(self, qvec: np.ndarray, k: int, exclude_id: str | None = None, max_same_shape: int = 2,
               exclude_fn=None) -> list[dict]:
        if not self.items:
            return []
        order = np.argsort(-(self.vecs @ qvec))
        out, shapes = [], {}
        for i in order[: 400]:
            it = self.items[i]
            if exclude_id is not None and it.get("id") == exclude_id:
                continue
            if exclude_fn is not None and exclude_fn(it):
                continue
            sh = plan_shape(it["plan"])
            if shapes.get(sh, 0) >= max_same_shape:
                continue
            shapes[sh] = shapes.get(sh, 0) + 1
            out.append(it)
            if len(out) == k:
                break
        return out
