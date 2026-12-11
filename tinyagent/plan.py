"""Planos com referências: parsing, validação estática e execução.

Formato:
{"steps": [{"id": "s1", "tool": "git_log", "args": {"max_count": 1}},
           {"id": "s2", "tool": "git_show", "args": {"revision": "{{s1.commits[0].hash}}"}}],
 "answer": "{{s2.files}}"}

O modelo nunca copia valores entre passos: ele escreve {{sN.caminho}} e o executor
resolve. Antes de executar qualquer coisa, o plano inteiro é validado contra os
esquemas de entrada e saída das ferramentas.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from .env import REQ
from .schema import ToolError, coerce, walk

REF_RE = re.compile(r"\{\{\s*(s\d+)((?:\.[A-Za-z_]\w*|\[\d+\])*)\s*\}\}")
TOK_RE = re.compile(r"\.([A-Za-z_]\w*)|\[(\d+)\]")


class PlanError(Exception):
    pass


class Backend(Protocol):
    def call(self, name: str, args: dict) -> dict: ...


def dumps_plan(plan: dict) -> str:
    return json.dumps(plan, ensure_ascii=False, separators=(", ", ": "))


def parse_plan(text: str) -> dict:
    start = text.find("{")
    if start < 0:
        raise PlanError("a resposta não contém JSON")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as e:
        raise PlanError(f"JSON inválido: {e.msg}") from None
    if not isinstance(obj, dict) or not isinstance(obj.get("steps"), list) or not obj["steps"]:
        raise PlanError("o JSON precisa ter uma lista 'steps' não vazia")
    for st in obj["steps"]:
        if not isinstance(st, dict) or not isinstance(st.get("tool"), str):
            raise PlanError("cada passo precisa de 'tool'")
        st.setdefault("args", {})
        if not isinstance(st["args"], dict):
            raise PlanError("'args' precisa ser um objeto")
    if "answer" in obj and obj["answer"] is not None and not isinstance(obj["answer"], str):
        obj["answer"] = json.dumps(obj["answer"], ensure_ascii=False)
    return obj


def _path(path_str: str) -> list:
    return [m.group(1) if m.group(1) is not None else int(m.group(2)) for m in TOK_RE.finditer(path_str)]


def _refs(value: Any):
    if isinstance(value, str):
        for m in REF_RE.finditer(value):
            yield m.group(1), m.group(2)
    elif isinstance(value, list):
        for v in value:
            yield from _refs(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _refs(v)


def validate_plan(plan: dict, tools: dict) -> list[str]:
    """Erros estáticos: ferramenta inexistente, argumento faltando, referência inválida..."""
    errors: list[str] = []
    seen: dict[str, Any] = {}  # id -> spec de saída
    for i, st in enumerate(plan["steps"], 1):
        sid = st.get("id") or f"s{i}"
        st["id"] = sid
        spec = tools.get(st["tool"])
        if spec is None:
            errors.append(f"{sid}: ferramenta '{st['tool']}' não existe")
            seen[sid] = None
            continue
        args = st["args"]
        for a in args:
            if a not in spec.params:
                errors.append(f"{sid}: '{st['tool']}' não tem o argumento '{a}'")
        for p, (typ, _d, default) in spec.params.items():
            if default is REQ and p not in args:
                errors.append(f"{sid}: falta o argumento obrigatório '{p}' em {st['tool']}")
            if p in args and not any(True for _ in _refs(args[p])):
                try:
                    coerce(typ, args[p], p)
                except ToolError as e:
                    errors.append(f"{sid}: {e}")
        for ref_id, path_str in _refs(args):
            errors += _check_ref(sid, ref_id, path_str, seen)
        seen[sid] = spec.returns
    if plan.get("answer"):
        for ref_id, path_str in _refs(plan["answer"]):
            errors += _check_ref("answer", ref_id, path_str, seen)
    return errors


def _check_ref(where, ref_id, path_str, seen) -> list[str]:
    if ref_id not in seen:
        return [f"{where}: referência a '{ref_id}', que não é um passo anterior"]
    if seen[ref_id] is None:
        return []
    try:
        walk(seen[ref_id], _path(path_str))
    except KeyError as e:
        return [f"{where}: '{{{{{ref_id}{path_str}}}}}' inválido: {e.args[0]}"]
    return []


def get_path(obj: Any, path: list) -> Any:
    cur = obj
    for tok in path:
        if isinstance(tok, int):
            if not isinstance(cur, list) or tok >= len(cur):
                raise ToolError(f"índice [{tok}] fora da lista (tamanho {len(cur) if isinstance(cur, list) else 0})")
            cur = cur[tok]
        else:
            if not isinstance(cur, dict) or tok not in cur:
                raise ToolError(f"campo '{tok}' ausente no resultado")
            cur = cur[tok]
    return cur


def _to_text(v: Any) -> str:
    if isinstance(v, list):
        return ", ".join(_to_text(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def resolve(value: Any, results: dict[str, Any]) -> Any:
    if isinstance(value, str):
        m = REF_RE.fullmatch(value.strip())
        if m:
            return copy.deepcopy(get_path(results[m.group(1)], _path(m.group(2))))
        return REF_RE.sub(lambda mm: _to_text(get_path(results[mm.group(1)], _path(mm.group(2)))), value)
    if isinstance(value, list):
        return [resolve(v, results) for v in value]
    if isinstance(value, dict):
        return {k: resolve(v, results) for k, v in value.items()}
    return value


@dataclass
class ExecResult:
    ok: bool
    answer: str | None = None
    error: str | None = None
    failed_step: str | None = None
    trace: list[dict] = field(default_factory=list)  # passos executados com args resolvidos e resultado


def execute(plan: dict, backend: Backend, previous: list[dict] | None = None) -> ExecResult:
    """Executa o plano. `previous` = trace de uma tentativa anterior no MESMO ambiente:
    o prefixo idêntico (mesma ferramenta + mesmos args resolvidos) é reaproveitado em vez de
    reexecutado, para não repetir efeitos colaterais ao corrigir um plano."""
    results: dict[str, Any] = {}
    trace: list[dict] = []
    prev = list(previous or [])
    reuse = True
    for i, st in enumerate(plan["steps"]):
        sid = st["id"]
        try:
            args = resolve(st["args"], results)
        except ToolError as e:
            return ExecResult(False, error=f"{sid}: {e}", failed_step=sid, trace=trace)
        if reuse and i < len(prev) and prev[i]["tool"] == st["tool"] and prev[i]["args"] == args and prev[i]["ok"]:
            res = prev[i]["result"]
        else:
            reuse = False
            try:
                res = backend.call(st["tool"], args)
            except ToolError as e:
                trace.append({"id": sid, "tool": st["tool"], "args": args, "ok": False, "error": str(e)})
                return ExecResult(False, error=f"{sid} ({st['tool']}): {e}", failed_step=sid, trace=trace)
        results[sid] = res
        trace.append({"id": sid, "tool": st["tool"], "args": args, "ok": True, "result": res})
    answer = None
    if plan.get("answer"):
        try:
            answer = resolve(plan["answer"], results)
            answer = answer if isinstance(answer, str) else _to_text(answer)
        except ToolError as e:
            return ExecResult(False, error=f"answer: {e}", trace=trace)
    return ExecResult(True, answer=answer, trace=trace)
