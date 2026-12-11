"""Mini-DSL de tipos usada para descrever entradas e saídas das ferramentas.

"str" | "int" | "bool"      -> tipos simples
["str"]                     -> lista de strings
{"a": "str", "b": ["int"]}  -> objeto com campos
"""
from __future__ import annotations

from typing import Any


class ToolError(Exception):
    """Erro devolvido por uma ferramenta (argumento inválido, recurso inexistente...)."""


_JSON = {"str": "string", "int": "integer", "bool": "boolean"}


def to_json_schema(spec: Any) -> dict:
    if isinstance(spec, str):
        return {"type": _JSON[spec]}
    if isinstance(spec, list):
        return {"type": "array", "items": to_json_schema(spec[0])}
    if isinstance(spec, dict):
        return {
            "type": "object",
            "properties": {k: to_json_schema(v) for k, v in spec.items()},
            "required": list(spec),
        }
    raise TypeError(f"spec inválida: {spec!r}")


def render(spec: Any) -> str:
    """Forma compacta usada no prompt: {commits: [{hash, message, author, date}]}"""
    if isinstance(spec, str):
        return spec
    if isinstance(spec, list):
        return "[" + render(spec[0]) + "]"
    parts = []
    for k, v in spec.items():
        parts.append(k if isinstance(v, str) else f"{k}: {render(v)}")
    return "{" + ", ".join(parts) + "}"


def coerce(spec: Any, value: Any, where: str) -> Any:
    """Confere o tipo de um valor; aceita "42" como inteiro."""
    if spec == "str":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        if not isinstance(value, str):
            raise ToolError(f"'{where}' deve ser texto")
        return value
    if spec == "int":
        if isinstance(value, bool):
            raise ToolError(f"'{where}' deve ser inteiro")
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.strip().lstrip("#").isdigit():
            return int(value.strip().lstrip("#"))
        raise ToolError(f"'{where}' deve ser inteiro")
    if spec == "bool":
        if not isinstance(value, bool):
            raise ToolError(f"'{where}' deve ser booleano")
        return value
    if isinstance(spec, list):
        if not isinstance(value, list):
            raise ToolError(f"'{where}' deve ser uma lista")
        return [coerce(spec[0], v, f"{where}[{i}]") for i, v in enumerate(value)]
    raise TypeError(spec)


def walk(spec: Any, path: list) -> Any:
    """Segue um caminho (["commits", 0, "hash"]) num spec de saída; devolve o spec final."""
    cur = spec
    for tok in path:
        if isinstance(tok, int):
            if not isinstance(cur, list):
                raise KeyError(f"[{tok}] usado em algo que não é lista")
            cur = cur[0]
        else:
            if not isinstance(cur, dict) or tok not in cur:
                raise KeyError(f"campo '{tok}' não existe")
            cur = cur[tok]
    return cur
