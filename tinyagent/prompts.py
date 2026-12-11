"""Montagem do prompt: ferramentas recuperadas + trajetórias parecidas + pedido."""
from __future__ import annotations

from .env import ToolSpec
from .plan import dumps_plan

SYSTEM = (
    "Você é um agente que resolve pedidos chamando ferramentas MCP. "
    "Responda APENAS com um JSON no formato "
    '{"steps": [{"id": "s1", "tool": "<ferramenta>", "args": {...}}, ...], "answer": "<opcional>"}. '
    "Para usar o resultado de um passo anterior, escreva {{sN.campo}}, por exemplo {{s1.commits[0].hash}}; "
    "nunca invente valores que só uma ferramenta pode dar. "
    "Use só as ferramentas listadas e os campos de saída mostrados. "
    "Use \"answer\" apenas quando o pedido for uma pergunta."
)


def tool_line(spec: ToolSpec) -> str:
    return f"- {spec.signature()}  # {spec.short_doc()}"


def build_messages(request: str, tools: list[ToolSpec], examples: list[dict], feedback: str | None = None) -> list[dict]:
    parts = ["Ferramentas:", *[tool_line(t) for t in tools]]
    if examples:
        parts.append("\nExemplos resolvidos:")
        for ex in examples:
            parts.append(f"Pedido: {ex['request']}\nPlano: {dumps_plan(ex['plan'])}")
    parts.append(f"\nPedido: {request}")
    if feedback:
        parts.append(f"Atenção, a tentativa anterior falhou: {feedback}")
    parts.append("Plano:")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(parts)}]
