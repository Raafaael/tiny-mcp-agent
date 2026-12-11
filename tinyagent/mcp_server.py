"""Servidor MCP (stdio) que expõe o ambiente simulado.

Cada ferramenta declara inputSchema E outputSchema, e devolve structuredContent:
é isso que permite ao agente validar referências como {{s1.commits[0].hash}}.

    python -m tinyagent.mcp_server --seed 7 [--template open_pr_current]

Também funciona em qualquer cliente MCP (Claude Desktop, Claude Code, VS Code, MCP Inspector).
"""
from __future__ import annotations

import argparse
import json
import random

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from .env import TOOLS, DevEnv
from .schema import ToolError


def build_server(env: DevEnv) -> Server:
    """API do SDK MCP 2.x: handlers registrados no construtor."""

    async def on_list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=s.name, title=f"{s.server}: {s.name}", description=s.description,
                       input_schema=s.input_schema(), output_schema=s.output_schema())
            for s in TOOLS.values()])

    async def on_call_tool(ctx, params) -> types.CallToolResult:
        try:
            out = env.call(params.name, params.arguments or {})
        except ToolError as e:
            return types.CallToolResult(content=[types.TextContent(type="text", text=str(e))], is_error=True)
        return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(out, ensure_ascii=False))],
                                    structured_content=out)

    return Server("devsim", on_list_tools=on_list_tools, on_call_tool=on_call_tool)


def make_env(seed: int, template: str | None) -> DevEnv:
    env = DevEnv(seed)
    if template:
        from .tasks import TEMPLATES

        TEMPLATES[template].setup(env, random.Random(f"{seed}-{template}"))
    return env


async def _main(seed: int, template: str | None):
    server = build_server(make_env(seed, template))
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--template", default=None, help="prepara as pré-condições de um template de tarefa")
    a = ap.parse_args()
    anyio.run(_main, a.seed, a.template)
