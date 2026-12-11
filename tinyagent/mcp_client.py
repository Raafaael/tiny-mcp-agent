"""Cliente MCP síncrono para o executor do agente.

- Lê as ferramentas do servidor (list_tools) e converte inputSchema/outputSchema
  em ToolSpecs: o agente não precisa conhecer as ferramentas de antemão.
- call() chama a ferramenta e devolve structuredContent.

Uma thread mantém o loop asyncio com a sessão aberta; o executor (síncrono) só chama .call().
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .env import REQ, ToolSpec
from .schema import ToolError, coerce


def _dsl(schema: dict) -> Any:
    t = schema.get("type")
    if t == "string":
        return "str"
    if t == "integer":
        return "int"
    if t == "boolean":
        return "bool"
    if t == "array":
        return [_dsl(schema.get("items", {"type": "string"}))]
    if t == "object":
        return {k: _dsl(v) for k, v in schema.get("properties", {}).items()}
    return "str"


def spec_from_mcp(tool) -> ToolSpec:
    inp = tool.input_schema or {}
    req = set(inp.get("required", []))
    params = {}
    for p, s in inp.get("properties", {}).items():
        default = REQ if p in req else s.get("default")
        params[p] = (_dsl(s), s.get("description", ""), default)
    returns = _dsl(tool.output_schema) if tool.output_schema else {"result": "str"}
    server = (tool.title or "mcp").split(":")[0]
    return ToolSpec(tool.name, server, tool.description or "", params, returns, fn=None)


class MCPBackend:
    def __init__(self, command: str, args: list[str], cwd: str | None = None):
        self._params = StdioServerParameters(command=command, args=args, cwd=cwd)
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._err: BaseException | None = None
        self._thread = threading.Thread(target=self._loop.run_until_complete, args=(self._serve(),), daemon=True)
        self._thread.start()
        self._ready.wait(60)
        if self._err:
            raise self._err

    async def _serve(self):
        self._stop = asyncio.Event()
        try:
            async with stdio_client(self._params) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    self.session = session
                    self.tools = {t.name: spec_from_mcp(t) for t in (await session.list_tools()).tools}
                    self._ready.set()
                    await self._stop.wait()
        except BaseException as e:  # noqa: BLE001
            self._err = e
            self._ready.set()

    def call(self, name: str, args: dict) -> dict:
        spec = self.tools.get(name)
        if spec is None:
            raise ToolError(f"ferramenta '{name}' não existe")
        args = {k: (coerce(spec.params[k][0], v, k) if k in spec.params and v is not None else v)
                for k, v in (args or {}).items()}
        fut = asyncio.run_coroutine_threadsafe(self.session.call_tool(name, args), self._loop)
        res = fut.result(60)
        if res.is_error:
            msg = " ".join(getattr(c, "text", "") for c in res.content).strip()
            raise ToolError(msg or "erro na ferramenta")
        if res.structured_content is not None:
            return res.structured_content
        return json.loads(res.content[0].text)

    def close(self):
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(10)


def devsim_backend(seed: int, template: str | None = None) -> MCPBackend:
    args = ["-m", "tinyagent.mcp_server", "--seed", str(seed)]
    if template:
        args += ["--template", template]
    return MCPBackend(sys.executable, args, cwd=str(Path(__file__).resolve().parents[1]))
