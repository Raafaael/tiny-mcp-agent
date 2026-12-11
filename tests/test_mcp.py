"""Integração MCP: o plano de referência executado via stdio dá o mesmo resultado que em processo."""
from tinyagent.env import TOOLS
from tinyagent.mcp_client import devsim_backend
from tinyagent.plan import execute, validate_plan
from tinyagent.tasks import TEMPLATES, build_task_env, make_task


def test_mcp_roundtrip_matches_in_process():
    task = make_task(11, "pr_with_reviewer", "test")
    backend = devsim_backend(task["seed"], task["template"])
    try:
        assert set(backend.tools) == set(TOOLS)
        # specs reconstruídas a partir de inputSchema/outputSchema validam o mesmo plano
        assert validate_plan(dict(task["plan"]), backend.tools) == []
        res = execute(task["plan"], backend)
        assert res.ok, res.error
    finally:
        backend.close()
    env, slots = build_task_env(task)
    for st in res.trace:
        env.call(st["tool"], st["args"])
    assert TEMPLATES[task["template"]].verify(env, res.answer, slots)


def test_mcp_tool_error_is_reported():
    backend = devsim_backend(3)
    try:
        res = execute({"steps": [{"id": "s1", "tool": "git_checkout", "args": {"branch": "nao-existe"}}]}, backend)
        assert not res.ok and "não existe" in res.error
    finally:
        backend.close()
