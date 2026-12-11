"""O plano de referência de cada template precisa passar no verificador; planos errados não."""
import pytest

from tinyagent.env import TOOLS
from tinyagent.plan import execute, parse_plan, validate_plan, dumps_plan
from tinyagent.tasks import TEMPLATES, build_task_env, make_task


class EnvBackend:
    def __init__(self, env):
        self.env = env

    def call(self, name, args):
        return self.env.call(name, args)


@pytest.mark.parametrize("tpl", sorted(TEMPLATES))
def test_gold_plans_pass(tpl):
    ok = 0
    for seed in range(60):
        task = make_task(seed, tpl, "train")
        if task is None:
            continue
        plan = parse_plan(dumps_plan(task["plan"]))
        assert validate_plan(plan, TOOLS) == [], (tpl, validate_plan(plan, TOOLS))
        env, slots = build_task_env(task)
        res = execute(plan, EnvBackend(env))
        assert res.ok, (tpl, seed, res.error)
        assert TEMPLATES[tpl].verify(env, res.answer, slots), (tpl, seed, task["request"])
        ok += 1
    assert ok >= 20, f"{tpl}: poucas seeds válidas ({ok})"


@pytest.mark.parametrize("tpl", sorted(TEMPLATES))
def test_doing_nothing_fails(tpl):
    """Sanidade do verificador: um plano vazio/inócuo não pode passar."""
    for seed in range(20):
        task = make_task(seed, tpl, "train")
        if task is None:
            continue
        env, slots = build_task_env(task)
        env.call("calendar_list_events", {"date": "2026-01-01"})
        assert not TEMPLATES[tpl].verify(env, "", slots), (tpl, seed)


def test_validation_catches_bad_refs():
    plan = parse_plan('{"steps":[{"id":"s1","tool":"git_log","args":{}},'
                      '{"id":"s2","tool":"git_show","args":{"revision":"{{s1.commit[0].hash}}"}}]}')
    errs = validate_plan(plan, TOOLS)
    assert errs and "commit" in errs[0]
    plan = parse_plan('{"steps":[{"id":"s1","tool":"git_show","args":{"revision":"{{s2.hash}}"}}]}')
    assert validate_plan(plan, TOOLS)
    plan = parse_plan('{"steps":[{"id":"s1","tool":"github_close_issue","args":{"repo":"api"}}]}')
    assert any("number" in e for e in validate_plan(plan, TOOLS))
