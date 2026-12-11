"""O agente: recupera ferramentas e trajetórias, planeja, valida, executa e corrige."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .env import ToolSpec
from .plan import PlanError, execute, parse_plan, validate_plan
from .prompts import build_messages
from .retrieval import Embedder, ToolIndex, TrajectoryMemory


@dataclass
class AgentConfig:
    use_tool_rag: bool = True     # False = lista todas as ferramentas no prompt
    use_traj_rag: bool = True     # False = sem exemplos resolvidos
    k_tools: int = 6              # ferramentas por similaridade semântica
    k_examples: int = 3           # trajetórias parecidas
    max_tools: int = 10
    rounds: int = 2               # rodadas de correção após a primeira tentativa
    n_samples: int = 4            # candidatos amostrados por rodada de correção


@dataclass
class Outcome:
    request: str
    ok: bool = False              # executou sem erro (o verificador de estado decide o sucesso real)
    answer: str | None = None
    plan_text: str = ""
    plan: dict | None = None
    error: str | None = None
    attempts: int = 0
    tools_shown: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)


class Agent:
    def __init__(self, planner, embedder: Embedder, tools: dict[str, ToolSpec],
                 memory: TrajectoryMemory | None, cfg: AgentConfig | None = None):
        self.planner = planner
        self.embedder = embedder
        self.tools = tools
        self.memory = memory
        self.cfg = cfg or AgentConfig()
        self.index = ToolIndex(list(tools.values()), embedder)

    # ------------------------------------------------------------ contexto (RAG)
    def context(self, request: str, qvec: np.ndarray, exclude_id: str | None = None,
                force_tools: list[str] | None = None, k_examples: int | None = None,
                exclude_fn=None) -> tuple[list[ToolSpec], list[dict]]:
        c = self.cfg
        k_ex = c.k_examples if k_examples is None else k_examples
        examples = (self.memory.search(qvec, k_ex, exclude_id=exclude_id, exclude_fn=exclude_fn)
                    if (c.use_traj_rag and self.memory and k_ex) else [])
        if not c.use_tool_rag:
            return list(self.tools.values()), examples
        names: list[str] = []
        for ex in examples:  # ferramentas usadas em trajetórias parecidas vêm primeiro
            for st in ex["plan"]["steps"]:
                if st["tool"] not in names:
                    names.append(st["tool"])
        for n in self.index.search(qvec, c.k_tools + c.max_tools):
            if len(names) >= c.max_tools:
                break
            if n not in names:
                names.append(n)
        names = names[: c.max_tools]
        for n in force_tools or []:
            if n not in names:
                names.append(n)
        return [self.tools[n] for n in names], examples

    # ------------------------------------------------------------ execução em lote
    def run_batch(self, requests: list[str], backends: list, verbose: bool = False) -> list[Outcome]:
        qvecs = self.embedder.queries(requests)
        ctxs = [self.context(r, q) for r, q in zip(requests, qvecs)]
        outs = [Outcome(r, tools_shown=[t.name for t in tl]) for r, (tl, _) in zip(requests, ctxs)]
        prompts = [self.planner.render(build_messages(r, tl, ex)) for r, (tl, ex) in zip(requests, ctxs)]
        gens = self.planner.generate(prompts)
        pending = []
        for i, g in enumerate(gens):
            self._try(outs[i], g, backends[i])
            if not outs[i].ok:
                pending.append(i)
        for rnd in range(self.cfg.rounds):
            if not pending:
                break
            if verbose:
                print(f"  correção {rnd + 1}: {len(pending)} pedidos")
            prompts = [self.planner.render(build_messages(requests[i], *ctxs[i], feedback=outs[i].error)) for i in pending]
            gens = self.planner.generate(prompts, sample=True, n=self.cfg.n_samples)
            still = []
            for i, cands in zip(pending, gens):
                self._try(outs[i], cands, backends[i])
                if not outs[i].ok:
                    still.append(i)
            pending = still
        return outs

    def run(self, request: str, backend) -> Outcome:
        return self.run_batch([request], [backend])[0]

    def _try(self, out: Outcome, candidates: list[str], backend):
        """Pega o primeiro candidato que passa na validação estática e executa."""
        out.attempts += 1
        chosen, err = None, None
        for text in candidates:
            try:
                plan = parse_plan(text)
            except PlanError as e:
                err = err or str(e)
                continue
            errs = validate_plan(plan, self.tools)
            if errs:
                err = err or "; ".join(errs[:3])
                continue
            chosen = (text, plan)
            break
        if chosen is None:
            out.error = err
            return
        out.plan_text, out.plan = chosen
        res = execute(out.plan, backend, previous=out.trace)
        out.trace = res.trace
        out.ok, out.answer, out.error = res.ok, res.answer, res.error
