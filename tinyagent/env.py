"""Ambiente de desenvolvimento simulado e com estado.

Cinco "servidores" (filesystem, git, github, chat, time) mais alguns servidores
distratores (calendar, http, db, notes, email). Tudo é determinístico a partir de
uma seed, para que tarefas e avaliações sejam reproduzíveis.
"""
from __future__ import annotations

import copy
import datetime as dt
import fnmatch
import random
from dataclasses import dataclass
from typing import Any, Callable

from .schema import ToolError, coerce, render, to_json_schema

REQ = object()  # marca parâmetro obrigatório


@dataclass
class ToolSpec:
    name: str
    server: str
    description: str
    params: dict  # nome -> (tipo, descrição, default | REQ | None)
    returns: Any
    fn: Callable

    def input_schema(self) -> dict:
        props, required = {}, []
        for p, (typ, desc, default) in self.params.items():
            s = to_json_schema(typ)
            s["description"] = desc
            if default is REQ:
                required.append(p)
            elif default is not None:
                s["default"] = default
            props[p] = s
        return {"type": "object", "properties": props, "required": required}

    def output_schema(self) -> dict:
        return to_json_schema(self.returns)

    def signature(self) -> str:
        args = []
        for p, (typ, _desc, default) in self.params.items():
            t = render(typ)
            if default is REQ:
                args.append(f"{p}: {t}")
            elif default is None:
                args.append(f"{p}?: {t}")
            else:
                args.append(f"{p}?: {t} = {default!r}")
        return f"{self.name}({', '.join(args)}) -> {render(self.returns)}"

    def short_doc(self) -> str:
        return self.description.split(". ")[0].rstrip(".")


TOOLS: dict[str, ToolSpec] = {}


def tool(server: str, description: str, params: dict, returns: Any):
    def deco(fn):
        TOOLS[fn.__name__] = ToolSpec(fn.__name__, server, description, params, returns, fn)
        return fn

    return deco


# --------------------------------------------------------------------------- pools
REPOS = ["api", "web", "mobile", "infra", "docs", "billing", "auth", "payments",
         "dashboard", "notifications", "search", "gateway", "checkout", "analytics"]
USERS = ["ana", "bruno", "carla", "diego", "elisa", "fabio", "gabi", "hugo", "iris",
         "joao", "karen", "lucas", "marina", "nina", "otavio", "paula", "rafa", "sofia"]
CHANNELS = ["dev", "geral", "deploys", "alertas", "backend", "frontend", "infra", "qa",
            "releases", "suporte", "produto", "plataforma"]
LABELS = ["bug", "enhancement", "docs", "urgent", "frontend", "backend",
          "performance", "security", "question", "tech-debt"]
ISSUE_TITLES = [
    "Erro 500 ao salvar perfil", "Login com Google falha no Safari",
    "Adicionar paginação na listagem de pedidos", "Atualizar dependências do projeto",
    "Timeout no endpoint /reports", "Melhorar mensagens de erro do checkout",
    "Documentar variáveis de ambiente", "Dark mode quebrando no Android",
    "Cache não invalida após deploy", "Corrigir teste flaky de pagamentos",
    "Exportar relatório em CSV", "Botão de logout some no mobile",
    "Lentidão na busca de produtos", "Webhook duplicando notificações",
    "Senha fraca aceita no cadastro", "Traduzir tela de onboarding",
    "Memory leak no worker de e-mails", "Filtro por data não funciona",
    "Adicionar rate limit na API pública", "Upload de imagem falha acima de 5MB",
    "Fuso horário errado nos relatórios", "Migrar CI para cache de dependências",
    "Crash ao abrir notificações", "Paginação repete itens na página 2",
    "Atualizar README com setup local", "Validar CPF no cadastro",
    "Health check retorna 200 com banco fora", "Ordenação alfabética ignora acentos",
    "Logs com dados sensíveis", "Tela branca após atualizar o app",
]
PR_TITLES = [
    "Corrige validação de CPF", "Adiciona exportação CSV", "Refatora serviço de e-mail",
    "Melhora performance da busca", "Adiciona testes do checkout", "Atualiza dependências",
    "Implementa dark mode", "Corrige timeout no gateway", "Adiciona paginação nos pedidos",
    "Remove logs sensíveis", "Adiciona rate limit", "Corrige fuso horário dos relatórios",
    "Cria endpoint de health check", "Ajusta layout do onboarding", "Corrige cache pós-deploy",
    "Adiciona retry no envio de webhooks", "Melhora mensagens de erro", "Corrige crash nas notificações",
]
COMMIT_MSGS = [
    "fix: corrige validação de CPF", "feat: adiciona endpoint de exportação",
    "refactor: extrai serviço de e-mail", "docs: atualiza README", "chore: atualiza dependências",
    "fix: trata timeout do gateway", "test: cobre caso de cupom expirado",
    "perf: adiciona índice em orders.created_at", "feat: adiciona filtro por data",
    "fix: corrige ordenação com acentos", "style: ajusta espaçamento do header",
    "feat: suporte a dark mode", "fix: remove dados sensíveis dos logs",
    "ci: adiciona cache de dependências", "fix: corrige crash ao abrir notificações",
    "feat: adiciona rate limit", "refactor: simplifica cálculo de frete",
    "fix: corrige upload de imagens grandes",
]
BRANCHES = [
    "feature/export-csv", "fix/login-safari", "feat/dark-mode", "hotfix/timeout",
    "chore/deps", "feature/pagination", "fix/cache-deploy", "refactor/email-service",
    "feature/rate-limit", "fix/cpf-validation", "feat/onboarding-i18n", "fix/upload-limit",
    "feature/health-check", "fix/timezone-reports", "perf/search-index", "fix/webhook-dupes",
]
FILE_POOL = [
    "src/app.py", "src/auth/login.py", "src/payments/checkout.py", "src/utils/dates.py",
    "src/api/routes.py", "src/models/user.py", "src/services/email.py", "src/search/index.py",
    "tests/test_checkout.py", "tests/test_login.py", "docs/setup.md", "docs/api.md",
    "README.md", "config/settings.yaml", "CHANGELOG.md", "notes/todo.txt",
    "scripts/deploy.sh", "src/workers/webhooks.py",
]
TODOS = [
    "TODO: validar e-mail antes de salvar", "TODO: remover log de debug",
    "TODO: adicionar retry no envio", "TODO: tratar fuso horário do usuário",
    "TODO: mover segredo para variável de ambiente", "TODO: adicionar cache na consulta",
    "TODO: cobrir caso de cupom expirado", "TODO: paginar resultados da busca",
    "TODO: trocar sleep por backoff exponencial", "TODO: validar tamanho do upload",
    "TODO: internacionalizar mensagens de erro", "TODO: fechar conexão no finally",
]
CHAT_TEXTS = [
    "deploy da v2.3 concluído", "alguém viu o erro no checkout?", "Build quebrou na main",
    "reunião de planning às 14h", "Erro de timeout no gateway de pagamento",
    "Login lento para usuários do Safari", "Fila de webhooks acumulando",
    "Certificado SSL expira semana que vem", "Relatório mensal com valores duplicados",
    "Usuários reclamando de notificação repetida", "Banco de staging fora do ar",
    "Precisamos atualizar a versão do Node", "Busca não acha produtos com acento",
    "App travando ao abrir o carrinho", "Disco do servidor de logs em 90%",
]
FUNCS = ["process", "handle", "build", "validate", "render", "fetch", "parse", "compute"]
WEEKDAYS = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira",
            "sexta-feira", "sábado", "domingo"]
TZ_OFFSETS = {"America/Sao_Paulo": -3, "UTC": 0, "Europe/Lisbon": 0, "Europe/London": 0,
              "America/New_York": -5, "Asia/Tokyo": 9, "Europe/Berlin": 1}


def _strip_repo(repo: str) -> str:
    repo = repo.strip()
    if "/" in repo:
        repo = repo.split("/")[-1]
    return repo


def _strip_channel(ch: str) -> str:
    return ch.strip().lstrip("#")


def _make_content(path: str, r: random.Random) -> str:
    tag = f"{r.randrange(16**4):04x}"
    if path.endswith(".py"):
        mod = path.rsplit("/", 1)[-1][:-3]
        fn = r.choice(FUNCS)
        lines = [f'"""Módulo {mod} ({tag})."""', "", f"def {fn}_{mod}(data):"]
        if r.random() < 0.6:
            lines.append(f"    # {r.choice(TODOS)}")
        lines += ["    result = dict(data)", f"    result['source'] = '{mod}'", "    return result", ""]
        return "\n".join(lines)
    if path.endswith(".md"):
        title = path.rsplit("/", 1)[-1][:-3]
        return f"# {title}\n\nDocumentação {tag}.\n\n- {r.choice(ISSUE_TITLES)}\n"
    if path.endswith(".yaml"):
        return f"app:\n  name: service-{tag}\n  port: {r.choice([8000, 8080, 3000, 5000])}\n  debug: false\n"
    if path.endswith(".sh"):
        return f"#!/bin/sh\n# deploy {tag}\nset -e\necho 'deploying'\n"
    return f"Notas {tag}\n- {r.choice(TODOS)}\n- {r.choice(CHAT_TEXTS)}\n"


# --------------------------------------------------------------------------- ambiente
class DevEnv:
    ORG = "acme"

    def __init__(self, seed: int):
        self.seed = seed
        r = random.Random(seed)
        self.now = dt.datetime(2026, 1, 5, 8, 0) + dt.timedelta(
            days=r.randrange(0, 600), minutes=r.randrange(0, 600))
        repos = r.sample(REPOS, 3)
        self.local_repo = repos[0]
        self.users = r.sample(USERS, 8)
        self.me = self.users[0]

        # ---- arquivos e git local
        paths = r.sample(FILE_POOL, r.randint(8, 12))
        self.files: dict[str, str] = {p: _make_content(p, r) for p in paths}
        self.commits: dict[str, dict] = {}
        self.branches: dict[str, str] = {}
        t = self.now - dt.timedelta(days=r.randint(12, 25))
        head = None
        for _ in range(r.randint(3, 6)):
            head = self._mk_commit(r, head, r.sample(paths, r.randint(1, 3)), r.choice(self.users), t)
            t += dt.timedelta(hours=r.randint(2, 30))
        self.branches["main"] = head
        for b in r.sample(BRANCHES, r.randint(1, 3)):
            h = self.branches["main"]
            for _ in range(r.randint(1, 2)):
                h = self._mk_commit(r, h, r.sample(paths, r.randint(1, 2)), r.choice(self.users), t)
                t += dt.timedelta(hours=r.randint(1, 10))
            self.branches[b] = h
        self.current = r.choice(list(self.branches))
        self.modified: set[str] = set(r.sample(paths, r.randint(0, 3)))
        self.staged: set[str] = set()

        # ---- github
        self.gh: dict[str, dict] = {}
        for repo in repos:
            collab = r.sample(self.users, 5)
            if repo == self.local_repo and self.me not in collab:
                collab.append(self.me)
            R = {"issues": {}, "pulls": {}, "next": 1, "collaborators": collab, "branches": {}}
            if repo == self.local_repo:
                for b, h in self.branches.items():
                    if b == "main" or r.random() < 0.6:
                        R["branches"][b] = h
            else:
                R["branches"]["main"] = f"{r.randrange(16**7):07x}"
                for b in r.sample(BRANCHES, 3):
                    R["branches"][b] = f"{r.randrange(16**7):07x}"
            self.gh[repo] = R
            heads = [b for b in R["branches"] if b != "main"]
            kinds = ["issue"] * r.randint(5, 9) + ["pr"] * min(len(heads), r.randint(2, 4))
            r.shuffle(kinds)
            titles = r.sample(ISSUE_TITLES, len(kinds))
            pr_titles = r.sample(PR_TITLES, len(kinds))
            used_heads: set[str] = set()
            for i, kind in enumerate(kinds):
                created = (self.now - dt.timedelta(days=30 - i)).isoformat(timespec="minutes")
                num = R["next"]
                R["next"] += 1
                if kind == "issue":
                    R["issues"][num] = {
                        "number": num, "title": titles[i], "body": f"Detalhes: {titles[i].lower()}.",
                        "state": "open" if r.random() < 0.8 else "closed",
                        "labels": r.sample(LABELS, r.randint(0, 2)),
                        "assignee": r.choice(collab) if r.random() < 0.4 else None,
                        "author": r.choice(self.users), "comments": [], "created_at": created,
                    }
                else:
                    free = [h for h in heads if h not in used_heads]
                    head_b = r.choice(free)
                    used_heads.add(head_b)
                    if repo == self.local_repo:
                        files = self._branch_files(head_b, "main")
                    else:
                        files = r.sample(FILE_POOL, r.randint(1, 3))
                    R["pulls"][num] = {
                        "number": num, "title": pr_titles[i], "body": "", "head": head_b, "base": "main",
                        "state": "open" if r.random() < 0.75 else "merged",
                        "author": r.choice(self.users), "files": files, "reviewers": [],
                        "created_at": created,
                    }

        # ---- chat
        self.channels: dict[str, list[dict]] = {}
        ts = 1000
        for ch in r.sample(CHANNELS, 5):
            msgs = []
            for _ in range(r.randint(2, 5)):
                ts += r.randint(5, 60)
                msgs.append({"user": r.choice(self.users), "text": r.choice(CHAT_TEXTS), "ts": ts})
            self.channels[ch] = msgs
        self.ts = ts
        self.posted: list[dict] = []

        # ---- distratores
        self.events: list[dict] = []
        self.notes: list[dict] = []
        self.emails: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def _mk_commit(self, r, parent, files, author, when) -> str:
        while True:
            h = f"{r.randrange(16**7):07x}"
            if h not in self.commits:
                break
        self.commits[h] = {"hash": h, "message": r.choice(COMMIT_MSGS), "author": author,
                           "date": when.isoformat(timespec="minutes"), "files": list(files), "parent": parent}
        return h

    def _ancestors(self, h) -> list[str]:
        out = []
        while h:
            out.append(h)
            h = self.commits[h]["parent"]
        return out

    def _branch_files(self, head_b: str, base: str) -> list[str]:
        base_set = set(self._ancestors(self.branches.get(base)))
        files: list[str] = []
        for h in reversed(self._ancestors(self.branches[head_b])):
            if h in base_set:
                continue
            for f in self.commits[h]["files"]:
                if f not in files:
                    files.append(f)
        return files

    def _repo(self, repo: str) -> dict:
        name = _strip_repo(repo)
        if name not in self.gh:
            raise ToolError(f"repositório '{repo}' não encontrado (disponíveis: {', '.join(sorted(self.gh))})")
        return self.gh[name]

    def _issue(self, repo: str, number: int) -> dict:
        R = self._repo(repo)
        if number in R["pulls"]:
            raise ToolError(f"#{number} é um pull request, não uma issue")
        if number not in R["issues"]:
            raise ToolError(f"issue #{number} não existe em {repo}")
        return R["issues"][number]

    def _pull(self, repo: str, number: int) -> dict:
        R = self._repo(repo)
        if number not in R["pulls"]:
            raise ToolError(f"pull request #{number} não existe em {repo}")
        return R["pulls"][number]

    def _url(self, repo: str, kind: str, n: int) -> str:
        return f"https://github.com/{self.ORG}/{_strip_repo(repo)}/{kind}/{n}"

    def snapshot(self) -> dict:
        return copy.deepcopy({k: v for k, v in self.__dict__.items()})

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict | None) -> dict:
        spec = TOOLS.get(name)
        if spec is None:
            raise ToolError(f"ferramenta '{name}' não existe")
        args = dict(args or {})
        unknown = set(args) - set(spec.params)
        if unknown:
            raise ToolError(f"{name}: argumento(s) desconhecido(s): {', '.join(sorted(unknown))}")
        clean = {}
        for p, (typ, _d, default) in spec.params.items():
            if p in args and args[p] is not None:
                clean[p] = coerce(typ, args[p], p)
            elif default is REQ:
                raise ToolError(f"{name}: falta o argumento obrigatório '{p}'")
            elif default is not None:
                clean[p] = default
        return spec.fn(self, **clean)

    # ================================================================== filesystem
    @tool("filesystem", "Read the full text content of a file in the local workspace.",
          {"path": ("str", "file path relative to the workspace root", REQ)},
          {"path": "str", "content": "str"})
    def fs_read_file(self, path):
        path = path.strip().lstrip("./")
        if path not in self.files:
            raise ToolError(f"arquivo '{path}' não existe")
        return {"path": path, "content": self.files[path]}

    @tool("filesystem", "Write text to a file, creating it or overwriting its content.",
          {"path": ("str", "file path", REQ), "content": ("str", "full new content", REQ)},
          {"path": "str", "size": "int"})
    def fs_write_file(self, path, content):
        path = path.strip().lstrip("./")
        self.files[path] = content
        self.modified.add(path)
        return {"path": path, "size": len(content)}

    @tool("filesystem", "List files and folders inside a directory of the workspace.",
          {"path": ("str", "directory path; '.' is the root", ".")},
          {"entries": [{"name": "str", "type": "str"}]})
    def fs_list_directory(self, path):
        prefix = "" if path.strip() in (".", "", "/") else path.strip().strip("/") + "/"
        entries = {}
        for f in self.files:
            if f.startswith(prefix):
                rest = f[len(prefix):]
                head = rest.split("/", 1)[0]
                entries[head] = "dir" if "/" in rest else "file"
        if prefix and not entries:
            raise ToolError(f"diretório '{path}' não existe")
        return {"entries": [{"name": k, "type": v} for k, v in sorted(entries.items())]}

    @tool("filesystem", "Find files whose path matches a glob or substring pattern.",
          {"pattern": ("str", "glob like '*.py' or a substring", REQ)},
          {"paths": ["str"]})
    def fs_search_files(self, pattern):
        out = [f for f in sorted(self.files) if fnmatch.fnmatch(f, pattern) or pattern in f]
        return {"paths": out}

    @tool("filesystem", "Search for a text pattern inside a file or folder and return the matching lines in order.",
          {"pattern": ("str", "text to search for", REQ), "path": ("str", "file or directory", ".")},
          {"matches": [{"path": "str", "line_number": "int", "line": "str"}]})
    def fs_grep(self, pattern, path):
        p = path.strip().lstrip("./")
        if p in self.files:
            targets = [p]
        else:
            prefix = "" if p in ("", ".") else p.rstrip("/") + "/"
            targets = [f for f in sorted(self.files) if f.startswith(prefix)]
            if not targets:
                raise ToolError(f"caminho '{path}' não existe")
        matches = []
        for f in targets:
            for i, line in enumerate(self.files[f].splitlines(), 1):
                if pattern in line:
                    matches.append({"path": f, "line_number": i, "line": line.strip()})
        return {"matches": matches}

    # ================================================================== git
    @tool("git", "Show the current branch of the local repository and which files are modified or staged.",
          {}, {"repo": "str", "branch": "str", "modified": ["str"], "staged": ["str"]})
    def git_status(self):
        return {"repo": self.local_repo, "branch": self.current,
                "modified": sorted(self.modified), "staged": sorted(self.staged)}

    @tool("git", "Show the most recent commits of the current branch, newest first.",
          {"max_count": ("int", "how many commits", 5)},
          {"commits": [{"hash": "str", "message": "str", "author": "str", "date": "str"}]})
    def git_log(self, max_count):
        out = []
        for h in self._ancestors(self.branches[self.current])[:max(1, max_count)]:
            c = self.commits[h]
            out.append({k: c[k] for k in ("hash", "message", "author", "date")})
        return {"commits": out}

    @tool("git", "Show the details of one commit, including the list of files it changed.",
          {"revision": ("str", "commit hash or HEAD", REQ)},
          {"hash": "str", "message": "str", "author": "str", "date": "str", "files": ["str"]})
    def git_show(self, revision):
        rev = revision.strip()
        if rev.upper() == "HEAD":
            rev = self.branches[self.current]
        cands = [h for h in self.commits if h.startswith(rev)] if len(rev) >= 4 else []
        if len(cands) != 1:
            raise ToolError(f"revisão '{revision}' não encontrada")
        c = self.commits[cands[0]]
        return {k: c[k] for k in ("hash", "message", "author", "date")} | {"files": list(c["files"])}

    @tool("git", "Create a new local branch starting from the current branch (does not switch to it).",
          {"name": ("str", "new branch name", REQ)},
          {"name": "str", "base": "str"})
    def git_create_branch(self, name):
        name = name.strip()
        if not name or " " in name:
            raise ToolError("nome de branch inválido")
        if name in self.branches:
            raise ToolError(f"a branch '{name}' já existe")
        self.branches[name] = self.branches[self.current]
        return {"name": name, "base": self.current}

    @tool("git", "Switch the working copy to an existing local branch.",
          {"branch": ("str", "branch name", REQ)},
          {"branch": "str"})
    def git_checkout(self, branch):
        branch = branch.strip()
        if branch not in self.branches:
            raise ToolError(f"a branch '{branch}' não existe")
        self.current = branch
        return {"branch": branch}

    @tool("git", "List local branches and tell which one is checked out.",
          {}, {"current": "str", "branches": ["str"]})
    def git_list_branches(self):
        return {"current": self.current, "branches": sorted(self.branches)}

    @tool("git", "Stage modified files so they are included in the next commit.",
          {"paths": (["str"], "files to stage", REQ)},
          {"staged": ["str"]})
    def git_add(self, paths):
        if not paths:
            raise ToolError("nenhum arquivo informado")
        for p in paths:
            p = p.strip().lstrip("./")
            if p not in self.modified and p not in self.staged:
                raise ToolError(f"'{p}' não tem alterações para adicionar")
            self.modified.discard(p)
            self.staged.add(p)
        return {"staged": sorted(self.staged)}

    @tool("git", "Create a commit with the staged files on the current branch.",
          {"message": ("str", "commit message", REQ)},
          {"hash": "str", "message": "str", "files": ["str"]})
    def git_commit(self, message):
        if not self.staged:
            raise ToolError("nada para commitar: use git_add antes")
        r = random.Random(f"{self.seed}-{len(self.commits)}-{message}")
        when = self.now + dt.timedelta(minutes=len(self.commits))
        h = self._mk_commit(r, self.branches[self.current], sorted(self.staged), self.me, when)
        self.commits[h]["message"] = message
        self.branches[self.current] = h
        self.staged = set()
        return {"hash": h, "message": message, "files": list(self.commits[h]["files"])}

    @tool("git", "Push a local branch to the GitHub remote of the local repository.",
          {"branch": ("str", "branch to push", REQ)},
          {"branch": "str", "remote": "str", "head": "str"})
    def git_push(self, branch):
        branch = branch.strip()
        if branch not in self.branches:
            raise ToolError(f"a branch '{branch}' não existe")
        self.gh[self.local_repo]["branches"][branch] = self.branches[branch]
        return {"branch": branch, "remote": f"{self.ORG}/{self.local_repo}", "head": self.branches[branch]}

    @tool("git", "Show which files have uncommitted changes.",
          {}, {"files": [{"path": "str", "status": "str"}]})
    def git_diff(self):
        out = [{"path": p, "status": "modified"} for p in sorted(self.modified)]
        out += [{"path": p, "status": "staged"} for p in sorted(self.staged)]
        return {"files": out}

    # ================================================================== github
    @tool("github", "List issues of a GitHub repository, newest first. Can filter by state and label.",
          {"repo": ("str", "repository name", REQ),
           "state": ("str", "open, closed or all", "open"),
           "label": ("str", "only issues with this label", None)},
          {"issues": [{"number": "int", "title": "str", "state": "str", "labels": ["str"], "assignee": "str"}]})
    def github_list_issues(self, repo, state, label=None):
        R = self._repo(repo)
        out = []
        for n in sorted(R["issues"], reverse=True):
            it = R["issues"][n]
            if state != "all" and it["state"] != state:
                continue
            if label and label not in it["labels"]:
                continue
            out.append({"number": n, "title": it["title"], "state": it["state"],
                        "labels": list(it["labels"]), "assignee": it["assignee"] or ""})
        return {"issues": out}

    @tool("github", "Get one issue with its body, labels, assignee and comments.",
          {"repo": ("str", "repository name", REQ), "number": ("int", "issue number", REQ)},
          {"number": "int", "title": "str", "body": "str", "state": "str", "labels": ["str"],
           "assignee": "str", "author": "str", "url": "str", "comments": [{"author": "str", "body": "str"}]})
    def github_get_issue(self, repo, number):
        it = self._issue(repo, number)
        return {"number": number, "title": it["title"], "body": it["body"], "state": it["state"],
                "labels": list(it["labels"]), "assignee": it["assignee"] or "", "author": it["author"],
                "url": self._url(repo, "issues", number), "comments": copy.deepcopy(it["comments"])}

    @tool("github", "Open a new issue in a GitHub repository.",
          {"repo": ("str", "repository name", REQ), "title": ("str", "issue title", REQ),
           "body": ("str", "issue description", ""), "labels": (["str"], "labels to add", None)},
          {"number": "int", "url": "str"})
    def github_create_issue(self, repo, title, body, labels=None):
        R = self._repo(repo)
        if not title.strip():
            raise ToolError("título vazio")
        n = R["next"]
        R["next"] += 1
        R["issues"][n] = {"number": n, "title": title.strip(), "body": body, "state": "open",
                          "labels": list(labels or []), "assignee": None, "author": self.me,
                          "comments": [], "created_at": self.now.isoformat(timespec="minutes")}
        return {"number": n, "url": self._url(repo, "issues", n)}

    @tool("github", "Add a comment to an issue.",
          {"repo": ("str", "repository name", REQ), "number": ("int", "issue number", REQ),
           "body": ("str", "comment text", REQ)},
          {"id": "int", "url": "str"})
    def github_add_issue_comment(self, repo, number, body):
        it = self._issue(repo, number)
        if not body.strip():
            raise ToolError("comentário vazio")
        it["comments"].append({"author": self.me, "body": body})
        cid = number * 1000 + len(it["comments"])
        return {"id": cid, "url": self._url(repo, "issues", number) + f"#comment-{cid}"}

    @tool("github", "Close an issue.",
          {"repo": ("str", "repository name", REQ), "number": ("int", "issue number", REQ)},
          {"number": "int", "state": "str"})
    def github_close_issue(self, repo, number):
        it = self._issue(repo, number)
        it["state"] = "closed"
        return {"number": number, "state": "closed"}

    @tool("github", "Add labels to an issue.",
          {"repo": ("str", "repository name", REQ), "number": ("int", "issue number", REQ),
           "labels": (["str"], "labels to add", REQ)},
          {"number": "int", "labels": ["str"]})
    def github_add_labels(self, repo, number, labels):
        it = self._issue(repo, number)
        for lb in labels:
            if lb not in it["labels"]:
                it["labels"].append(lb)
        return {"number": number, "labels": list(it["labels"])}

    @tool("github", "Assign an issue to a collaborator of the repository.",
          {"repo": ("str", "repository name", REQ), "number": ("int", "issue number", REQ),
           "assignee": ("str", "username", REQ)},
          {"number": "int", "assignee": "str"})
    def github_assign_issue(self, repo, number, assignee):
        R = self._repo(repo)
        it = self._issue(repo, number)
        user = assignee.strip().lstrip("@")
        if user not in R["collaborators"]:
            raise ToolError(f"'{assignee}' não é colaborador de {repo}")
        it["assignee"] = user
        return {"number": number, "assignee": user}

    @tool("github", "List the collaborators (users) of a repository.",
          {"repo": ("str", "repository name", REQ)}, {"users": ["str"]})
    def github_list_collaborators(self, repo):
        return {"users": sorted(self._repo(repo)["collaborators"])}

    @tool("github", "List pull requests of a repository, newest first.",
          {"repo": ("str", "repository name", REQ), "state": ("str", "open, merged or all", "open")},
          {"pull_requests": [{"number": "int", "title": "str", "head": "str", "base": "str",
                              "author": "str", "state": "str"}]})
    def github_list_pull_requests(self, repo, state):
        R = self._repo(repo)
        out = []
        for n in sorted(R["pulls"], reverse=True):
            pr = R["pulls"][n]
            if state != "all" and pr["state"] != state:
                continue
            out.append({k: pr[k] for k in ("number", "title", "head", "base", "author", "state")})
        return {"pull_requests": out}

    @tool("github", "Get one pull request with its branches, author, reviewers and changed files.",
          {"repo": ("str", "repository name", REQ), "number": ("int", "pull request number", REQ)},
          {"number": "int", "title": "str", "head": "str", "base": "str", "state": "str",
           "author": "str", "url": "str", "files": ["str"], "reviewers": ["str"]})
    def github_get_pull_request(self, repo, number):
        pr = self._pull(repo, number)
        return {"number": number, "title": pr["title"], "head": pr["head"], "base": pr["base"],
                "state": pr["state"], "author": pr["author"], "url": self._url(repo, "pull", number),
                "files": list(pr["files"]), "reviewers": list(pr["reviewers"])}

    @tool("github", "Open a pull request from a pushed branch (head) into a base branch.",
          {"repo": ("str", "repository name", REQ), "title": ("str", "pull request title", REQ),
           "head": ("str", "branch with the changes (must be pushed)", REQ),
           "base": ("str", "target branch", "main"), "body": ("str", "description", "")},
          {"number": "int", "url": "str"})
    def github_create_pull_request(self, repo, title, head, base, body):
        R = self._repo(repo)
        head, base = head.strip(), base.strip()
        if head not in R["branches"]:
            raise ToolError(f"a branch '{head}' não existe no remoto (faça git_push antes)")
        if base not in R["branches"]:
            raise ToolError(f"a branch base '{base}' não existe no remoto")
        if head == base:
            raise ToolError("head e base são iguais")
        for pr in R["pulls"].values():
            if pr["head"] == head and pr["state"] == "open":
                raise ToolError(f"já existe um PR aberto para '{head}' (#{pr['number']})")
        n = R["next"]
        R["next"] += 1
        files = self._branch_files(head, base) if _strip_repo(repo) == self.local_repo and head in self.branches else []
        R["pulls"][n] = {"number": n, "title": title.strip(), "body": body, "head": head, "base": base,
                         "state": "open", "author": self.me, "files": files, "reviewers": [],
                         "created_at": self.now.isoformat(timespec="minutes")}
        return {"number": n, "url": self._url(repo, "pull", n)}

    @tool("github", "Merge an open pull request.",
          {"repo": ("str", "repository name", REQ), "number": ("int", "pull request number", REQ)},
          {"number": "int", "merged": "bool", "sha": "str"})
    def github_merge_pull_request(self, repo, number):
        pr = self._pull(repo, number)
        if pr["state"] != "open":
            raise ToolError(f"o PR #{number} não está aberto ({pr['state']})")
        pr["state"] = "merged"
        sha = f"{random.Random(f'{self.seed}-merge-{number}').randrange(16**7):07x}"
        return {"number": number, "merged": True, "sha": sha}

    @tool("github", "Request reviews on a pull request from one or more users.",
          {"repo": ("str", "repository name", REQ), "number": ("int", "pull request number", REQ),
           "reviewers": (["str"], "usernames", REQ)},
          {"number": "int", "reviewers": ["str"]})
    def github_request_reviewers(self, repo, number, reviewers):
        pr = self._pull(repo, number)
        users = set(self.users) | set(self._repo(repo)["collaborators"])
        for u in reviewers:
            u = u.strip().lstrip("@")
            if u not in users:
                raise ToolError(f"usuário '{u}' não encontrado")
            if u not in pr["reviewers"]:
                pr["reviewers"].append(u)
        return {"number": number, "reviewers": list(pr["reviewers"])}

    # ================================================================== chat
    @tool("chat", "List the team chat channels.", {}, {"channels": ["str"]})
    def chat_list_channels(self):
        return {"channels": sorted(self.channels)}

    @tool("chat", "Read the latest messages of a chat channel, newest first.",
          {"channel": ("str", "channel name", REQ), "limit": ("int", "how many messages", 5)},
          {"messages": [{"user": "str", "text": "str", "ts": "int"}]})
    def chat_read_messages(self, channel, limit):
        ch = _strip_channel(channel)
        if ch not in self.channels:
            raise ToolError(f"canal '{channel}' não existe")
        return {"messages": [dict(m) for m in reversed(self.channels[ch])][:max(1, limit)]}

    @tool("chat", "Post a message to a chat channel.",
          {"channel": ("str", "channel name", REQ), "text": ("str", "message text", REQ)},
          {"channel": "str", "ts": "int"})
    def chat_post_message(self, channel, text):
        ch = _strip_channel(channel)
        if ch not in self.channels:
            raise ToolError(f"canal '{channel}' não existe")
        if not text.strip():
            raise ToolError("mensagem vazia")
        self.ts += 1
        self.channels[ch].append({"user": self.me, "text": text, "ts": self.ts})
        self.posted.append({"channel": ch, "text": text})
        return {"channel": ch, "ts": self.ts}

    # ================================================================== time
    @tool("time", "Get the current date and time in a timezone.",
          {"timezone": ("str", "IANA timezone", "America/Sao_Paulo")},
          {"datetime": "str", "date": "str", "time": "str", "weekday": "str", "timezone": "str"})
    def time_now(self, timezone):
        if timezone not in TZ_OFFSETS:
            raise ToolError(f"fuso '{timezone}' desconhecido")
        local = self.now + dt.timedelta(hours=TZ_OFFSETS[timezone] - TZ_OFFSETS["America/Sao_Paulo"])
        return {"datetime": local.isoformat(timespec="minutes"), "date": local.date().isoformat(),
                "time": local.strftime("%H:%M"), "weekday": WEEKDAYS[local.weekday()], "timezone": timezone}

    # ================================================================== distratores
    @tool("calendar", "List calendar events on a given date.",
          {"date": ("str", "YYYY-MM-DD", REQ)},
          {"events": [{"id": "int", "title": "str", "time": "str"}]})
    def calendar_list_events(self, date):
        return {"events": [e for e in self.events if e["date"] == date]}

    @tool("calendar", "Create a calendar event and invite attendees.",
          {"title": ("str", "event title", REQ), "date": ("str", "YYYY-MM-DD", REQ),
           "time": ("str", "HH:MM", REQ), "attendees": (["str"], "usernames", None)},
          {"id": "int"})
    def calendar_create_event(self, title, date, time, attendees=None):
        self.events.append({"id": len(self.events) + 1, "title": title, "date": date, "time": time,
                            "attendees": attendees or []})
        return {"id": len(self.events)}

    @tool("http", "Fetch a web page or HTTP endpoint and return its body.",
          {"url": ("str", "URL", REQ)}, {"status": "int", "body": "str"})
    def http_fetch(self, url):
        return {"status": 200, "body": f"<html>conteúdo de {url}</html>"}

    @tool("db", "Run a read-only SQL query on the analytics database.",
          {"sql": ("str", "SELECT statement", REQ)}, {"rows": [{"value": "str"}]})
    def db_query(self, sql):
        if not sql.strip().lower().startswith("select"):
            raise ToolError("apenas SELECT é permitido")
        return {"rows": [{"value": "42"}]}

    @tool("notes", "Create a personal note.",
          {"title": ("str", "note title", REQ), "content": ("str", "note text", REQ)}, {"id": "int"})
    def notes_create(self, title, content):
        self.notes.append({"id": len(self.notes) + 1, "title": title, "content": content})
        return {"id": len(self.notes)}

    @tool("notes", "Search personal notes by text.",
          {"query": ("str", "text to search", REQ)},
          {"notes": [{"id": "int", "title": "str", "content": "str"}]})
    def notes_search(self, query):
        return {"notes": [n for n in self.notes if query.lower() in (n["title"] + n["content"]).lower()]}

    @tool("email", "Send an e-mail.",
          {"to": ("str", "recipient address", REQ), "subject": ("str", "subject", REQ),
           "body": ("str", "message body", REQ)}, {"id": "int"})
    def email_send(self, to, subject, body):
        self.emails.append({"to": to, "subject": subject, "body": body})
        return {"id": len(self.emails)}
