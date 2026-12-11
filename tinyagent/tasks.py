"""Tarefas multi-step: modelos de pedido, plano de referência e verificador de estado.

Cada template tem:
- frases de treino e frases exclusivas de teste (o teste usa formulações nunca vistas);
- setup(env, rng): escolhe valores e prepara pré-condições; devolve os "slots";
- plan(slots): o plano de referência (usado para treino e memória de trajetórias);
- verify(env, answer, slots): confere o ESTADO FINAL do ambiente, não o texto do plano.
  Qualquer plano alternativo que chegue ao mesmo resultado também passa.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

from .env import BRANCHES, CHAT_TEXTS, COMMIT_MSGS, ISSUE_TITLES, LABELS, PR_TITLES, TODOS, DevEnv

COMMENTS = ["Resolvido na última versão", "Corrigido, obrigado pelo report!", "Duplicada, fechando",
            "Não conseguimos reproduzir", "Feito no PR mais recente", "Vou investigar hoje",
            "Precisamos de mais detalhes", "Já está em produção", "Bloqueado pela migração do banco",
            "Priorizado para a próxima sprint"]
CONTENTS = ["versão 2.4.0", "manutenção agendada para sábado", "OK", "release candidate 3",
            "feature flag checkout_v2 ativa", "não mexer: congelado até o release",
            "deploy liberado", "ambiente de staging atualizado"]
NEW_FILES = ["VERSION.txt", "docs/status.md", "notes/release.txt", "STATUS", "docs/ultima-atualizacao.md",
             "config/release.txt", "LAST_UPDATED", "notes/deploy.txt"]


@dataclass
class Template:
    name: str
    train: list[str]
    test: list[str]
    setup: Callable[[DevEnv, random.Random], dict | None]
    plan: Callable[[dict], dict]
    verify: Callable[[DevEnv, str, dict], bool]
    heldout: bool = False  # True = template inteiro fica fora do treino (teste de generalização)


TEMPLATES: dict[str, Template] = {}


def template(name, train, test, heldout=False):
    def deco(cls):
        TEMPLATES[name] = Template(name, train, test, cls.setup, cls.plan, cls.verify, heldout)
        return cls
    return deco


def S(i, tool, **args):
    return {"id": f"s{i}", "tool": tool, "args": args}


# ------------------------------------------------------------------ helpers de setup
def open_issues(env, repo):
    return sorted(n for n, it in env.gh[repo]["issues"].items() if it["state"] == "open")


def open_prs(env, repo):
    return sorted(n for n, pr in env.gh[repo]["pulls"].items() if pr["state"] == "open")


def new_branch_name(env, rng):
    free = [b for b in BRANCHES if b not in env.branches]
    if free and rng.random() < 0.7:
        return rng.choice(free)
    return f"{rng.choice(['feature', 'fix', 'chore', 'feat'])}/{rng.choice(['ajuste', 'tela', 'api', 'deploy', 'cache', 'busca'])}-{rng.randint(10, 99)}"


def start_feature_branch(env, rng, pushed: bool | None = None):
    """Deixa o checkout numa branch nova (com 1 commit) sem PR aberto."""
    name = new_branch_name(env, rng)
    while name in env.branches:
        name = new_branch_name(env, rng)
    env.branches[name] = env.branches[env.current]
    env.current = name
    path = rng.choice(sorted(env.files))
    env.files[path] += f"\n# ajuste {rng.randint(100, 999)}\n"
    env.modified.add(path)
    env.git_add([path])
    env.git_commit(rng.choice(COMMIT_MSGS))
    if pushed if pushed is not None else rng.random() < 0.4:
        env.git_push(name)
    return name


def posted_in(env, channel, needle):
    return any(p["channel"] == channel and needle.strip() in p["text"] for p in env.posted)


def head_commit(env):
    return env.commits[env.branches[env.current]]


def new_issues(env, repo, before):
    return [it for n, it in env.gh[repo]["issues"].items() if n >= before]


def pick_repo(env, rng):
    return rng.choice(sorted(env.gh))


def pick_channel(env, rng, exclude=()):
    return rng.choice([c for c in sorted(env.channels) if c not in exclude])


# ================================================================== templates
@template("branch_checkout",
          ["Cria a branch {branch} e muda pra ela", "Crie uma nova branch chamada {branch} e faça checkout nela",
           "quero trabalhar numa branch nova, {branch}. cria e troca pra ela", "Create a branch named {branch} and switch to it"],
          ["Abre uma branch {branch} a partir da atual e já entra nela", "preciso de uma branch {branch}, cria e me coloca nela"])
class BranchCheckout:
    def setup(env, rng):
        b = new_branch_name(env, rng)
        return None if b in env.branches else {"branch": b}

    def plan(s):
        return {"steps": [S(1, "git_create_branch", name=s["branch"]), S(2, "git_checkout", branch=s["branch"])]}

    def verify(env, ans, s):
        return env.current == s["branch"]


@template("read_last_commit_file",
          ["Mostra o conteúdo do primeiro arquivo alterado no último commit", "Lê o arquivo que mudou no commit mais recente",
           "Qual o conteúdo do primeiro arquivo modificado no último commit?", "Show me the contents of the first file changed in the latest commit"],
          ["abre aí o primeiro arquivo que o último commit mexeu", "No commit mais novo, pega o primeiro arquivo da lista e me mostra o que tem nele"])
class ReadLastCommitFile:
    def setup(env, rng):
        c = head_commit(env)
        return {"expect": env.files[c["files"][0]]}

    def plan(s):
        return {"steps": [S(1, "git_log", max_count=1), S(2, "git_show", revision="{{s1.commits[0].hash}}"),
                          S(3, "fs_read_file", path="{{s2.files[0]}}")], "answer": "{{s3.content}}"}

    def verify(env, ans, s):
        return s["expect"].strip() in (ans or "")


@template("comment_and_close",
          ['Comenta "{text}" na issue #{n} do repo {repo} e fecha ela', 'Na issue {n} do {repo}, deixa o comentário "{text}" e depois fecha',
           'Fecha a issue #{n} do {repo} com o comentário "{text}"', 'Add the comment "{text}" to issue #{n} in {repo} and close it'],
          ['pode encerrar a #{n} do {repo}? antes escreve lá: "{text}"', 'Responde a issue {n} no repositório {repo} com "{text}" e marca como fechada'])
class CommentAndClose:
    def setup(env, rng):
        repo = pick_repo(env, rng)
        iss = open_issues(env, repo)
        return {"repo": repo, "n": rng.choice(iss), "text": rng.choice(COMMENTS)} if iss else None

    def plan(s):
        return {"steps": [S(1, "github_add_issue_comment", repo=s["repo"], number=s["n"], body=s["text"]),
                          S(2, "github_close_issue", repo=s["repo"], number=s["n"])]}

    def verify(env, ans, s):
        it = env.gh[s["repo"]]["issues"][s["n"]]
        return it["state"] == "closed" and any(c["body"].strip() == s["text"] for c in it["comments"])


@template("assign_latest_labeled",
          ["Atribui pra {user} a issue aberta mais recente com label {label} no {repo}",
           "Pega a issue aberta mais nova do {repo} com a label {label} e coloca {user} como responsável",
           "No repo {repo}, a issue {label} aberta mais recente deve ficar com {user}",
           "Assign the most recent open {label} issue in {repo} to {user}"],
          ["{user} vai cuidar da última issue aberta marcada como {label} no {repo}, atribui pra essa pessoa",
           "Encontra a issue aberta mais recente com a etiqueta {label} no repositório {repo} e designa {user}"])
class AssignLatestLabeled:
    def setup(env, rng):
        repo = pick_repo(env, rng)
        labels = sorted({lb for n in open_issues(env, repo) for lb in env.gh[repo]["issues"][n]["labels"]})
        if not labels:
            return None
        label = rng.choice(labels)
        target = max(n for n in open_issues(env, repo) if label in env.gh[repo]["issues"][n]["labels"])
        users = [u for u in env.gh[repo]["collaborators"] if u != env.gh[repo]["issues"][target]["assignee"]]
        return {"repo": repo, "label": label, "user": rng.choice(users), "target": target}

    def plan(s):
        return {"steps": [S(1, "github_list_issues", repo=s["repo"], state="open", label=s["label"]),
                          S(2, "github_assign_issue", repo=s["repo"], number="{{s1.issues[0].number}}", assignee=s["user"])]}

    def verify(env, ans, s):
        return env.gh[s["repo"]]["issues"][s["target"]]["assignee"] == s["user"]


@template("commit_and_push",
          ['Commita todas as alterações com a mensagem "{msg}" e faz push', 'Adiciona os arquivos modificados, commita com "{msg}" e manda pro remoto',
           'Faz commit das mudanças (mensagem: "{msg}") e dá push na branch atual', 'Stage all modified files, commit with message "{msg}" and push'],
          ['salva tudo que eu mudei num commit "{msg}" e sobe pro github', 'Quero as modificações pendentes commitadas como "{msg}" e enviadas pro servidor'])
class CommitAndPush:
    def setup(env, rng):
        if not env.modified:
            for p in rng.sample(sorted(env.files), rng.randint(1, 2)):
                env.files[p] += "\n# wip\n"
                env.modified.add(p)
        return {"msg": rng.choice(COMMIT_MSGS), "files": sorted(env.modified), "branch": env.current}

    def plan(s):
        return {"steps": [S(1, "git_status"), S(2, "git_add", paths="{{s1.modified}}"), S(3, "git_commit", message=s["msg"]),
                          S(4, "git_push", branch="{{s1.branch}}")]}

    def verify(env, ans, s):
        c = env.commits[env.branches[s["branch"]]]
        return (c["message"] == s["msg"] and set(c["files"]) == set(s["files"]) and not env.modified
                and env.gh[env.local_repo]["branches"].get(s["branch"]) == env.branches[s["branch"]])


@template("open_pr_current",
          ['Abre um PR da branch atual pra main no {repo} com o título "{title}"',
           'Faz push da branch em que estou e cria um pull request pra main no repo {repo}, título "{title}"',
           'Cria um pull request no {repo} da minha branch atual para a main chamado "{title}"',
           'Open a pull request from the current branch to main in {repo} titled "{title}"'],
          ['manda minha branch pro {repo} e abre PR contra a main: "{title}"',
           'Preciso de um PR no {repo} com o que tá na branch atual, mirando a main, nome "{title}"'])
class OpenPrCurrent:
    def setup(env, rng):
        b = start_feature_branch(env, rng)
        return {"repo": env.local_repo, "title": rng.choice(PR_TITLES), "branch": b}

    def plan(s):
        return {"steps": [S(1, "git_status"), S(2, "git_push", branch="{{s1.branch}}"),
                          S(3, "github_create_pull_request", repo=s["repo"], title=s["title"], head="{{s1.branch}}", base="main")]}

    def verify(env, ans, s):
        return any(pr["head"] == s["branch"] and pr["base"] == "main" and pr["state"] == "open" and pr["title"] == s["title"]
                   for pr in env.gh[s["repo"]]["pulls"].values())


@template("announce_pr_title",
          ["Avisa no canal #{channel} qual é o título do PR #{n} do {repo}", "Manda no #{channel} o título do pull request {n} do repo {repo}",
           "Posta no canal {channel} o nome do PR #{n} do {repo}", "Post the title of PR #{n} from {repo} in the #{channel} channel"],
          ["o pessoal do #{channel} precisa saber o título do PR {n} do {repo}, manda lá",
           "Compartilha em #{channel} como se chama o pull request número {n} do repositório {repo}"])
class AnnouncePrTitle:
    def setup(env, rng):
        repos = [r for r in sorted(env.gh) if env.gh[r]["pulls"]]
        if not repos:
            return None
        repo = rng.choice(repos)
        n = rng.choice(sorted(env.gh[repo]["pulls"]))
        return {"repo": repo, "n": n, "channel": pick_channel(env, rng), "expect": env.gh[repo]["pulls"][n]["title"]}

    def plan(s):
        return {"steps": [S(1, "github_get_pull_request", repo=s["repo"], number=s["n"]),
                          S(2, "chat_post_message", channel=s["channel"], text=f"PR #{s['n']}: {{{{s1.title}}}}")]}

    def verify(env, ans, s):
        return posted_in(env, s["channel"], s["expect"])


@template("todo_to_issue",
          ["Procura TODO no arquivo {path} e cria uma issue no {repo} com a primeira linha encontrada como título",
           "Acha o primeiro TODO em {path} e abre uma issue no repo {repo} com ele",
           'Busca "TODO" em {path} e transforma o primeiro resultado numa issue no {repo}',
           "Find the first TODO in {path} and open an issue in {repo} with that line as the title"],
          ["tem um TODO em {path}, vira issue no {repo} (usa a primeira ocorrência como título)",
           "Cria no {repo} uma issue cujo título seja a primeira linha com TODO do arquivo {path}"])
class TodoToIssue:
    def setup(env, rng):
        cands = [p for p in sorted(env.files) if "TODO" in env.files[p]]
        if not cands:
            return None
        path = rng.choice(cands)
        line = next(ln.strip() for ln in env.files[path].splitlines() if "TODO" in ln)
        repo = pick_repo(env, rng)
        return {"path": path, "repo": repo, "expect": line.split("TODO", 1)[1].strip(" :"), "before": env.gh[repo]["next"]}

    def plan(s):
        return {"steps": [S(1, "fs_grep", pattern="TODO", path=s["path"]),
                          S(2, "github_create_issue", repo=s["repo"], title="{{s1.matches[0].line}}")]}

    def verify(env, ans, s):
        return any(s["expect"] in it["title"] for it in new_issues(env, s["repo"], s["before"]))


@template("assign_to_last_author",
          ["Atribui a issue #{n} do {repo} pro autor do último commit", "Quem fez o último commit fica responsável pela issue {n} do {repo}",
           "Descobre quem é o autor do commit mais recente e atribui a essa pessoa a issue #{n} no {repo}",
           "Assign issue #{n} in {repo} to whoever authored the latest commit"],
          ["a issue {n} do {repo} vai pra pessoa que commitou por último",
           "Coloca como responsável da #{n} ({repo}) quem assinou o último commit"])
class AssignToLastAuthor:
    def setup(env, rng):
        repo = pick_repo(env, rng)
        author = head_commit(env)["author"]
        iss = [n for n in open_issues(env, repo) if env.gh[repo]["issues"][n]["assignee"] != author]
        if not iss:
            return None
        if author not in env.gh[repo]["collaborators"]:
            env.gh[repo]["collaborators"].append(author)
        return {"repo": repo, "n": rng.choice(iss), "expect": author}

    def plan(s):
        return {"steps": [S(1, "git_log", max_count=1),
                          S(2, "github_assign_issue", repo=s["repo"], number=s["n"], assignee="{{s1.commits[0].author}}")]}

    def verify(env, ans, s):
        return env.gh[s["repo"]]["issues"][s["n"]]["assignee"] == s["expect"]


@template("merge_and_announce",
          ["Faz merge do PR #{n} do {repo} e avisa no #{channel}", "Mergeia o pull request {n} no {repo} e manda uma mensagem no canal {channel} avisando",
           "Faz o merge do PR #{n} do repo {repo}; depois comunica no #{channel}", "Merge PR #{n} in {repo} and let #{channel} know"],
          ["pode mergear a PR {n} do {repo}? avisa a galera no #{channel} depois",
           "Integra o pull request número {n} do repositório {repo} e notifica o canal #{channel}"])
class MergeAndAnnounce:
    def setup(env, rng):
        repos = [r for r in sorted(env.gh) if open_prs(env, r)]
        if not repos:
            return None
        repo = rng.choice(repos)
        return {"repo": repo, "n": rng.choice(open_prs(env, repo)), "channel": pick_channel(env, rng)}

    def plan(s):
        return {"steps": [S(1, "github_merge_pull_request", repo=s["repo"], number=s["n"]),
                          S(2, "chat_post_message", channel=s["channel"], text=f"PR #{s['n']} do {s['repo']} foi mergeado")]}

    def verify(env, ans, s):
        return env.gh[s["repo"]]["pulls"][s["n"]]["state"] == "merged" and posted_in(env, s["channel"], str(s["n"]))


@template("date_to_file_commit",
          ['Escreve a data de hoje no arquivo {path} e commita com a mensagem "{msg}"', 'Atualiza {path} com a data atual e faz commit ("{msg}")',
           'Coloca a data de hoje em {path}, adiciona e commita como "{msg}"', 'Write today\'s date to {path} and commit it with message "{msg}"'],
          ['grava a data de hoje no {path} e já commita: "{msg}"', 'Quero o {path} contendo a data atual, commitado com a mensagem "{msg}"'])
class DateToFileCommit:
    def setup(env, rng):
        return {"path": rng.choice(NEW_FILES), "msg": rng.choice(COMMIT_MSGS), "expect": env.now.date().isoformat()}

    def plan(s):
        return {"steps": [S(1, "time_now"), S(2, "fs_write_file", path=s["path"], content="{{s1.date}}"),
                          S(3, "git_add", paths=[s["path"]]), S(4, "git_commit", message=s["msg"])]}

    def verify(env, ans, s):
        c = head_commit(env)
        return s["expect"] in env.files.get(s["path"], "") and c["message"] == s["msg"] and s["path"] in c["files"]


@template("pr_first_file",
          ["Quais arquivos o PR #{n} do {repo} altera? Me mostra o conteúdo do primeiro", "Lê o primeiro arquivo modificado pelo pull request {n} do {repo}",
           "Abre o primeiro arquivo da lista de arquivos do PR #{n} no {repo}", "Show me the first file changed by PR #{n} in {repo}"],
          ["o PR {n} do {repo} mexe em uns arquivos, me mostra o primeiro deles",
           "Pega o pull request #{n} do repositório {repo} e exibe o conteúdo do primeiro arquivo alterado"])
class PrFirstFile:
    def setup(env, rng):
        R = env.gh[env.local_repo]
        prs = [n for n, pr in R["pulls"].items() if pr["files"] and pr["files"][0] in env.files]
        if not prs:
            return None
        n = rng.choice(sorted(prs))
        return {"repo": env.local_repo, "n": n, "expect": env.files[R["pulls"][n]["files"][0]]}

    def plan(s):
        return {"steps": [S(1, "github_get_pull_request", repo=s["repo"], number=s["n"]),
                          S(2, "fs_read_file", path="{{s1.files[0]}}")], "answer": "{{s2.content}}"}

    def verify(env, ans, s):
        return s["expect"].strip() in (ans or "")


@template("copy_file",
          ["Copia o conteúdo de {src} para {dst}", "Duplica o arquivo {src} como {dst}",
           "Lê {src} e grava o mesmo conteúdo em {dst}", "Copy {src} to {dst}"],
          ["faz uma cópia do {src} em {dst}", "Quero o {dst} igualzinho ao {src}"])
class CopyFile:
    def setup(env, rng):
        src = rng.choice(sorted(env.files))
        base, _, ext = src.rpartition(".")
        dst = rng.choice([f"backup/{src}", f"{base}_copy.{ext}" if base else f"{src}_copy", f"{src}.bak"])
        return {"src": src, "dst": dst, "expect": env.files[src]}

    def plan(s):
        return {"steps": [S(1, "fs_read_file", path=s["src"]), S(2, "fs_write_file", path=s["dst"], content="{{s1.content}}")]}

    def verify(env, ans, s):
        return env.files.get(s["dst"], "").strip() == s["expect"].strip()


@template("chat_to_issue",
          ["Lê a última mensagem do #{channel} e cria uma issue no {repo} com ela como título",
           "Transforma a mensagem mais recente do canal {channel} numa issue no repo {repo}",
           "Abre uma issue no {repo} com o texto da última mensagem do #{channel}",
           "Create an issue in {repo} using the latest message in #{channel} as the title"],
          ["o que mandaram por último no #{channel} vira issue no {repo}",
           "Pega a última mensagem postada em #{channel} e registra como issue no repositório {repo}"])
class ChatToIssue:
    def setup(env, rng):
        ch = pick_channel(env, rng)
        repo = pick_repo(env, rng)
        return {"channel": ch, "repo": repo, "expect": env.channels[ch][-1]["text"], "before": env.gh[repo]["next"]}

    def plan(s):
        return {"steps": [S(1, "chat_read_messages", channel=s["channel"], limit=1),
                          S(2, "github_create_issue", repo=s["repo"], title="{{s1.messages[0].text}}")]}

    def verify(env, ans, s):
        return any(s["expect"] in it["title"] for it in new_issues(env, s["repo"], s["before"]))


@template("review_by_last_author",
          ["Pede review do PR #{n} do {repo} pro autor do último commit", "Coloca quem fez o último commit como revisor do pull request {n} no {repo}",
           "Solicita revisão do PR #{n} ({repo}) ao autor do commit mais recente", "Request a review on PR #{n} in {repo} from the author of the latest commit"],
          ["quem commitou por último revisa a PR {n} do {repo}, adiciona como reviewer",
           "Adiciona como revisor do pull request número {n} do repositório {repo} a pessoa autora do último commit"],
          heldout=True)
class ReviewByLastAuthor:
    def setup(env, rng):
        repos = [r for r in sorted(env.gh) if open_prs(env, r)]
        if not repos:
            return None
        repo = rng.choice(repos)
        return {"repo": repo, "n": rng.choice(open_prs(env, repo)), "expect": head_commit(env)["author"]}

    def plan(s):
        return {"steps": [S(1, "git_log", max_count=1),
                          S(2, "github_request_reviewers", repo=s["repo"], number=s["n"], reviewers=["{{s1.commits[0].author}}"])]}

    def verify(env, ans, s):
        return s["expect"] in env.gh[s["repo"]]["pulls"][s["n"]]["reviewers"]


@template("issue_and_announce",
          ['Cria uma issue no {repo} com o título "{title}" e manda o link no #{channel}',
           'Abre a issue "{title}" no repo {repo} e avisa no canal {channel} com o link',
           'Registra uma issue "{title}" no {repo} e compartilha a URL dela no #{channel}',
           'Open an issue titled "{title}" in {repo} and post its link in #{channel}'],
          ['cria issue "{title}" no {repo} e joga o link no #{channel}',
           'No repositório {repo}, crie a issue "{title}"; em seguida divulgue o endereço dela no canal #{channel}'])
class IssueAndAnnounce:
    def setup(env, rng):
        repo = pick_repo(env, rng)
        n = env.gh[repo]["next"]
        return {"repo": repo, "title": rng.choice(ISSUE_TITLES), "channel": pick_channel(env, rng),
                "before": n, "expect": env._url(repo, "issues", n)}

    def plan(s):
        return {"steps": [S(1, "github_create_issue", repo=s["repo"], title=s["title"]),
                          S(2, "chat_post_message", channel=s["channel"], text="Nova issue: {{s1.url}}")]}

    def verify(env, ans, s):
        ok = any(it["title"] == s["title"] for it in new_issues(env, s["repo"], s["before"]))
        return ok and posted_in(env, s["channel"], s["expect"])


@template("latest_issue_comment",
          ['Comenta "{text}" na issue aberta mais recente do {repo}', 'Na última issue aberta do repo {repo}, escreve "{text}"',
           'Acha a issue aberta mais nova do {repo} e deixa o comentário "{text}"', 'Comment "{text}" on the most recent open issue in {repo}'],
          ['manda um "{text}" na issue aberta mais recente do {repo}', 'Responda à issue aberta mais nova do repositório {repo} com: "{text}"'])
class LatestIssueComment:
    def setup(env, rng):
        repo = pick_repo(env, rng)
        iss = open_issues(env, repo)
        return {"repo": repo, "text": rng.choice(COMMENTS), "target": max(iss)} if iss else None

    def plan(s):
        return {"steps": [S(1, "github_list_issues", repo=s["repo"], state="open"),
                          S(2, "github_add_issue_comment", repo=s["repo"], number="{{s1.issues[0].number}}", body=s["text"])]}

    def verify(env, ans, s):
        return any(c["body"].strip() == s["text"] for c in env.gh[s["repo"]]["issues"][s["target"]]["comments"])


@template("comment_last_hash",
          ["Comenta na issue #{n} do {repo} que foi corrigido no último commit, com o hash",
           "Pega o hash do último commit e escreve na issue {n} do {repo}: Corrigido em <hash>",
           "Avisa na issue #{n} do {repo} o hash do commit mais recente", "Comment the hash of the latest commit on issue #{n} in {repo}"],
          ["coloca na #{n} do {repo} o hash do último commit dizendo que corrigiu",
           "Informe na issue número {n} do repositório {repo} qual é o hash do commit mais recente"])
class CommentLastHash:
    def setup(env, rng):
        repo = pick_repo(env, rng)
        iss = open_issues(env, repo)
        return {"repo": repo, "n": rng.choice(iss), "expect": head_commit(env)["hash"]} if iss else None

    def plan(s):
        return {"steps": [S(1, "git_log", max_count=1),
                          S(2, "github_add_issue_comment", repo=s["repo"], number=s["n"], body="Corrigido em {{s1.commits[0].hash}}")]}

    def verify(env, ans, s):
        return any(s["expect"] in c["body"] for c in env.gh[s["repo"]]["issues"][s["n"]]["comments"])


@template("file_to_chat",
          ["Lê o arquivo {path} e manda o conteúdo no #{channel}", "Posta no canal {channel} o que está escrito em {path}",
           "Compartilha o conteúdo de {path} no #{channel}", "Post the contents of {path} to #{channel}"],
          ["joga o conteúdo do {path} no #{channel}", "Envie para o canal #{channel} o texto do arquivo {path}"],
          heldout=True)
class FileToChat:
    def setup(env, rng):
        p = rng.choice(sorted(env.files))
        return {"path": p, "channel": pick_channel(env, rng), "expect": env.files[p]}

    def plan(s):
        return {"steps": [S(1, "fs_read_file", path=s["path"]), S(2, "chat_post_message", channel=s["channel"], text="{{s1.content}}")]}

    def verify(env, ans, s):
        return posted_in(env, s["channel"], s["expect"])


@template("merge_close_announce",
          ["Faz merge do PR #{n} do {repo}, fecha a issue #{m} e avisa no #{channel}",
           "Mergeia o pull request {n} do {repo}, encerra a issue {m} e manda mensagem no canal {channel}",
           "No {repo}: merge do PR #{n}, fechar issue #{m} e notificar o #{channel}",
           "Merge PR #{n} in {repo}, close issue #{m} and notify #{channel}"],
          ["mergeia a PR {n} e fecha a issue {m} do {repo}, depois avisa o #{channel}",
           "Conclua o PR número {n} no repositório {repo} com merge, feche a issue número {m} e comunique em #{channel}"])
class MergeCloseAnnounce:
    def setup(env, rng):
        repos = [r for r in sorted(env.gh) if open_prs(env, r) and open_issues(env, r)]
        if not repos:
            return None
        repo = rng.choice(repos)
        return {"repo": repo, "n": rng.choice(open_prs(env, repo)), "m": rng.choice(open_issues(env, repo)),
                "channel": pick_channel(env, rng)}

    def plan(s):
        return {"steps": [S(1, "github_merge_pull_request", repo=s["repo"], number=s["n"]),
                          S(2, "github_close_issue", repo=s["repo"], number=s["m"]),
                          S(3, "chat_post_message", channel=s["channel"],
                            text=f"PR #{s['n']} mergeado e issue #{s['m']} fechada no {s['repo']}")]}

    def verify(env, ans, s):
        R = env.gh[s["repo"]]
        return (R["pulls"][s["n"]]["state"] == "merged" and R["issues"][s["m"]]["state"] == "closed"
                and any(p["channel"] == s["channel"] for p in env.posted))


@template("pr_with_reviewer",
          ['Abre um PR da branch atual pra main no {repo} com título "{title}" e pede review pra {user}',
           'Sobe a minha branch, cria um pull request no {repo} chamado "{title}" e coloca {user} como revisor',
           'Cria PR "{title}" no repo {repo} a partir da branch atual (base main) e solicita revisão de {user}',
           'Push the current branch, open a PR to main in {repo} titled "{title}" and request a review from {user}'],
          ['faz o PR "{title}" da branch atual no {repo} e chama {user} pra revisar',
           'Preciso que {user} revise: abra no repositório {repo} um pull request "{title}" da branch atual para a main'])
class PrWithReviewer:
    def setup(env, rng):
        b = start_feature_branch(env, rng)
        R = env.gh[env.local_repo]
        return {"repo": env.local_repo, "title": rng.choice(PR_TITLES), "branch": b,
                "user": rng.choice([u for u in R["collaborators"] if u != env.me])}

    def plan(s):
        return {"steps": [S(1, "git_status"), S(2, "git_push", branch="{{s1.branch}}"),
                          S(3, "github_create_pull_request", repo=s["repo"], title=s["title"], head="{{s1.branch}}", base="main"),
                          S(4, "github_request_reviewers", repo=s["repo"], number="{{s3.number}}", reviewers=[s["user"]])]}

    def verify(env, ans, s):
        return any(pr["head"] == s["branch"] and pr["title"] == s["title"] and pr["state"] == "open" and s["user"] in pr["reviewers"]
                   for pr in env.gh[s["repo"]]["pulls"].values())


@template("label_and_assign",
          ["Coloca a label {label} na issue #{n} do {repo} e atribui pra {user}", "Marca a issue {n} do {repo} como {label} e passa ela pra {user}",
           "Adiciona o label {label} e o responsável {user} na issue #{n} do repo {repo}", "Label issue #{n} in {repo} as {label} and assign it to {user}"],
          ["a #{n} do {repo} é {label}, etiqueta e manda pro {user}",
           "Na issue número {n} do repositório {repo}: adicionar etiqueta {label} e designar {user}"])
class LabelAndAssign:
    def setup(env, rng):
        repo = pick_repo(env, rng)
        iss = open_issues(env, repo)
        if not iss:
            return None
        n = rng.choice(iss)
        labels = [lb for lb in LABELS if lb not in env.gh[repo]["issues"][n]["labels"]]
        return {"repo": repo, "n": n, "label": rng.choice(labels), "user": rng.choice(env.gh[repo]["collaborators"])}

    def plan(s):
        return {"steps": [S(1, "github_add_labels", repo=s["repo"], number=s["n"], labels=[s["label"]]),
                          S(2, "github_assign_issue", repo=s["repo"], number=s["n"], assignee=s["user"])]}

    def verify(env, ans, s):
        it = env.gh[s["repo"]]["issues"][s["n"]]
        return s["label"] in it["labels"] and it["assignee"] == s["user"]


@template("branch_for_issue",
          ["Cria a branch {branch} pra trabalhar na issue #{n} do {repo} e comenta na issue o nome da branch",
           "Abre a branch {branch} e avisa na issue {n} do {repo} que ela foi criada",
           "Cria uma branch {branch} e deixa um comentário na issue #{n} do repo {repo} com o nome dela",
           "Create branch {branch} and comment its name on issue #{n} in {repo}"],
          ["faz a branch {branch} pra issue {n} do {repo} e registra o nome dela lá na issue",
           "Crie a branch {branch}; depois informe na issue número {n} do repositório {repo} qual branch foi criada"])
class BranchForIssue:
    def setup(env, rng):
        repo = pick_repo(env, rng)
        iss = open_issues(env, repo)
        b = new_branch_name(env, rng)
        if not iss or b in env.branches:
            return None
        return {"repo": repo, "n": rng.choice(iss), "branch": b}

    def plan(s):
        return {"steps": [S(1, "git_create_branch", name=s["branch"]),
                          S(2, "github_add_issue_comment", repo=s["repo"], number=s["n"], body="Branch criada: {{s1.name}}")]}

    def verify(env, ans, s):
        return s["branch"] in env.branches and any(s["branch"] in c["body"] for c in env.gh[s["repo"]]["issues"][s["n"]]["comments"])


@template("checkout_latest_pr_branch",
          ["Muda pra branch do PR aberto mais recente do {repo}", "Faz checkout na branch do pull request aberto mais novo do repo {repo}",
           "Troca pra branch do último PR aberto no {repo}", "Check out the branch of the most recent open PR in {repo}"],
          ["me coloca na branch da PR aberta mais nova do {repo}",
           "Quero revisar localmente o pull request aberto mais recente do repositório {repo}; mude para a branch dele"])
class CheckoutLatestPrBranch:
    def setup(env, rng):
        prs = open_prs(env, env.local_repo)
        if not prs:
            return None
        head = env.gh[env.local_repo]["pulls"][max(prs)]["head"]
        if head == env.current:
            env.current = "main"
        return {"repo": env.local_repo, "expect": head}

    def plan(s):
        return {"steps": [S(1, "github_list_pull_requests", repo=s["repo"], state="open"),
                          S(2, "git_checkout", branch="{{s1.pull_requests[0].head}}")]}

    def verify(env, ans, s):
        return env.current == s["expect"]


@template("forward_message",
          ["Repassa a última mensagem do #{channel} no #{channel2}", "Encaminha pro canal {channel2} a mensagem mais recente do canal {channel}",
           "Copia a última mensagem do #{channel} e manda no #{channel2}", "Forward the latest message from #{channel} to #{channel2}"],
          ["manda no #{channel2} o que falaram por último no #{channel}",
           "Retransmita em #{channel2} a mensagem mais recente publicada em #{channel}"])
class ForwardMessage:
    def setup(env, rng):
        a = pick_channel(env, rng)
        b = pick_channel(env, rng, exclude=(a,))
        return {"channel": a, "channel2": b, "expect": env.channels[a][-1]["text"]}

    def plan(s):
        return {"steps": [S(1, "chat_read_messages", channel=s["channel"], limit=1),
                          S(2, "chat_post_message", channel=s["channel2"], text="{{s1.messages[0].user}} disse: {{s1.messages[0].text}}")]}

    def verify(env, ans, s):
        return posted_in(env, s["channel2"], s["expect"])


@template("write_commit",
          ['Escreve "{content}" no arquivo {path} e commita com a mensagem "{msg}"', 'Salva "{content}" em {path}, adiciona no git e faz commit "{msg}"',
           'Grava o texto "{content}" em {path} e commita ("{msg}")', 'Write "{content}" to {path} and commit it as "{msg}"'],
          ['põe "{content}" no {path} e commita: "{msg}"',
           'Atualize o arquivo {path} com o conteúdo "{content}" e registre um commit com a mensagem "{msg}"'])
class WriteCommit:
    def setup(env, rng):
        return {"path": rng.choice(NEW_FILES), "content": rng.choice(CONTENTS), "msg": rng.choice(COMMIT_MSGS)}

    def plan(s):
        return {"steps": [S(1, "fs_write_file", path=s["path"], content=s["content"]), S(2, "git_add", paths=[s["path"]]),
                          S(3, "git_commit", message=s["msg"])]}

    def verify(env, ans, s):
        c = head_commit(env)
        return env.files.get(s["path"], "").strip() == s["content"] and c["message"] == s["msg"] and s["path"] in c["files"]


@template("commit_and_announce",
          ['Commita todas as alterações com a mensagem "{msg}" e avisa o hash no #{channel}',
           'Adiciona os arquivos modificados, faz commit "{msg}" e manda o hash do commit no canal {channel}',
           'Faz um commit com tudo que mudou ("{msg}") e posta o hash no #{channel}',
           'Commit all changes with message "{msg}" and post the commit hash in #{channel}'],
          ['commita o que eu mexi como "{msg}" e joga o hash no #{channel}',
           'Registre num commit "{msg}" todas as modificações pendentes e informe o hash resultante em #{channel}'])
class CommitAndAnnounce:
    def setup(env, rng):
        if not env.modified:
            for p in rng.sample(sorted(env.files), rng.randint(1, 2)):
                env.files[p] += "\n# wip\n"
                env.modified.add(p)
        return {"msg": rng.choice(COMMIT_MSGS), "files": sorted(env.modified), "channel": pick_channel(env, rng)}

    def plan(s):
        return {"steps": [S(1, "git_status"), S(2, "git_add", paths="{{s1.modified}}"), S(3, "git_commit", message=s["msg"]),
                          S(4, "chat_post_message", channel=s["channel"], text="Novo commit: {{s3.hash}}")]}

    def verify(env, ans, s):
        c = head_commit(env)
        return c["message"] == s["msg"] and set(c["files"]) == set(s["files"]) and posted_in(env, s["channel"], c["hash"])


@template("branch_checkout_write",
          ['Cria a branch {branch}, muda pra ela e escreve "{content}" em {path}', 'Abre uma branch {branch}, faz checkout e salva "{content}" no arquivo {path}',
           'Na branch nova {branch} (cria e troca pra ela), grava "{content}" em {path}',
           'Create branch {branch}, switch to it and write "{content}" to {path}'],
          ['faz uma branch {branch}, entra nela e põe "{content}" no {path}',
           'Crie a branch {branch}, mude para ela e então escreva "{content}" no arquivo {path}'])
class BranchCheckoutWrite:
    def setup(env, rng):
        b = new_branch_name(env, rng)
        if b in env.branches:
            return None
        return {"branch": b, "content": rng.choice(CONTENTS), "path": rng.choice(NEW_FILES)}

    def plan(s):
        return {"steps": [S(1, "git_create_branch", name=s["branch"]), S(2, "git_checkout", branch=s["branch"]),
                          S(3, "fs_write_file", path=s["path"], content=s["content"])]}

    def verify(env, ans, s):
        return env.current == s["branch"] and env.files.get(s["path"], "").strip() == s["content"]


@template("todo_issue_announce",
          ["Acha o primeiro TODO em {path}, abre uma issue no {repo} com ele e manda o link no #{channel}",
           "Transforma o primeiro TODO do {path} numa issue no repo {repo} e avisa no canal {channel} com o link",
           "Procura TODO em {path}, cria issue no {repo} com a primeira linha e posta a URL no #{channel}",
           "Find the first TODO in {path}, open an issue in {repo} with it and post the link in #{channel}"],
          ["o primeiro TODO do {path} vira issue no {repo}, e o link vai pro #{channel}",
           "Crie no repositório {repo} uma issue com a primeira linha TODO de {path} e divulgue o endereço em #{channel}"],
          heldout=True)
class TodoIssueAnnounce:
    def setup(env, rng):
        s = TodoToIssue.setup(env, rng)
        if s is None:
            return None
        s["channel"] = pick_channel(env, rng)
        s["url"] = env._url(s["repo"], "issues", s["before"])
        return s

    def plan(s):
        return {"steps": [S(1, "fs_grep", pattern="TODO", path=s["path"]),
                          S(2, "github_create_issue", repo=s["repo"], title="{{s1.matches[0].line}}"),
                          S(3, "chat_post_message", channel=s["channel"], text="Nova issue: {{s2.url}}")]}

    def verify(env, ans, s):
        return TodoToIssue.verify(env, ans, s) and posted_in(env, s["channel"], s["url"])


@template("last_commit_file_to_chat",
          ["Manda no #{channel} o conteúdo do primeiro arquivo alterado no último commit",
           "Posta no canal {channel} o primeiro arquivo que mudou no commit mais recente",
           "Lê o primeiro arquivo modificado no último commit e compartilha no #{channel}",
           "Post the contents of the first file changed in the latest commit to #{channel}"],
          ["o primeiro arquivo que o último commit mexeu, joga o conteúdo no #{channel}",
           "Envie para #{channel} o texto do primeiro arquivo alterado pelo commit mais novo"],
          heldout=True)
class LastCommitFileToChat:
    def setup(env, rng):
        return {"channel": pick_channel(env, rng), "expect": env.files[head_commit(env)["files"][0]]}

    def plan(s):
        return {"steps": [S(1, "git_log", max_count=1), S(2, "git_show", revision="{{s1.commits[0].hash}}"),
                          S(3, "fs_read_file", path="{{s2.files[0]}}"),
                          S(4, "chat_post_message", channel=s["channel"], text="{{s3.content}}")]}

    def verify(env, ans, s):
        return posted_in(env, s["channel"], s["expect"])


# ------------------------------------------------------------------ geração
def build_task_env(task: dict) -> tuple[DevEnv, dict]:
    """Recria o ambiente exato de uma tarefa (seed + setup determinístico)."""
    env = DevEnv(task["seed"])
    rng = random.Random(f"{task['seed']}-{task['template']}")
    slots = TEMPLATES[task["template"]].setup(env, rng)
    assert slots is not None
    return env, slots


def make_task(seed: int, tpl_name: str, split: str) -> dict | None:
    """split: 'train' usa frases de treino; 'test' usa frases exclusivas de teste; 'heldout' usa todas."""
    tpl = TEMPLATES[tpl_name]
    env = DevEnv(seed)
    rng = random.Random(f"{seed}-{tpl_name}")
    slots = tpl.setup(env, rng)
    if slots is None:
        return None
    pool = {"train": tpl.train, "test": tpl.test, "heldout": tpl.train + tpl.test}[split]
    phr = random.Random(f"{seed}-phrase").choice(pool)
    phrasing = (tpl.train + tpl.test).index(phr)
    fmt = {k: v for k, v in slots.items() if isinstance(v, (str, int))}
    request = phr.format(**fmt)
    plan = tpl.plan(slots)
    return {"id": f"{split}-{seed}-{tpl_name}", "seed": seed, "template": tpl_name, "split": split,
            "phrasing": phrasing, "request": request, "plan": plan, "n_steps": len(plan["steps"])}


def generate(split: str, n: int, seed0: int, templates: list[str]) -> list[dict]:
    out, seed, i = [], seed0, 0
    while len(out) < n:
        tpl = templates[i % len(templates)]
        t = make_task(seed, tpl, split)
        seed += 1
        if t is not None:
            out.append(t)
            i += 1
    return out


def main_templates() -> list[str]:
    return [k for k, t in TEMPLATES.items() if not t.heldout]


def heldout_templates() -> list[str]:
    return [k for k, t in TEMPLATES.items() if t.heldout]
