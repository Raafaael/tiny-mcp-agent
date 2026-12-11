# tiny-mcp-agent

**Um agente de 0.6B parâmetros que executa tarefas de 2 a 4 passos via MCP, com RAG de ferramentas e de trajetórias.**

| | Sucesso em tarefas multi-step (frases nunca vistas, n=400) |
|---|---|
| Qwen3-0.6B sem ajuste, mesmo com RAG | 65.0% |
| **Qwen3-0.6B + LoRA + RAG de trajetórias** | **95.5%** (95.0% já na primeira tentativa) |

O fine-tuning leva 22 minutos numa RTX 4060 Ti (8 GB). A inferência custa 0,43 s por tarefa.
O sucesso é medido pelo **estado final** do ambiente (o PR existe com o título certo, a issue foi fechada com
o comentário certo...), não pelo texto do plano.

```
Pedido: "Preciso que hugo revise: abra no repositório docs um pull request "Melhora mensagens de erro"
         da branch atual para a main"

s1 git_status()                          -> {"repo": "docs", "branch": "perf/search-index", ...}
s2 git_push(branch={{s1.branch}})        -> {"remote": "acme/docs", "head": "1267453"}
s3 github_create_pull_request(repo="docs", head={{s1.branch}}, base="main", title=...)  -> {"number": 8, ...}
s4 github_request_reviewers(repo="docs", number={{s3.number}}, reviewers=["hugo"])       -> {"reviewers": ["hugo"]}
Verificação de estado: OK
```
*(saída real de `scripts/demo_mcp.py`, executando via servidor MCP por stdio)*

## A ideia

Modelos minúsculos são ruins em **planejar do zero**, mas bons em **imitar**. Então o projeto põe a
inteligência na arquitetura:

| Fraqueza de um modelo de 0.6B | Solução |
|---|---|
| Não sabe quais das 39 ferramentas usar | **RAG de ferramentas**: busca semântica nas descrições MCP |
| Não sabe encadear passos | **RAG de trajetórias**: 3 pedidos parecidos já resolvidos entram no prompt |
| Erra ao copiar hashes e IDs entre passos | **Plano com referências** `{{s1.commits[0].hash}}`: quem copia é o executor |
| Se perde em contexto longo | O plano sai **numa resposta só**, sem loop de observações |
| Gera JSON ou campos inválidos | **Validação estática** contra `inputSchema`/`outputSchema` antes de executar qualquer coisa |
| Erra às vezes mesmo assim | **Correção**: amostra novos candidatos com o erro como feedback e reaproveita os passos já executados |

## Arquitetura

```mermaid
flowchart LR
    P[Pedido] --> E[Embeddings<br/>multilingual-e5-small]
    E --> TR[RAG de ferramentas<br/>39 ferramentas MCP]
    E --> MR[RAG de trajetórias<br/>3000 planos verificados]
    TR --> PR[Prompt]
    MR --> PR
    PR --> M[Qwen3-0.6B + LoRA]
    M --> J[Plano JSON com referências]
    J --> V{Valida contra<br/>input/outputSchema}
    V -- erro --> M
    V -- ok --> X[Executor<br/>resolve sN.campo]
    X -- erro da ferramenta --> M
    X <--> MCP[Servidor MCP devsim<br/>git, github, chat, fs, time]
```

- **Ambiente** (`tinyagent/env.py`): git local, GitHub, chat, arquivos e relógio simulados e **com estado**,
  mais servidores distratores (calendar, http, db, notes, email). Tudo determinístico a partir de uma seed.
- **Servidor MCP** (`tinyagent/mcp_server.py`, SDK `mcp` 2.x): expõe o ambiente por stdio, com `inputSchema` e
  `outputSchema` em cada ferramenta. Funciona com qualquer cliente MCP.
- **Cliente MCP** (`tinyagent/mcp_client.py`): o agente descobre as ferramentas via `list_tools` e converte os
  esquemas. Não precisa conhecer o servidor de antemão.
- **Tarefas** (`tinyagent/tasks.py`): 30 templates de 2 a 4 passos, cada um com frases de treino, frases
  **exclusivas de teste** e um **verificador de estado**. Um plano diferente do de referência passa, desde que o
  resultado esteja certo. Os testes garantem que o plano de referência passa e que "não fazer nada" falha.

## Resultados

| Configuração | Sucesso (2–4 passos) | 2 passos | 3 passos | 4 passos | De primeira | s/tarefa |
|---|---|---|---|---|---|---|
| Base, sem RAG (39 ferramentas no prompt)¹ | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1.13 |
| Base + RAG de ferramentas | 1.5% | 2.3% | 0.0% | 0.0% | 0.2% | 2.01 |
| Base + RAG de ferramentas e trajetórias | 65.0% | 69.5% | 55.8% | 57.4% | 47.8% | 1.61 |
| LoRA v1 (1000 exemplos, sem ruído de recuperação) | 88.0% | 93.9% | 77.9% | 75.4% | 86.0% | 0.92 |
| LoRA v2 (1000 exemplos, com ruído de recuperação)² | 94.5% | 97.7% | 97.4% | 77.0% | 94.2% | 0.42 |
| LoRA v2 (3000 exemplos), **sem** RAG de trajetórias | 22.8% | 33.6% | 3.9% | 0.0% | 21.8% | 1.92 |
| **LoRA v2 (3000 exemplos) + RAG completo** | **95.5%** | 97.3% | 100% | 82.0% | 95.0% | 0.43 |

*Split `test`: 400 tarefas dos 26 templates de treino, só com frases que nunca aparecem no treino, em cenários
novos (repositórios, issues, branches e commits sorteados com outras seeds).*

¹ Só 100 tarefas e sem rodadas de correção: com as 39 ferramentas no prompt, a avaliação completa levaria mais de
2 horas, e com RAG de ferramentas o resultado já era 1.5%.
² Comparação justa com a v1: os dois checkpoints viram os mesmos 1000 exemplos. A v2 usou batch 4 (o dobro de
passos de otimização), e esse é o único outro fator que muda.

**Generalização para tipos de tarefa novos** (split `heldout`: 160 tarefas de 4 templates que nunca aparecem no
treino nem na memória de trajetórias):

| Configuração | Sucesso | 2 passos | 3 passos | 4 passos |
|---|---|---|---|---|
| Base + RAG completo | 6.2% | 11.2% | 2.5% | 0.0% |
| LoRA v2 + RAG completo | 15.6% | 28.7% | 5.0% | 0.0% |

### O que os números mostram

1. **O RAG de trajetórias é a maior alavanca.** Só com 3 exemplos resolvidos no prompt, o modelo base vai de 1.5%
   para 65.0%. No modelo ajustado, tirar os exemplos derruba o sucesso de 95.5% para 22.8%. A memória traz a
   estrutura do plano **e** as ferramentas certas: o recall de ferramentas cai de 99.6% para 62% sem ela.
2. **O fine-tuning resolve o resto.** De 65.0% para 95.5%, e de 47.8% para 95.0% na primeira tentativa. Como
   quase não precisa de correção, a inferência fica 3,7× mais rápida.
3. **Treinar com o ruído da recuperação importa.** Na v1, quase todo exemplo de treino tinha na memória a mesma
   frase, e o modelo aprendeu a "copiar o primeiro exemplo". No teste, com frases novas, o primeiro exemplo às vezes
   é de outro tipo, e ele copiava errado. A v2 simula isso no treino: em 50% dos casos tira da memória as tarefas
   com a mesma frase, em 20% tira o tipo de tarefa inteiro, e embaralha a ordem dos exemplos. Com os mesmos 1000
   exemplos vistos, o sucesso sobe de 88.0% para 94.5% (3 passos: de 77.9% para 97.4%).
4. **Modelos pequenos "fingem" que terminaram.** Sem exemplos, o modelo base fazia 1 chamada, inventava valores
   (`"number": 1`) e respondia "Sofia foi definida como responsável". Em 208 de 400 casos o plano rodou sem erro
   e estava errado. Só a verificação do estado final pega isso.

## Limitações

- **Composições novas.** Em tipos de tarefa nunca vistos, o modelo acerta 15.6% (o base, 6.2%). Ele "encaixa" o
  pedido no template conhecido mais próximo: "posta no #canal o primeiro arquivo do último commit" vira "lê o
  primeiro arquivo do último commit" e para antes do último passo. O modelo aprendeu 26 composições, não a compor.
- **Vocabulário fora do treino.** Os 4 passos ficam em 82% por causa de um template: nas frases de teste
  "sobe pro github" e "enviadas pro servidor", o modelo, que só viu "faz push"/"manda pro remoto", troca
  `git_push` por `chat_post_message`. Não ajustei descrições nem dados depois de ver esses erros, para não vazar
  o teste para o treino.
- **Ambiente simulado.** Os servidores imitam git, GitHub e chat com estado, mas não são os reais. Trocar pelo
  servidor oficial do GitHub exige só apontar o cliente MCP para ele, mas os planos de treino teriam de ser
  regerados com os nomes e esquemas das ferramentas de lá.
- **Frases geradas por template.** Seis formulações por tipo de tarefa é pouca variedade perto da linguagem real.

Próximos passos naturais: gerar cadeias de ferramentas aleatórias com frases variadas para ensinar
**composição**, e guardar na memória as trajetórias bem-sucedidas em uso real (`TrajectoryMemory.add`), para o
agente melhorar sem novo treino.

## Como rodar

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python -m pytest -q                                   # simulador, verificadores e integração MCP (63 testes)
python scripts/make_data.py                           # gera train/test/heldout
python scripts/train_lora.py --epochs 1 --bs 4 --out checkpoints/lora
python scripts/evaluate.py --name lora --adapter checkpoints/lora
python scripts/evaluate.py --name lora-heldout --adapter checkpoints/lora --split heldout
python scripts/demo_mcp.py --adapter checkpoints/lora --task 18     # ponta a ponta via MCP (stdio)
python scripts/report.py                              # tabela com todos os resultados
```

`TINY_BASE_MODEL` aceita uma pasta local com os pesos, em vez de baixar `Qwen/Qwen3-0.6B`.
No Windows, `--vram-fraction` evita que o driver "transborde" a VRAM para a RAM, o que deixa o treino ~4× mais lento.

Para usar o servidor simulado num cliente MCP (Claude Desktop, Claude Code, VS Code, MCP Inspector):

```json
{"mcpServers": {"devsim": {"command": "python", "args": ["-m", "tinyagent.mcp_server", "--seed", "7"], "cwd": "<pasta do projeto>"}}}
```

## Estrutura

```
tinyagent/
  env.py         ambiente simulado + registro de ferramentas (esquemas de entrada e saída)
  tasks.py       30 templates de tarefa com verificadores de estado
  plan.py        parsing, validação estática e execução de planos com referências
  retrieval.py   embeddings, índice de ferramentas e memória de trajetórias
  prompts.py     montagem do prompt
  model.py       planejador (Qwen3-0.6B base ou com LoRA)
  agent.py       RAG -> plano -> validação -> execução -> correção
  mcp_server.py  servidor MCP (stdio)
  mcp_client.py  cliente MCP síncrono para o executor
scripts/         make_data, train_lora, evaluate, demo_mcp, report
tests/           verificadores, validação e integração MCP
data/            tarefas geradas (train, test, heldout)
results/         métricas e cada plano gerado, por configuração (JSON)
```

## Licença

MIT. Veja [LICENSE](LICENSE).
