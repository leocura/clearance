# Auditoria do Codebase — Clearance

**Escopo:** Revisão estática completa e análise de alinhamento arquitetural em `daemon/`, `hook/`, `trainer/`, `scripts/`, `prompts.jsonl`, `plan.md` e `README.md`.  
**Data:** 2026-12-10

---

## Resumo Executivo

A arquitetura geral — isolar o treino offline SetFit (`.venv-train`) de um daemon leve em INT8 ONNX via Unix socket (`.venv-runtime`) e de um hook `PreInvocation` 100% stdlib para o `agy` — está bem alinhada com os objetivos de latência e isolamento de dependências. Destaques positivos incluem a deteção automática de pooling (`cls_norm`) em `trainer/export.py` e a geração de `model_card.json` em `scripts/retrain.sh`.

Foram identificados **18 problemas concretos** (incluindo 5 falhas de comportamento e ML não cobertas na auditoria anterior) distribuídos por concorrência, higiene do hook, qualidade de dados, atomicidade de deploy e dívida técnica.

---

## Achados por Severidade

### Alta

#### 1. Bug estrutural em `STAGE1_PATH_RE` deixa escapar `plan.md`, caminhos absolutos e caminhos com pontuação
- **Localização:** `hook/clearance_hook.py` (`STAGE1_PATH_RE`)
- **Problema:**
  1. Os prefixos `~?/` e `(?:\.\.?/)` estão ligados diretamente a `(?:\s|$|:)`, fazendo match apenas com `/` ou `./` isolados — caminhos absolutos (`/home/leocura/app.py`) e diretórios sem extensão (`src/api/auth`) falham o Stage 1.
  2. Ficheiros na raiz sem barra (`plan.md`, `server.py`, `hooks.json`) não fazem match. Prompts do fluxo de fases como `"Read plan.md first and implement Phase 2"` escapam ao Stage 1 e vão para inferência no modelo.
  3. Caminhos entre aspas, crases, parênteses ou seguidos de pontuação (`"src/app.py"`, `(daemon/server.py)`, `trainer/train.py.`) também falham os limites `(?:^|\s)` e `(?:\s|$|:)`.
- **Recomendação:** Reescrever `STAGE1_PATH_RE` para aceitar delimitadores comuns (`"`, `'`, `` ` ``, `(`, `)`, `,`, `.`, `;`, `:`), caminhos absolutos/relativos com múltiplos segmentos e ficheiros isolados com extensões conhecidas (ex.: `.md`, `.py`, `.ts`, `.json`, `.sh`).

#### 2. `mark_conversation_seen()` desativa o hook para o resto da conversa mesmo sem disparar ou em falha do daemon
- **Localização:** `hook/clearance_hook.py` (`run_hook`)
- **Problema:**
  1. `mark_conversation_seen(conversation_id)` é chamado *antes* de `query_daemon()`. Se o daemon estiver reiniciando ou estourar o timeout (`result is None`), a conversa fica marcada permanentemente sem nunca ter passado por inferência.
  2. Mesmo quando o daemon responde `triggered == False`, a conversa é marcada como vista. Um Turno 1 inocente (ex.: uma pergunta rápida ou pedido claro) silencia o hook para o Turno 2, mesmo que o usuário peça algo vago depois (`"now build an admin panel"`).
- **Recomendação:** Chamar `mark_conversation_seen(conversation_id)` apenas depois que `query_daemon()` retornar sucesso **e** `triggered is True`.

#### 3. Loop `accept()` síncrono em `daemon/server.py` bloqueia todos os clientes concorrentes
- **Localização:** `daemon/server.py` (`handle_connection`, `serve`)
- **Problema:** `serve()` aceita uma conexão e executa `handle_connection()` sincronamente até EOF com `conn.settimeout(2.0)`. Se um cliente mantiver o socket aberto ou travar no meio de uma linha, o daemon inteiro bloqueia por até 2,0 s — excedendo o timeout fail-open de `0.5 s` de `clearance_hook.py`.
- **Recomendação:** Atender cada conexão num `ThreadPoolExecutor(max_workers=4)` (ou `selectors`/`asyncio`), com deadline curto por requisição (ex.: `0.5 s`) e uma requisição por conexão caso conexões persistentes não sejam necessárias.

#### 4. `trainer/export.py` sobrescreve `out_dir` antes de `verify_parity()` rodar
- **Localização:** `trainer/export.py` (`main`)
- **Problema:** `--out-dir` aponta por padrão para `~/.local/share/clearance/model`. O script grava `tokenizer.json`, `head.json` e `model_quantized.onnx` diretamente em `out_dir` *antes* de chamar `verify_parity()`. Se `export.py` for executado fora de `retrain.sh` e a paridade falhar, o diretório de produção já terá sido corrompido.
- **Recomendação:** Exportar primeiro para um diretório temporário de staging, rodar `verify_parity()` nos ficheiros de staging e só mover para `out_dir` após a aprovação.

#### 5. Troca não-atómica de 3 ficheiros em `scripts/retrain.sh`
- **Localização:** `scripts/retrain.sh`
- **Problema:** O script move `model_quantized.onnx`, `tokenizer.json` e `head.json` um a um dentro de um `for` para `${MODEL_DIR}`. Uma falha no meio do loop ou um reinício concorrente do daemon pode deixar o bundle com versões misturadas.
- **Recomendação:** Preparar o bundle completo num diretório irmão (`${MODEL_DIR}.new`) e fazer swap no nível de diretório (com backup `.prev` e rollback em caso de erro).

---

### Média

#### 6. Viés de distribuição em `prompts.jsonl` e ausência de filtro de perguntas no Stage 1
- **Localização:** `prompts.jsonl`, `hook/clearance_hook.py` (`is_stage1_skip`)
- **Problema:** Os 60 exemplos `label: 0` em `prompts.jsonl` são quase exclusivamente comandos imperativos de implementação claros — não há exemplos de perguntas exploratórias, pedidos de explicação, code review ou comandos operacionais curtos (`"how does auth work here?"`, `"why did this test fail?"`, `"review the diff"`). Como `is_stage1_skip()` também não filtra perguntas (`what`/`why`/`how`/`explain`), perguntas abertas no Turno 1 caem fora da distribuição de treino e arriscam falsos positivos de `/grill-me`.
- **Recomendação:** Adicionar filtro de perguntas puras/debug no Stage 1 e incluir 15–20 exemplos reais de perguntas e comandos operacionais curtos como `label: 0` em `prompts.jsonl`.

#### 7. Duplicados com labels contraditórios passam em silêncio em `scripts/retrain.sh`
- **Localização:** `scripts/retrain.sh` (bloco de validação `[1/5]`)
- **Problema:** O validador apenas conta `duplicates += 1` e sobrescreve `seen_texts[text] = label` sem abortar nem deduplicar. No ciclo de active learning, se um prompt corrigido for adicionado ao fim de `prompts.jsonl` mantendo uma versão antiga com label oposto, o modelo treinará com sinais conflitantes sem aviso.
- **Recomendação:** Normalizar o texto (strip/whitespace) na validação, **falhar com erro** se o mesmo texto aparecer com labels conflitantes, e deduplicar ocorrências idênticas antes do split em `trainer/train.py`.

#### 8. Saturação do threshold sweep em 24 amostras + ausência de holdout fixo
- **Localização:** `trainer/train.py` (`sweep_thresholds`, `train_test_split`)
- **Problema:**
  1. Com apenas 24 exemplos na validação, todos os thresholds entre `0.50` e `0.90` produzem métricas idênticas, escolhendo `0.80` apenas por critério de desempate.
  2. A cada retreino com novos exemplos em `prompts.jsonl`, o split 80/20 com `random_state=42` embaralha novamente todo o conjunto, sem holdout fixo — impossibilitando comparar versões de forma honesta e criando risco de vazamento com quase-duplicados.
  3. O modelo exportado descarta 20% dos dados disponíveis no treino final.
- **Recomendação:** Manter um `eval.jsonl` fixo separado de `prompts.jsonl` para avaliação consistente, ou calibrar o threshold via K-fold CV e retreinar em 100% dos dados antes de exportar.

#### 9. Limite de paridade INT8 (`2e-2`) contradiz `plan.md` e `README.md` (`1e-3`)
- **Localização:** `trainer/export.py`, `plan.md`, `README.md`
- **Problema:** `plan.md` e `README.md` documentam paridade `< 1e-3`, mas `export.py` aplica `1e-3` apenas ao ONNX FP32 e usa `--max-quant-diff 2e-2` para o ONNX INT8 (onde o desvio real fica em torno de `9e-3`).
- **Recomendação:** Manter os dois gates em `export.py` (`FP32 < 1e-3` e `INT8 < 2e-2` com `0` flips no threshold) e atualizar `plan.md` e `README.md` para refletir a regra real.

#### 10. Leitura de linha e tokenização sem limite de tamanho em `daemon/server.py`
- **Localização:** `daemon/server.py` (`ClearanceModel.predict`, `handle_connection`)
- **Problema:** `for raw_line in reader:` aceita linhas de tamanho arbitrário e `self.tokenizer.encode(...)` tokeniza a string inteira em Rust antes de truncar em 512 tokens. Um prompt muito grande que passe pelo Stage 1 causa pico de memória e latência.
- **Recomendação:** Limitar o tamanho máximo da linha lida (ex.: 64 KiB) e fatiar `text[:8192]` antes de chamar `tokenizer.encode()`.

#### 11. `socket.makefile()` sem context manager (`with`)
- **Localização:** `hook/clearance_hook.py` (`query_daemon`), `daemon/server.py` (`handle_connection`)
- **Problema:** `reader = sock.makefile(...)` não é fechado explicitamente via `with`. No CPython, `makefile()` incrementa `_io_refs` no socket, mantendo o file descriptor aberto até o GC (problema em testes ou chamadas repetidas no mesmo processo).
- **Recomendação:** Envolver ambos os usos em `with sock.makefile(...) as reader:`.

#### 12. Fragilidades no `scripts/retrain.sh` (smoke test, regex em stdout e parsing de flags)
- **Localização:** `scripts/retrain.sh`
- **Problema:**
  1. O smoke test acessa `os.environ["XDG_RUNTIME_DIR"]` diretamente, quebrando se a variável não estiver definida (sem o fallback `/run/user/{os.getuid()}` usado no daemon e no hook).
  2. As métricas de paridade do `model_card.json` são extraídas via regex do stdout de `export.py`, podendo virar `null` silenciosamente em qualquer mudança de log.
  3. As flags `--prompts`, `--model-dir` e `--threshold` leem `$2` sem verificar `$# -ge 2`, gerando erro bruto de `set -u`.
- **Recomendação:** Adicionar fallback de `XDG_RUNTIME_DIR`, fazer `export.py` gravar um `export_metrics.json` estruturado e validar `$# -ge 2` no `case` de argumentos.

---

### Baixa / Dívida Técnica

#### 13. `decisions.jsonl` sem contexto de threshold/conversa e com `ensure_ascii=True`
- **Localização:** `hook/clearance_hook.py` (`log_decision`)
- **Problema:** O log grava apenas `ts`, `prompt`, `prob` e `triggered`, sem o `threshold` vigente no momento (dificultando auditoria histórica após retreinos) nem `conversation_id`. Além disso, `ensure_ascii=True` escapa acentos em prompts não-ASCII.
- **Recomendação:** Retornar `threshold` na resposta do daemon (opcionalmente) ou registar `conversation_id` e usar `ensure_ascii=False`.

#### 14. 253,6 MiB de ficheiros temporários ONNX/quantização órfãos na raiz do repositório
- **Localização:** Raiz do workspace local (`*.data`, `sym_shape_infer_temp.onnx`)
- **Problema:** Ficheiros intermediários gerados pelo `onnxruntime.quantization` quando executado com CWD na raiz do projeto.
- **Recomendação:** Remover os ficheiros órfãos locais e executar `quantize_dynamic` com CWD dentro do `TemporaryDirectory` (ou `use_external_data_format=False`).

#### 15. Lógica duplicada entre `export.py`, `server.py` e `clearance_hook.py`
- **Localização:** `apply_pooling()`, `sigmoid()`, `default_socket_path()` / `get_socket_path()`
- **Problema:** Qualquer ajuste de pooling ou caminho de socket precisa ser sincronizado manualmente entre múltiplos ficheiros.
- **Recomendação:** Manter `clearance_hook.py` autocontido (zero dependências), mas extrair um módulo mínimo partilhado entre `export.py` e `server.py` ou cobrir ambos com testes de paridade.

#### 16. Lacunas de validação de schema e suposição de `classes_ == [0, 1]`
- **Localização:** `trainer/train.py` (`load_prompts`, `predict_proba`), `trainer/export.py` (`head_data`)
- **Problema:**
  1. `train.py` aceita booleanos (`True`/`False`) em `label not in (0, 1)` e permite `text` vazio/só espaços.
  2. `train.py` usa índice fixo `[:, 1]` em `predict_proba()` em vez de consultar `classes_.index(1)`.
  3. `export.py` assume `classes_ == [0, 1]` ao ler `coef_[0]` e `intercept_[0]`.
- **Recomendação:** Alinhar `load_prompts()` com a validação estrita de `retrain.sh`, indexar por `classes_.index(1)` em `train.py` e fazer `assert classes == [0, 1]` em `export.py`.

#### 17. Crescimento ilimitado de estado local e logs em texto plano
- **Localização:** `hook/clearance_hook.py` (`log_decision`, `mark_conversation_seen`)
- **Problema:** `~/.local/state/clearance/decisions.jsonl` cresce indefinidamente com prompts em texto plano; marcadores em `clearance-seen/` nunca são limpos.
- **Recomendação:** Adicionar rotação simples para `decisions.jsonl` (ex.: acima de 5–10 MiB) e limpeza periódica de marcadores antigos.

#### 18. Ausência de testes automatizados e `plan.md` desatualizado
- **Localização:** Raiz do projeto, `plan.md`
- **Problema:** Não há suíte de testes unitários/integração para regexes do Stage 1, comportamento fail-open do hook ou protocolo do daemon; as Fases 1–4 em `plan.md` continuam com checkboxes `- [ ]` desmarcados.
- **Recomendação:** Adicionar uma suíte leve em `unittest`/`pytest` cobrindo `hook/` e `daemon/` e atualizar os checkboxes de `plan.md`.

---

## Ordem Sugerida de Correção

1. **Hook (`hook/clearance_hook.py`):** Corrigir `STAGE1_PATH_RE`, adicionar filtro de perguntas no Stage 1, mover `mark_conversation_seen()` para `triggered is True` e fechar `makefile()` com `with`.
2. **Daemon (`daemon/server.py`):** Trocar loop síncrono por `ThreadPoolExecutor`, limitar tamanho de linha/prompt e fechar `makefile()` com `with`.
3. **Dataset e Treino (`prompts.jsonl`, `trainer/train.py`):** Adicionar negativos de perguntas/comandos operacionais, deduplicação com deteção de conflito de labels e estratégia de holdout fixo.
4. **Export e Deploy (`trainer/export.py`, `scripts/retrain.sh`):** Staging pré-paridade no `export.py`, swap atómico de diretório no `retrain.sh`, `export_metrics.json` estruturado e fallback de `XDG_RUNTIME_DIR`.
5. **Higiene e Testes:** Criar testes automatizados para `hook/` e `daemon/` e atualizar `plan.md` e `README.md`.