# Clearance v2 Implementation Plan — Multi-Axis (`lang`, `type`, `vague`)

O novo plano substitui o pipeline de eixo único por um **intérprete de 3 eixos (`lang`, `type`, `vague`)** no mesmo daemon Unix-socket e sem adicionar nenhuma dependência nova ao `.venv-runtime` (`onnxruntime`, `tokenizers`, `numpy` continuam suficientes).

### Arquitetura Alvo: 3 Classificadores Desacoplados

| Eixo | Classes | Modelo | Custo em Runtime | Por que separado |
| --- | --- | --- | --- | --- |
| **`lang`** | `eng`, `por` | TF-IDF `char_wb` (2–4) + `LogisticRegression` em NumPy puro | `< 0,5 ms` | Separação morfológica quase perfeita, inclusive sem acento e com typos |
| **`type`** | `code`, `doc`, `legal` | TF-IDF (`word` 1–2 + `char_wb` 3–5) + `LogisticRegression` em NumPy puro | `< 1 ms` | Imune ao colapso do espaço de embeddings causado pela loss contrastiva de vagueza do SetFit |
| **`vague`** | `0` (claro), `1` (vago) | SetFit (`intfloat/multilingual-e5-small`, prefixo `"query: "`) em ONNX INT8 | `~15–35 ms` | Único julgamento pragmático/semântico; usa threshold próprio por `type` |

O bundle em `~/.local/share/clearance/model/` passa de 3 para **5 artefatos**: `model_quantized.onnx`, `tokenizer.json`, `head.json` (vagueza + `thresholds_by_type`), `lang_head.json` e `type_head.json`.

## Current State

- **Workspace:** `/home/leocura/Projects/clearance/`
  - v1 (`BAAI/bge-small-en-v1.5`, eixo único `vague`) está implementada e funcional (`trainer/`, `daemon/`, `hook/`, `scripts/`, `tests/`).
  - **Fase 1 concluída:**
    - `prompts.jsonl` atualizado com os **338** registros multi-eixo (`text`, `label`, `lang`, `type`), com a ambiguidade dos dois exemplos de Stripe resolvida (`"Build a sync worker that processes Stripe events in order..."` ajustado para `label: 1`, alinhado com `"Build a FastAPI webhook handler with Stripe signature verification..."`).
    - Criado `scripts/split_dataset.py` (agrupamento de quase-duplicados via Union-Find + split estratificado determinístico por `(lang, type, label)` com `seed=42`), gerando `train.jsonl` (**270** linhas) e `eval.jsonl` (**68** linhas) fixos.
    - Validação multi-eixo centralizada em `clearance_common.py` (`load_prompt_records`, `summarize_prompt_distribution`) e integrada em `trainer/train.py` e `scripts/retrain.sh`.
  - **Fase 2 concluída:**
    - Implementado `TfidfLinearHead` em `clearance_common.py` (NumPy + stdlib apenas, suportando `word`, `char_wb`, `sublinear_tf`, normalização L2, blocos `FeatureUnion` e cabeças binária/multiclasse).
    - `trainer/train.py` atualizado para treinar os 3 eixos em uma única execução:
      - `lang` (`char_wb` 2–4 + `LogisticRegression`): `accuracy=1.0000`, `macro_f1=1.0000` em `eval.jsonl` (68 prompts).
      - `type` (`FeatureUnion(word 1–2, char_wb 3–5)` + `LogisticRegression`): `accuracy=0.8235`, `macro_f1=0.7240` em `eval.jsonl` (`code` 43/43, `doc` 6/12, `legal` 7/13).
      - `vague` migrado para `intfloat/multilingual-e5-small` com `--prefix` automático (`"query: "` para modelos `e5`), sweep de threshold global (`0.80`, `Prec=0.968`, `Rec=0.909`, `F1=0.938`) e `thresholds_by_type` (`code: 0.80`, `doc: 0.80`, `legal: 0.80`), além de relatório por fatia `(lang, type)` (`eng/code` F1 `0.963`, `por/code` F1 `1.000`, `por/doc` F1 `0.909`, `por/legal` F1 `0.833`).
    - `trainer/export.py` atualizado para exportar o bundle de 5 artefatos para `~/.local/share/clearance/model/` (`model_quantized.onnx` 153.31 MiB, `tokenizer.json`, `head.json`, `lang_head.json`, `type_head.json`) e gravar `trainer/.build/export_metrics.json`.
    - **Decisão chave de quantização INT8:** no `multilingual-e5-small` (XLM-R), a quantização dinâmica padrão (`QUInt8`) gerava outliers de ativação nas camadas densas FFN (`max_abs_diff=0.885`). Quantizar com `QuantType.QInt8`, `per_channel=True`, `reduce_range=True`, `MatMulConstBOnly=True` mantendo os 24 nós `MatMul`/`Gemm` de `intermediate/dense` e `output/dense` (não-atenção) em FP32 atingiu paridade FP32 `2.55e-07`, INT8 `max_abs_diff=1.22e-02` (`mean=6.34e-04`, `0` flips) e paridade lexical NumPy vs `scikit-learn` `4.44e-16` (`lang`) / `7.77e-16` (`type`) com `0` divergências.
    - Suíte existente em `.venv-runtime/bin/python -m unittest discover -s tests -v` passando (`13` testes OK).
  - **Fase 3 concluída:**
    - `daemon/server.py` atualizado para inferência multi-eixo (`lang`, `type`, `vague`) reutilizando `TfidfLinearHead` de `clearance_common.py`, carregando `lang_head.json` e `type_head.json` em `ClearanceModel.__init__` com fallback opcional para bundles v1 de 3 arquivos, selecionando `active_threshold = self.thresholds_by_type.get(pred_type, self.threshold)` em `ClearanceModel.predict(text)` e retornando `prob`, `trigger`, `threshold`, `lang`, `lang_prob`, `type`, `type_prob` e `latency_ms`.
    - `scripts/retrain.sh` atualizado para: usar o split fixo `train.jsonl` + `eval.jsonl` quando alinhado a `prompts.jsonl` (com fallback para `prompts.jsonl` menos `eval.jsonl` quando novos exemplos forem adicionados, além da opção `--eval`), validar e promover os 5 artefatos no swap atômico, elevar o timeout do socket pós-restart de `5s` para `10s`, validar os 4 quadrantes (`eng/code`, `por/code`, `por/doc`, `por/legal`) no smoke test e registrar todos os 5 artefatos + métricas lexicais/paridade em `trainer/.build/model_card.json`.
    - **Decisão chave de treino/quantização no retreino:** passar `prompts.jsonl` ordenado por `(lang, type, label)` direto ao SetFit alterava a amostragem de pares e gerou um outlier INT8 (`max_abs_diff=0.1024`) em um ponto próximo de `0.40`; manter o split embaralhado fixo `train.jsonl` + `eval.jsonl` preservou paridade INT8 `max_abs_diff=1.22e-02` (`0` flips) e `F1=0.938`.
    - Testes em `tests/test_daemon.py` expandidos para cobrir `TfidfLinearHead`, bundle de 5 artefatos com `thresholds_by_type`, fallback de 3 artefatos e serialização no socket: `.venv-runtime/bin/python -m unittest discover -s tests -v` passando (`16` testes OK).
    - `bash scripts/retrain.sh` executado com sucesso: `clearance.service` ativo, bundle de 5 artefatos (`172.669 MiB`) promovido em `~/.local/share/clearance/model/`, smoke test dos 4 quadrantes aprovado (`eng/code` `17.388 ms`, `por/code` `13.966 ms`, `por/doc` `16.224 ms`, `por/legal` `14.811 ms`; máxima `17.388 ms` < 50 ms).
  - **Fase 4 concluída:**
    - `hook/clearance_hook.py` atualizado para suporte multi-eixo e PT-BR:
      - `STAGE1_PATH_RE` ajustado para manter o bypass de código/configuração e excluir extensões documentais (`.pdf`, `.doc`, `.docx`, `.xls`, `.xlsx`, `.csv`) tanto em nomes isolados quanto em caminhos com diretórios.
      - `STAGE1_OPT_OUT_RE` expandido com opt-outs em PT-BR (`só faz`/`so faz`, `sem pergunta(s)`, `vai direto`, `pula o grill`, `pode fazer direto`, `não pergunta`/`nao pergunta`).
      - `query_daemon()` atualizado para ler `prob`, `trigger`, `threshold`, `lang`, `lang_prob`, `type` e `type_prob` (mantendo compatibilidade caso campos lexicais estejam ausentes).
      - Substituído `GRILL_SYSTEM_MESSAGE` por `GRILL_TEMPLATES` (`code`, `doc`, `legal`) + `LANG_INSTRUCTIONS` (`por`/`eng`) via `build_grill_message(prompt_type, lang)`.
      - `log_decision()` atualizado para registrar `lang`, `lang_prob`, `type`, `type_prob` e `threshold` em `~/.local/state/clearance/decisions.jsonl`.
    - Testes atualizados e expandidos em `tests/test_hook.py` e `tests/test_daemon.py`:
      - `.venv-runtime/bin/python -m unittest discover -s tests -v`: **21** testes passando (`OK`).
      - `/usr/bin/python3 -m unittest tests/test_hook.py -v`: **14** testes passando (`OK`).
    - Verificação end-to-end contra o daemon ativo (`clearance.service`):
      - `"analisa essa matrícula anexa e vê se tem algum problema"` → injetou template `doc` em `pt-BR` e gravou `lang="por"`, `type="doc"`, `threshold=0.8` em `~/.local/state/clearance/decisions.jsonl`.
      - `"build an admin panel for ops"` → injetou template `code` em inglês e gravou `lang="eng"`, `type="code"`, `threshold=0.8` em `~/.local/state/clearance/decisions.jsonl`.
    - `README.md` atualizado com o contrato Unix-socket multi-eixo, o bundle de 5 artefatos, os campos estendidos de `decisions.jsonl` e o fluxo de retreino com `scripts/split_dataset.py`, `train.jsonl` e `eval.jsonl`.
  - **Próximo passo:** Plano Clearance v2 concluído em todas as 4 fases.

## Important File Paths

- Dataset & Splits:
  - `/home/leocura/Projects/clearance/prompts.jsonl`
  - `/home/leocura/Projects/clearance/train.jsonl`
  - `/home/leocura/Projects/clearance/eval.jsonl`
  - `/home/leocura/Projects/clearance/scripts/split_dataset.py`
- Plan: `/home/leocura/Projects/clearance/plan.md`
- Shared Helpers:
  - `/home/leocura/Projects/clearance/clearance_common.py`
- Offline Trainer:
  - `/home/leocura/Projects/clearance/.venv-train/`
  - `/home/leocura/Projects/clearance/trainer/train.py`
  - `/home/leocura/Projects/clearance/trainer/export.py`
  - `/home/leocura/Projects/clearance/trainer/.build/train_metrics.json`
  - `/home/leocura/Projects/clearance/trainer/.build/export_metrics.json`
  - `/home/leocura/Projects/clearance/trainer/.build/model_card.json`
- Exported Model Bundle (5 artefatos):
  - `~/.local/share/clearance/model/model_quantized.onnx`
  - `~/.local/share/clearance/model/tokenizer.json`
  - `~/.local/share/clearance/model/head.json`
  - `~/.local/share/clearance/model/lang_head.json`
  - `~/.local/share/clearance/model/type_head.json`
- Warm Inference Daemon:
  - `/home/leocura/Projects/clearance/.venv-runtime/`
  - `/home/leocura/Projects/clearance/daemon/server.py`
  - `/home/leocura/Projects/clearance/daemon/clearance.service`
  - Socket: `$XDG_RUNTIME_DIR/clearance.sock`
- `agy` Hook & State:
  - `/home/leocura/Projects/clearance/hook/clearance_hook.py`
  - `~/.local/state/clearance/decisions.jsonl`
- Retrain Loop, Docs & Tests:
  - `/home/leocura/Projects/clearance/README.md`
  - `/home/leocura/Projects/clearance/scripts/retrain.sh`
  - `/home/leocura/Projects/clearance/tests/test_daemon.py`
  - `/home/leocura/Projects/clearance/tests/test_hook.py`

---

### Fase 1: Schema Multi-Eixo e Holdout Fixo Estratificado

**Objetivo:** Promover o novo dataset (`rev_prompts.jsonl`) para a fonte oficial com validação dos 3 eixos e travar um `eval.jsonl` fixo para comparações honestas entre iterações.

- [x] Substituir `prompts.jsonl` pelo dataset novo com schema obrigatório `{"text": str, "label": 0|1, "lang": "eng"|"por", "type": "code"|"doc"|"legal"}`.
- [x] Resolver a ambiguidade dos dois exemplos de webhook Stripe (`"Build a sync worker that processes Stripe events in order..."` marcado `0` vs. `"Build a FastAPI webhook handler with Stripe signature verification..."` marcado `1`) para não gerar pares contrastivos contraditórios.
- [x] Criar script/passo de split gerando `train.jsonl` (~80%) e `eval.jsonl` (~20%) **fixos**, estratificados na tupla `(label, lang, type)`, garantindo que pares quase-duplicados (mesma instrução em registro formal e informal) fiquem sempre no mesmo lado do split.
- [x] Atualizar a validação em `trainer/train.py` e `scripts/retrain.sh` para exigir e auditar distribuição de `lang`, `type` e `label`.

> **Restrição conhecida do dataset:** `eng` contém apenas exemplos de `code` (não há `eng/doc` nem `eng/legal`). Manter `lang` e `type` como classificadores independentes evita que o modelo aprenda o atalho falso `eng → code`, mas métricas em inglês fora de código ficam sem cobertura até entrarem exemplos reais.

**Verificação:**

```bash
python3 -c 'import json; from collections import Counter
for p in ("train.jsonl", "eval.jsonl"):
    rows = [json.loads(l) for l in open(p)]
    print(p, len(rows), Counter((r["lang"], r["type"], r["label"]) for r in rows))'
```

---

### Fase 2: Treino Multi-Eixo e Exportação com Paridade (`trainer/`)

**Objetivo:** Treinar os 3 classificadores em uma única execução de `trainer/train.py` e exportar o bundle de 5 arquivos validando paridade numérica em todos os eixos.

- [x] **Classificadores lexicais (`lang` e `type`) em `trainer/train.py`:**
  - Treinar `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)` + `LogisticRegression` para `lang`.
  - Treinar `FeatureUnion` de `word` (1–2) + `char_wb` (3–5) TF-IDF + `LogisticRegression` (multiclasse) para `type`.
  - Imprimir accuracy, macro-F1 e matriz de confusão no `eval.jsonl` — com atenção especial à fronteira `doc` vs. `legal` (onde termos como *matrícula* e *contrato social* aparecem nos dois tipos).
  - Salvar os artefatos de treino para exportação em JSON compacto (`vocab`, `idf`, `coef`, `intercept`, `classes`, `analyzer`, `ngram_range`, `lowercase`, `sublinear_tf`).
- [x] **Classificador `vague` multilíngue:**
  - Migrar backbone padrão de `BAAI/bge-small-en-v1.5` para `intfloat/multilingual-e5-small`.
  - Plugar `--prefix` ponta a ponta (`"query: "` automático para modelos `e5`, `""` caso contrário): aplicar em `train.py` (treino + eval), gravar em `train_metrics.json` → `head.json` e aplicar antes de `setfit_model.predict_proba()` dentro de `verify_parity()` em `trainer/export.py`.
  - Rodar sweep de threshold global **e por `type`** (`code`, `doc`, `legal`) + tabela por fatia `(lang, type)` no `eval.jsonl`, gravando `thresholds_by_type` (além do `threshold` padrão) em `head.json`.
- [x] **Paridade completa em `trainer/export.py`:**
  - Manter paridade FP32 `< 1e-3` e INT8 `< 2e-2` com `0` flips de decisão para `vague`.
  - Adicionar verificação de paridade para `lang_head.json` e `type_head.json`: inferência em NumPy puro deve bater com `scikit-learn` em `< 1e-6` de diferença máxima de probabilidade e `0` divergências de classe em todo o `eval.jsonl`.
  - Gravar métricas de todos os 3 eixos em `export_metrics.json` para alimentar o `model_card.json`.

**Verificação:**

```bash
.venv-train/bin/python trainer/train.py --train train.jsonl --eval eval.jsonl --out-dir trainer/.build
.venv-train/bin/python trainer/export.py --model-dir trainer/.build/setfit-model --eval-path eval.jsonl --out-dir ~/.local/share/clearance/model
ls -lh ~/.local/share/clearance/model/
```

Confirmar os 5 arquivos no diretório de destino, paridade aprovada nos 3 eixos e relatório por fatia impresso.

---

### Fase 3: Motor de Inferência Multi-Eixo no Daemon (`daemon/server.py` e `scripts/retrain.sh`)

**Objetivo:** Fazer o daemon interpretar `lang`, `type` e `vague` em uma única requisição Unix-socket, aplicando o threshold correspondente ao tipo detectado.

- [x] Implementar `TfidfLinearHead` em `daemon/server.py` usando apenas `re`, `math`, `json` e `numpy` (~35–45 linhas: tokenização `word`/`char_wb`, contagem TF com `sublinear_tf`, multiplicação por `idf`, normalização L2, `np.dot` + sigmoid/softmax).
- [x] Carregar `lang_head.json` e `type_head.json` no `ClearanceModel.__init__` junto com o bundle ONNX (mantendo fallback opcional caso um bundle antigo de 3 arquivos seja carregado).
- [x] Atualizar `ClearanceModel.predict(text)` para executar os 3 estágios e selecionar `active_threshold = self.thresholds_by_type.get(pred_type, self.threshold)`:
  ```json
  {
    "prob": 0.8742,
    "trigger": true,
    "threshold": 0.70,
    "lang": "por",
    "lang_prob": 0.9961,
    "type": "legal",
    "type_prob": 0.9184,
    "latency_ms": 21.4
  }
  ```
- [x] Atualizar `scripts/retrain.sh`:
  - Validar e promover os 5 artefatos no swap atômico.
  - Subir o prazo de prontidão do socket pós-restart de `5s` para `10s` (o vocabulário XLM-R do `multilingual-e5-small` torna o cold load do ONNX um pouco mais lento).
  - Expandir o smoke test para validar 4 prompts representativos (`eng/code`, `por/code`, `por/doc`, `por/legal`), checando `lang`, `type` e `trigger`.

**Verificação:**

```bash
bash scripts/retrain.sh
```

Confirmar `clearance.service` ativo, smoke test dos 4 quadrantes passando e `latency_ms` dentro do orçamento (< 50 ms em CPU).

---

### Fase 4: Hook Consciente de Idioma e Tipo (`hook/clearance_hook.py`)

**Objetivo:** Fazer o hook agir de acordo com o que o daemon entendeu — ajustando o Stage 1 para não bloquear documentos e injetando entrevistas `/grill-me` adequadas ao domínio e ao idioma.

- [x] **Ajustar Stage 1 para múltiplos domínios e PT-BR:**
  - Restringir o bypass de caminhos/nomes de arquivo a extensões de código e configuração (`.py`, `.ts`, `.rs`, `.c`, `.go`, `.json`, `.yaml`, `.toml`, `.sql`, `.sh`, `.md`), **excluindo** extensões documentais (`.pdf`, `.doc`, `.docx`, `.xls`, `.xlsx`, `.csv`) para que pedidos como `"analisa matricula_45123.pdf"` cheguem ao classificador.
  - Adicionar opt-outs em PT-BR no `STAGE1_OPT_OUT_RE` (`só faz`, `sem perguntas`, `vai direto`, `pula o grill`, `pode fazer direto`, `não pergunta`).
- [x] **Roteamento de templates `/grill-me` por `(type, lang)`:**
  - Substituir o `GRILL_SYSTEM_MESSAGE` único (focado em código em inglês) por um mapa indexado por `type` (`code`, `doc`, `legal`) + instrução explícita de conduzir a entrevista no idioma `lang` (`pt-BR` ou inglês):
    - **`code`:** escopo, arquitetura/stack, restrições técnicas, casos de borda e critérios de aceite.
    - **`doc`:** objetivo da análise/extração, campos ou divergências-alvo, formato de saída (JSON, CSV, tabela Markdown) e regra para campos ausentes ou falha de OCR.
    - **`legal`:** parte representada / polo processual, tese ou risco prioritário, formato da entrega (peça, parecer, matriz comparativa) e prazos/jurisdição.
- [x] **Telemetria multi-eixo em `decisions.jsonl`:**
  - Gravar `lang`, `lang_prob`, `type`, `type_prob` e `threshold` em cada linha do log para permitir active learning separado por idioma e tipo.
- [x] **Testes e documentação:**
  - Cobrir em `tests/` o roteamento dos 3 templates por `(type, lang)`, a exclusão de `.pdf`/`.docx` no Stage 1, opt-outs em PT-BR e a inferência `TfidfLinearHead`.
  - Atualizar `README.md` com o novo contrato do daemon, os 5 artefatos e o fluxo de retreino com `train.jsonl`/`eval.jsonl`.

**Verificação:**

```bash
python3 -m unittest discover -s tests -v
echo '{"invocationNum":0,"conversationId":"v2-legal","lastUserInput":"analisa essa matrícula anexa e vê se tem algum problema"}' | /usr/bin/python3 hook/clearance_hook.py
echo '{"invocationNum":0,"conversationId":"v2-code","lastUserInput":"build an admin panel for ops"}' | /usr/bin/python3 hook/clearance_hook.py
```

Confirmar injeção do template `doc`/`legal` em português no primeiro teste, template `code` em inglês no segundo, e campos `lang`/`type` gravados em `~/.local/state/clearance/decisions.jsonl`.
