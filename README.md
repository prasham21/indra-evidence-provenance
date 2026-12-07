# INDRA Evidence Provenance

This workflow classifies what an evidence record reports: primary data, a
citation, background, or other. For primary data it also records study type
and, where applicable, the perturbation and measurement. The model receives the
INDRA statement, the evidence text, and available publication context. Each
output includes a short explanation.

```text
INDRA evidence + paper context → dataset.sqlite → LLM classification
                              → results.sqlite → serving.sqlite → INDRA DB API
```

The default is one evidence occurrence per request. The
[v7 prompt](src/indra_evidence_provenance/resources/provenance_v7.txt),
[model profiles](configs/classification), and [label rules](src/indra_evidence_provenance/policy.py)
are versioned here. The workflow can run against an OpenAI-compatible server that
supports strict JSON-schema chat completions. The GPT-OSS-120B profile pins the
model revision used by the supplied vLLM launcher.

## Quick start

Use Python 3.10+ on Linux or macOS. Classification and SQLite export use the
Python standard library. Install the optional corpus dependencies for INDRA TSV,
pickle, or streaming JSON input and PubMed retrieval.

```bash
python -m pip install '.[corpus]'

indra-provenance prepare --input evidence.jsonl --storage sqlite --data data/demo
indra-provenance run --config configs/classification/gpt_oss_120b.json \
  --data data/demo --output outputs/demo --workers 4
indra-provenance status --output outputs/demo
indra-provenance export --data data/demo --output outputs/demo
```

JSONL input has one object per statement. For example, this is a synthetic
record illustrating the fields. Use hashes from the original INDRA export for
records intended for the API.

```json
{"statement_hash":"42","statement_english":"A activates B.","evidences":[{"source_hash":"314","pmid":"123","evidence_text":"We found that A activates B.","paper_title":"An example study","abstract":"We measured B activity after adding A."}]}
```

The default API URL is `http://127.0.0.1:18000/v1`. Use `--base-url` and
`--model` to select your endpoint and model. Use `--api-key-env MY_LLM_KEY`
to read credentials from the environment, and `--no-context-preflight` for
servers without vLLM's tokenizer endpoint. A profile can be overridden with
`--prompt-file configs/classification/provenance_v7_clinical.txt` when that
prompt is appropriate. Complete paper preparation before starting inference
if the dataset reports pending PubMed records.

## Build the SQLite file for INDRA DB

```bash
indra-provenance-build --source data/demo outputs/demo \
  --run-id demo-v7 --output outputs/serving.sqlite
```

This reads a prepared dataset and its saved SQLite checkpoint. Repeat
`--source DATASET_DIR RUN_DIR` to combine checkpoints or runs, with the
preferred source first. Only successful results are exported. Records are
keyed by statement hash, evidence source hash and publication identifier.
The first annotation for a key is served and distinct alternatives are kept
in the `conflicts` table.

Set `INDRA_DB_API_PROVENANCE_DB` in the INDRA DB service to the resulting file.
The service matches annotations to current evidence at request time and
exposes them in statement responses and `GET /provenance/classifications`.
Building this file does not query the live database. See
[INDRA DB PR #267](https://github.com/gyorilab/indra_db/pull/267).

## Larger runs

See [large-corpus preparation and Slurm jobs](docs/large-runs.md) for gzipped
TSV input, paper context, sharding, checkpoint recovery and model serving.

```bash
python -m unittest discover -s tests/classification
```
