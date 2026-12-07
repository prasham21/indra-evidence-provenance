# Large corpora

## Prepare inputs

```bash
python -m pip install '.[corpus]'
indra-provenance prepare --input processed_statements.tsv.gz --storage sqlite \
  --data data/corpus --workers 4 --batch-rows 5000 --shard-size 50000
indra-provenance papers --data data/corpus --fetch
```

The TSV has two columns, statement hash and CSV-quoted INDRA statement JSON,
with no header. The importer preserves original hashes and metadata and
prepares statement English with INDRA. It assigns a classification ordinal to
each occurrence with usable text. Repeated sentences can belong to different
evidence records.

The importer records progress after each committed batch. Resume an interrupted
import with the same flags and `--resume`. `--limit-rows` is available for pilots.
The importer stops before free disk space falls below 50 GiB. For a trusted
INDRA list pickle use the same prepare command with the pickle as input.

The paper cache stores title and abstract once per PMID. Use `papers --seed`
with a previous `dataset.sqlite` or prepared JSON corpus to reuse paper context.
Replace any failed lookups by rerunning `papers --fetch`. The prompt uses at
most 1,500 characters of the abstract. Copy `dataset.sqlite` and `dataset.json`
together to the compute filesystem after paper preparation.

## Run against an existing endpoint

Use `indra-provenance run` as in the README. SQLite input supports
`--shard-index` and one evidence per request. Give each shard its own output
directory. Repeat the same command to resume an interrupted shard from its
successful results and saved retry state. Use the original code, model
settings, and input when resuming a checkpoint. Older runs created with
another checkout can be read by the serving builder when the saved schemas
match.

## Run on Slurm with Apptainer

Use a compatible vLLM Apptainer image and a filesystem with space for model
weights and runtime caches. Configure the paths for your cluster:

```bash
export LLM_IMAGE=/path/to/vllm.sif
export HF_HOME=/path/to/huggingface
export VLLM_CACHE_ROOT=/path/to/vllm-cache
export LLM_SCRATCH=/path/to/scratch

indra-provenance-serve cache \
  --config configs/classification/gpt_oss_120b.json \
  --revision-file models/gpt_oss_120b.revision
```

The launcher serves cached model weights on the allocated node. Set
`LLM_BIND_PATHS` to override the Apptainer mounts if your site requires it.
Set the partition and GPU resources according to your Slurm configuration.

```bash
sbatch scripts/run_evidence.sbatch \
  --config configs/classification/gpt_oss_120b.json \
  --revision-file models/gpt_oss_120b.revision \
  --data data/corpus --output outputs/pilot --workers 32 --limit 1000
```

Submit from the repository root. For a full run, omit `--limit` and set
`sbatch --array` from `dataset.json`. Set a concurrency cap appropriate to
the available GPUs. Use the model profile's GPU count, which is one for the
GPT-OSS-120B profile and two on one node for the DeepSeek profile.

Each array task gets a separate port and output directory. SQLite checkpoints
are written locally and periodically backed up to the output directory. A node
loss can repeat work after the last saved checkpoint. Build a serving file
from completed shards or consistent checkpoint snapshots.

```bash
indra-provenance status --output outputs/full/shard-00000
indra-provenance merge --data data/corpus --shards outputs/full/shard-* \
  --output outputs/merged
indra-provenance-build --source data/corpus outputs/merged \
  --run-id corpus-v7 --output outputs/serving.sqlite
```

`merge` requires complete, disjoint shards from the same configuration.
To publish successful results from a partial run, pass each available snapshot
directory to the serving builder with a separate `--source`.
