# Reproducing SCALE experiments

Run commands from the repository root. The paper serving preset is **S8/M64 with dense-final enabled**. Always record dense-final explicitly for both SCALE and HISA. The general-purpose runner also supports the off-policy ablations.

## Environment

Use Linux and a compatible NVIDIA/CUDA setup for inference. The recorded DeepSeek-V3.2 runs use TP=8. Model weights are not included. The model revision is `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6` of `deepseek-ai/DeepSeek-V3.2`.

The [Dockerfile](../scripts/env/Dockerfile) reconstructs the recorded H20 quality-evaluation environment, including Torch 2.11.0+cu130, CUDA toolkit 13.0.2, FlashInfer 0.6.13, and TileLang / TVM FFI 0.1.11. The complete container rebuild is not yet validated. It records an environment, not a guarantee of paper latency on other GPU hardware. Use the [root quick start](../README.md#quick-start) to build/run it, then perform a small evaluation before a full queue.

Keep CPU data preparation in its own environment:

```bash
python3 -m venv .venv-data
source .venv-data/bin/activate
python -m pip install -r scripts/data/requirements.txt
```

## Datasets

### LongBench-v2

```bash
# Full official 503-question release
python scripts/data/download_longbench_v2.py \
  --subset full --output data/longbench_v2_full.json

# Frozen 401-question paper subset, with record-hash verification
python scripts/data/download_longbench_v2.py \
  --subset paper401 --output data/longbench_v2_paper401.json
```

The paper subset excludes the original project's 96 development and 6 validation IDs from 503 official records. It uses deterministic difficulty × length stratification and domain round-robin ordering; it does not select by model predictions or correctness. The project's split names differ from the official Hugging Face `train` split, which contains all 503 records. The complete IDs, per-record hashes, and ordering are frozen in [the manifest](../experiments/20261107/longbench_heldout_manifest.json).

The old collector's six `calibration` and six `test` records remain in the historical 401-example evaluation subset. The evaluation applies a separate head/tail input cap of 131,072 tokens; subset selection itself is not a token-length filter. The [Chinese guide](../scripts/README.md) gives the full selection table.

### RULER

The generator pins NVIDIA/RULER to `c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a` and uses seed `20260823`. Supply the DeepSeek-V3.2 tokenizer directory.

```bash
# Check the data environment first
python scripts/data/generate_ruler.py \
  --tokenizer /models/DeepSeek-V3.2 --output data/ruler_smoke \
  --tasks niah_single_1 --lengths 2048 --samples 2

# Frozen paper subset: 13 tasks × 2 lengths × 14 examples = 364
python scripts/data/generate_ruler.py \
  --tokenizer /models/DeepSeek-V3.2 --output data/ruler_paper364 \
  --lengths 32768 131072 --samples 20 --paper-subset --verify-paper
```

For every task/length, the original generation has 20 rows; the paper retains zero-based rows `[6:20]`. `--verify-paper` checks the frozen file hashes in [ruler_manifest.json](../experiments/20261107/ruler_manifest.json). Matching a random seed alone does not guarantee identical inputs across dependency/corpus versions. Keep a hash mismatch separate from the paper subset.

## Prepare HISA and DSA

SCALE uses `SCALE_relaxed/`. The HISA and flat DSA options use a separate baseline checkout:

```bash
cp -a sglang HISA_current
git -C HISA_current init -q
git -C HISA_current apply --check ../experiments/20261107/hisa_current.patch
git -C HISA_current apply ../experiments/20261107/hisa_current.patch

# Required only for 4-token HISA blocks
git -C HISA_current apply --check ../experiments/20261107/hisa_block4.patch
git -C HISA_current apply ../experiments/20261107/hisa_block4.patch
python scripts/experiments/validate_hisa_fine_blocks.py --hisa-source HISA_current
```

Run the copy step once into a new directory. `git init` makes patch paths relative to the nested baseline rather than the outer repository. The base reconstruction's 2,635 Python file hashes are recorded in [provenance.json](../experiments/20261107/provenance.json). The K=4 extension has a separate [GPU validation record](../experiments/20261107/hisa_block4_validation.json).

## Run a configuration

Use the serving environment for these commands. Start with `--max-records 2` and a smoke output directory; use a new directory and omit that option for the full run.

```bash
# SCALE-64, paper dense-final policy, RULER
python scripts/experiments/run_experiment.py \
  --method scale --scale-average 64 --scale-split 8 --dense-final 1 \
  --dataset ruler --data data/ruler_paper364 --model /models/DeepSeek-V3.2 \
  --output results/scale64_dense_ruler --resume

# Matched-policy HISA-64
python scripts/experiments/run_experiment.py \
  --method hisa --hisa-block 64 --dense-final 1 \
  --dataset ruler --data data/ruler_paper364 --model /models/DeepSeek-V3.2 \
  --output results/hisa64_dense_ruler --resume

# Flat DSA: dense-final is not a separate switch for this method
python scripts/experiments/run_experiment.py \
  --method dsa --dense-final 0 \
  --dataset ruler --data data/ruler_paper364 --model /models/DeepSeek-V3.2 \
  --output results/dsa_ruler --resume

# SCALE-64, LongBench-v2
python scripts/experiments/run_experiment.py \
  --method scale --scale-average 64 --dense-final 1 \
  --dataset longbench-v2 --data data/longbench_v2_paper401.json \
  --model /models/DeepSeek-V3.2 --output results/scale64_dense_longbench401 --resume
```

`--dry-run` prints commands without launching a model. `--server http://127.0.0.1:31946` evaluates an existing server without changing its configuration or stopping it; verify that server's model and algorithm before using the results. Allocate idle GPUs yourself, for example through `CUDA_VISIBLE_DEVICES`.

Fine-grained comparisons use `--hisa-block 4/8/16` or `--scale-average 4/8/16`. For the manuscript's expanded SCALE sweep, pass **both** divisors explicitly:

| Configuration | Runner arguments |
| --- | --- |
| SCALE-128 (S32/M128) | `--scale-average 128 --scale-split 32` |
| SCALE-64 (S8/M64) | `--scale-average 64 --scale-split 8` |
| SCALE-16 (S2/M16) | `--scale-average 16 --scale-split 2` |
| SCALE-8 (S4/M8) | `--scale-average 8 --scale-split 4` |
| SCALE-4 (S2/M4) | `--scale-average 4 --scale-split 2` |

These are the configurations listed in manuscript Appendix J.1. The general-purpose runner's automatic split divisor differs for averages 128, 8, and 4. The target average is not a fixed chunk length. Keep the data, candidate budget, and dense-final policy explicit when making controlled comparisons.

## Output and measurement scope

Each run writes:

| File | Contents |
| --- | --- |
| `predictions.jsonl` | Per-example generation and scoring records |
| `summary.json` | Aggregate evaluation statistics |
| `run_config.json` | Data hash, model path, environment, and evaluation settings |
| `server_info.json` | Server-reported configuration, when available |
| `server.log` | Logs from a server started by the runner |

`--resume` skips successfully completed examples and rejects changed input data or settings in the same output directory. Incomplete runs are reported as failures, not silently treated as complete results.

The [historical attribution suite](../SCALE_relaxed/runner/run_attribution_suite.py) includes the latency sweep; its nearby measured-point selection is not a complete matched-quality frontier. The fine-block queue ran on a shared quality-evaluation host, so its elapsed request times must not be used as publication latency. Read the manuscript's serving configuration and measurement protocol when reproducing TTFT/TPOT.

## Local validation

In the data environment:

```bash
python -m unittest discover -s scripts/experiments -p 'test_*.py'
```

The existing tests use a fake HTTP generation server to check scoring, resume, and configuration/data isolation. They do not validate CUDA kernels or model accuracy. GPU checks and full-model evaluation require the serving environment.
