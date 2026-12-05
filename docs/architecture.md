# Code guide

The paper's serving path lives in [`SCALE_relaxed/python/sglang/srt/layers/attention/nsa/adaptive_hisa/`](../SCALE_relaxed/python/sglang/srt/layers/attention/nsa/adaptive_hisa/). The internal `adaptive_hisa` name predates the paper name SCALE.

## Read the implementation

Paths in this table are relative to that directory.

| Stage | Files | Role |
| --- | --- | --- |
| Configuration | `config.py` | Environment-controlled budgets and execution settings |
| Partition construction | `pkey_fp8_builder.py`, `partition_gpu.py`, `partition_kernels.py` | Key statistics, lambda search, split decisions, and Ward merging |
| Reference algorithms | `partition_reference.py`, `prefill_partition.py` | CPU reference semantics and partition structures |
| Summary storage | `summary_kernels.py`, `summary_pool.py` | Mean summaries, FP8 conversion, and summary cache |
| Prefill | `prefill_runtime.py`, `prefill_select.py` | Chunked prefill scheduling and candidate selection |
| Decode | `decode_runtime.py`, `decode_select.py`, `decode_kernels.py` | Fixed-capacity candidate selection and paged-key access |
| Fine scoring | `segment_scorer.py` | Score selected raw-key intervals |
| Generated tokens | `incremental.py` | Seal completed decode blocks and update summaries |
| CUDA selection | `csrc/` | Radix/weighted selection kernels |

During prefill, SCALE builds partitions from index keys and overlaps eligible construction work with the main stream. It scores mean summaries for historical candidates and uses the original token-level indexer for refinement. At decode, it reuses the prompt partition and appends summaries for completed generated-token blocks. Logical intervals and physical KV pages are separate; partition updates do not move the raw KV entries.

## Reference versus serving path

The exact-count construction uses lambda-DP, count repair, and Ward merging. The S8/M64 serving preset uses two lambda rounds without exact repair, two soft merge rounds, and one target-count round with bounded fallback. It maintains coverage within a summary capacity and can return fewer summaries than that capacity. Do not equate the relaxed path with an exact fixed-count optimum.

The root-level operator files preserve an earlier exact-repair snapshot and are useful for reading individual operators. Their defaults and missing runtime glue make them unsuitable as a replacement for `SCALE_relaxed/` when reproducing serving measurements. The [historical notes](legacy_operators_zh.md) document that snapshot.

## Experiment entry points

- [`run_experiment.py`](../scripts/experiments/run_experiment.py) launches one explicit configuration and records resumable evaluation metadata.
- [`run_attribution_suite.py`](../SCALE_relaxed/runner/run_attribution_suite.py) contains the historical factorial/latency suite and shared environment presets.
- [`run_fine_blocks.py`](../SCALE_relaxed/runner/run_fine_blocks.py) is the historical HISA-16/HISA-8 quality queue.
- [`critical_token_recall.py`](../SCALE_relaxed/runner/critical_token_recall.py) analyzes offline replay inputs, which are separate from generation and are not bundled in the repository.
- [`evaluators/`](../SCALE_relaxed/runner/evaluators/) contains the RULER and LongBench-v2 generation/scoring paths.

Use [the reproduction guide](reproduce.md) for current command examples. The experiment directory is a dated provenance record, not a claim that every script represents the final manuscript's full result matrix.
