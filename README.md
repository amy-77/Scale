# SCALE

**Not All Tokens Deserve Equal Resolution: Score-Adaptive Indexing for Sparse Attention in Long-Context LLMs**

Yanlin Qi · Jingze Shi · Sijie Dong · Baotong Lu · Guang Liu · Botao Peng · Themis Palpanas

[Key idea](#key-idea) · [Serving path](#serving-path) · [Results](#results) · [Quick start](#quick-start) · [Reproduction](docs/reproduce.md) · [Code guide](docs/architecture.md)

SCALE (**Score-Adaptive Indexing for Long-Context LLMs**) is a training-free hierarchical index for sparse attention. It gives more indexing resolution to regions whose keys are hard to summarize, while retaining mean summaries, a fixed token refinement budget, and the model's original token-level indexer.

The current serving implementation is **[`SCALE_relaxed/`](SCALE_relaxed/)**, integrated with SGLang and evaluated with DeepSeek-V3.2. Start there when running experiments. The repository also preserves earlier implementations for provenance; the [code guide](docs/architecture.md) explains their roles.

## Key idea

One mean key can represent a homogeneous span well, but can hide important variation in a heterogeneous span. Fixed-size blocks spend the same number of summaries on both.

<p align="center"><a href="assets/adaptive_method_diagram.pdf"><img src="assets/overview.png" width="880" alt="Fixed and adaptive chunk boundaries at the same three-summary budget"></a></p>

**Figure 1 from the paper.** Adaptive boundaries improve mean-summary fidelity at the same three-summary budget. Labels [a, b] are inclusive token ranges sharing one mean summary. For these toy keys, cuts after tokens 6 and 12 reduce total Key-SSE from 2.344 (fixed length-8 chunks) to 0.375. Click the figure for the original vector PDF.

SCALE changes **which tokens share a summary**:

1. **Measure:** compute key-space sum of squared errors (Key-SSE), a query-independent measure of within-chunk dispersion.
2. **Split and merge:** split high-dispersion regions, then merge adjacent intervals using Ward cost to fit the summary budget.
3. **Retrieve and refine:** rank mean summaries, admit intervals up to a token budget, and rescore the selected raw keys with the original DSA indexer before selecting Top-2,048 tokens.

The exact-count reference and the relaxed serving path are distinct: the latter uses bounded GPU work and can realize fewer summaries than its capacity. No model weights are retrained.

## Serving path

During chunked prefill, SCALE uses summaries of earlier chunks to select historical candidates and scores the current causal chunk directly. Partition construction runs on a side stream and overlaps with attention and later layers. Decode reuses the final prompt partition, adds summaries for completed blocks of generated tokens, and keeps the open block exact.

<p align="center"><a href="assets/runtime_framework_diagram.pdf"><img src="assets/serving_path.png" width="880" alt="SCALE serving pipeline: chunked-prefill data view, overlapping main and partition-build streams, and decode with a fixed prompt partition"></a></p>

**Figure 4 from the paper.** (a.1) Prefill data view: rows are query chunks and columns are key chunks. (a.2) Prefill stream loop. (b) Decode with a fixed prompt partition. Click the figure for the original vector PDF.

The paper configuration uses flat DSA indexer scoring for the final prompt chunk. See the [code guide](docs/architecture.md) for the serving implementation and [reproduction guide](docs/reproduce.md) for the exact settings.

## Results

Selected results from the manuscript for DeepSeek-V3.2:

| Measure | Comparison | Result |
| --- | --- | --- |
| Candidate recall, matched summary budgets | Adaptive vs. fixed partitions | +0.32–2.37 percentage points |
| Pooled RULER accuracy | HISA-64 → SCALE-64 | 65.6% → **83.5%** |
| LongBench-v2 accuracy | HISA-64 → SCALE-64 | 46.4% → **50.4%** |
| TTFT, 128K input / 128 output tokens | Flat DSA → SCALE-64 | 20.963 s → **13.120 s** (37.4% reduction) |

SCALE-64 matches flat DSA's 50.4% LongBench-v2 accuracy in this evaluation. The headline serving configuration is S8/M64 with dense-final enabled, candidate budget 8,192, and final Top-K 2,048. RULER uses the frozen 364-example subset; LongBench-v2 uses the frozen 401-example subset. These are the paper's measurement protocols, not full-dataset leaderboard scores. See [reproduction details](docs/reproduce.md) for data selection and comparison controls.

<p align="center"><a href="assets/quality_latency_pareto.pdf"><img src="assets/quality_latency.png" width="720" alt="RULER and LongBench-v2 accuracy versus time to first token for DSA, HISA-64, and SCALE-64"></a></p>

**Quality–latency results from the paper.** RULER and LongBench-v2 accuracy versus TTFT at 128K. Click the figure for the original vector PDF. All figures above use the original Overleaf artwork, with PNG previews rendered directly from the PDFs.

## Quick start

### 1. Get the code

```bash
git clone https://github.com/amy-77/Scale.git
cd Scale
```

Inference requires Linux, NVIDIA GPUs, a compatible CUDA environment, and local DeepSeek-V3.2 model weights. The recorded experiments use tensor parallelism across eight GPUs. Dataset preparation can run separately on a CPU machine.

### 2. Prepare the data environment

```bash
python3 -m venv .venv-data
source .venv-data/bin/activate
python -m pip install -r scripts/data/requirements.txt

python scripts/data/download_longbench_v2.py \
  --subset paper401 --output data/longbench_v2_paper401.json
```

The downloader checks the pinned official dataset revision, sample IDs, ordering, and per-record hashes. [RULER generation and subset verification](docs/reproduce.md#datasets) use the model tokenizer but do not load model weights.

### 3. Prepare the serving environment

Use the [Docker recipe](scripts/env/Dockerfile), reconstructed from the recorded H20 quality-evaluation environment:

```bash
docker build --network host -f scripts/env/Dockerfile -t scale-experiments:20261107 .
docker run --rm -it --gpus all --network host --shm-size 64g \
  -v "$PWD:/workspace/Scale" -v /path/to/models:/models:ro \
  scale-experiments:20261107
```

The recipe has not been rebuilt end to end as part of this release. Recorded dependencies are in [provenance.json](experiments/20261107/provenance.json). Keep the data and serving environments separate: they use Transformers 4.x and 5.x, respectively. The runner selects this checkout through `PYTHONPATH`; do not replace it with a stock SGLang installation.

### 4. Run a smoke evaluation

Inside the serving environment, with your GPU allocation available:

```bash
python scripts/experiments/run_experiment.py \
  --method scale --scale-average 64 --dense-final 1 \
  --dataset longbench-v2 --data data/longbench_v2_paper401.json \
  --model /models/DeepSeek-V3.2 \
  --output results/scale64_longbench_smoke --max-records 2 --resume
```

The runner starts the server, evaluates the specified data, records its configuration, and stops the server it started. Add `--dry-run` to inspect the commands without loading the model. For a full evaluation, omit `--max-records` and use a new output directory. Do not reuse a smoke-test directory for the full run.

## Configuration

| Option | Paper serving setting | Meaning |
| --- | --- | --- |
| `--scale-average` | `64` | Target average prompt chunk length; chunks have variable lengths |
| `--scale-split` | `8` | Intermediate split divisor (S8/M64) |
| `--candidate-tokens` | `8192` | Token-level refinement budget |
| `--dense-final` | `1` | Flat DSA indexer scoring on the last prefill chunk |
| `--tp` | `8` | Tensor parallel size |
| `--context-length` | `163840` | Server context capacity |
| `--max-input-tokens` | `131072` | LongBench input cap, using head/tail truncation |
| `--max-new-tokens` | `128` | LongBench generation cap |

Dense-final concerns the **indexer** for the final prompt chunk; it does not turn all attention dense. Pass it explicitly: the general-purpose runner defaults to `0` for ablation work. The historical `SCALE_relaxed/runner/deliverable_speed.env` is S32/M128, not the paper's default S8/M64 preset.

## Evaluation and reproducibility

- [English reproduction guide](docs/reproduce.md): datasets, SCALE/HISA/DSA runs, fine-grained configurations, and output files.
- [中文运行指南](scripts/README.md): detailed data preparation and environment notes.
- [Experiment provenance](experiments/20261107/README.md): original source snapshot, runner scope, and configuration records.
- [CPU checks](scripts/experiments/test_tools.py): evaluator scoring, resume behavior, and configuration/data isolation; these do not test GPU quality or latency.

Compare methods with the same data, candidate budget, dense-final policy, generation settings, and hardware. Run latency measurements on an idle, dedicated allocation; shared-host request times are diagnostic. Archived per-task results and later aggregate runs are identified separately in the manuscript.

## Repository contents

| Path | Purpose |
| --- | --- |
| [`SCALE_relaxed/`](SCALE_relaxed/) | Current SGLang integration, adaptive partitioning kernels, serving runtime, and evaluators |
| [`scripts/data/`](scripts/data/) | Dataset download, generation, and paper-subset checks |
| [`scripts/experiments/`](scripts/experiments/) | Configurable experiment entry point and validation tools |
| [`scripts/env/`](scripts/env/) | Recorded serving-environment recipe |
| [`experiments/20261107/`](experiments/20261107/) | Presets, manifests, baseline patches, and provenance |
| [`sglang/`](sglang/) | Base snapshot used to reconstruct the fixed-block HISA baseline |
| [`Root-local/`](Root-local/), [`sparse_adptive_sglang/`](sparse_adptive_sglang/) | Historical integration variants |
| Root-level `.py` / `.cu` files | Earlier operator snapshot; [original notes](docs/legacy_operators_zh.md) |

## Contact

Project and implementation questions: **Yanlin Qi**, [yanlinqi7@gmail.com](mailto:yanlinqi7@gmail.com).

## Acknowledgements

This implementation builds on SGLang, DeepSeek Sparse Attention, and the HISA baseline. Dataset preparation uses the official RULER and LongBench-v2 releases. Existing source notices and upstream attributions are retained in the code.
