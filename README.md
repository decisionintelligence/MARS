# MARS: A Memory-Augmented Reflective Agentic Framework for Time Series Anomaly Detection Model Selection

Official implementation for the **AAAI 2027** paper:
> **MARS: A Memory-Augmented Reflective Agentic Framework for Time Series Anomaly Detection Model Selection**
> Siyu Yan, Jintao Yang, Xingjian Wu, Xiangfei Qiu, Jilin Hu, Yang Shu, Chenjuan Guo*
> East China Normal University

---

## Overview

**MARS** (**M**emory-**A**ugmented **R**eflective **S**election) selects time series anomaly detection (TSAD) model–hyperparameter configurations **without executing candidate detectors on the target series**. It operates in two stages:

1. **Stage 1 — Selection Memory Retrieval (`src/selection_embed/`, `src/mars_multivariate/encoder/`)**:
   A trainable dual-gate encoder fuses a TimesNet-inspired temporal branch and a LoRA-adapted text encoder (`Qwen3.5-0.8B-Base`) modulated by 18 instance-level statistical features, trained with a configuration-preference InfoNCE objective so retrieval aligns with detector preference rather than raw data similarity.
2. **Stage 2 — Reflective Refinement Loop (`src/agentic_model_selection/`, `src/mars_multivariate/runtime/`)**:
   A statistical curator reorders retrieved historical evaluations, and an iterative loop alternates between a frozen text-based selection reasoner (`Qwen3.5-9B`) and a frozen time-series selection reviewer (`ChatTS-8B`) that inspects the raw target series to accept or revise rankings.

This repository supports both univariate and multivariate TSAD benchmarks. Pretrained model weights, benchmark JSONL files, and the external ChatTS repository are not bundled.

---

## Repository Structure

```text
.
├── src/
│   ├── agentic_ts_model_selection/   # Unified CLI (mars-ts) for demo, univariate, and multivariate evaluation
│   ├── agentic_model_selection/      # Univariate Stage 2: memory retrieval, curator, reflective refinement loop
│   ├── selection_embed/              # Univariate Stage 1: dual-gate encoder, temporal backbones, trainer
│   └── mars_multivariate/            # Multivariate dual-gate encoder, training, curator, runtime, and LLM baselines
├── scripts/
│   ├── build_triplets.py             # Triplet and listwise dataset builder (with hard-negative mining)
│   ├── build_curator_rules.py        # Statistical curator rule builder (univariate & multivariate)
│   ├── build_offline_skillhub.py     # Alternative SkillHub builder (univariate)
│   ├── train.py                      # Stage 1 univariate dual-gate encoder training entry point
│   ├── eval.py                       # Stage 1 retrieval evaluation entry point
│   ├── bootstrap.sh                  # Environment setup helper
│   ├── run_demo.sh                   # Synthetic CPU demo script
│   └── package_source.py             # Source release packager
├── configs/
│   ├── demo.json                     # Synthetic CPU demo configuration
│   ├── dual_encoder.json             # Univariate evaluation configuration
│   └── multivariate.json             # Multivariate evaluation configuration
├── examples/                         # Synthetic query/memory JSONL samples for quick verification
├── reviewer_experiments/             # Diagnostic, ablation, and sensitivity scripts
├── rerun/                            # Trace scoring and round analysis utilities
├── tests/                            # Unit and integration tests
├── LICENSE                           # MIT License
└── pyproject.toml                    # Package metadata and optional dependency groups
```

---

## Quickstart

Requires Python >= 3.10. To verify the installation end-to-end on synthetic data with deterministic mock agents (no GPU or external weights required):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/mars-ts demo --output outputs/demo
```

Or run directly in an existing NumPy environment:

```bash
bash scripts/run_demo.sh --output outputs/demo
```

Outputs are written to `outputs/demo/evaluation/`:
- `records.jsonl`: Per-query top-5 rankings, verification trace, and reflective loop decisions.
- `summary.json`: Aggregated evaluation statistics.
- `portable_run_manifest.json`: Recorded configuration, preflight checks, and execution status.

---

## CLI Usage

Once installed, `mars-ts` can be invoked from any directory:

```bash
mars-ts --help
mars-ts init --directory /path/to/workspace
mars-ts doctor --config /path/to/workspace/configs/demo.json
mars-ts evaluate --config /path/to/workspace/configs/demo.json
```

- `doctor`: Read-only preflight check (exit code `0` if ready, `2` if missing assets or dependencies).
- `evaluate --dry-run`: Prints the resolved command and preflight checks without loading models or writing outputs.
- `evaluate`: Runs the evaluation pipeline after preflight checks pass.

---

## Training & Evaluation

### 1. Install Dependencies

```bash
# Stage 1 encoder inference
.venv/bin/python -m pip install '.[encoder]'

# Stage 1 encoder training
.venv/bin/python -m pip install '.[train]'

# Stage 2 vLLM serving
.venv/bin/python -m pip install '.[encoder,vllm]'
```

### 2. Prepare Data & Models

Place model weights, trained encoder checkpoints, benchmark JSONL files, and the ChatTS repository under `assets/` (or point the config files to custom paths):

```text
assets/
├── data/
│   ├── lm_training_data.jsonl            # Univariate training memory
│   ├── lm_evaluation_data.jsonl          # Univariate test queries
│   ├── lm_training_data_M.jsonl          # Multivariate training memory
│   └── lm_evaluation_data_M.jsonl        # Multivariate test queries
├── models/
│   ├── Qwen3.5-0.8B-Base/                # Stage 1 text encoder backbone
│   ├── Qwen3.5-9B/                       # Stage 2 selection reasoner
│   └── ChatTS-8B/                        # Stage 2 time-series reviewer
├── encoders/selection_embedding_ckpt/dual_gate_loss_lambda_0/
│   ├── checkpoint_best.pt
│   └── config.json
├── encoders/multivariate_dualgate/
│   ├── checkpoint_best_M_dualgate_lambda0_v1.pt
│   └── config.json
├── curator/
│   ├── curator_rules_univariate.json
│   └── curator_rules_multivariate.json
└── ChatTS/
    └── chatts/vllm/chatts_vllm.py
```

See `examples/demo_queries.jsonl` and `configs/*.json` for the expected JSONL fields and asset paths.

### 3. Train Stage 1 Dual-Gate Encoder

```bash
python scripts/train.py \
  --model_type dual \
  --data_dir assets/encoders/selection_embedding_ckpt/data \
  --text_model assets/models/Qwen3.5-0.8B-Base \
  --output_dir outputs/dual_gate_encoder
```

For multivariate Stage 1 training, see `mars-multivariate-train --help`.

### 4. Build Triplets & Curator Rules

```bash
python scripts/build_triplets.py \
  --benchmark assets/data/lm_training_data.jsonl \
  --output_dir assets/selection_embedding_data

python scripts/build_curator_rules.py \
  --modality univariate \
  --benchmark assets/data/lm_training_data.jsonl \
  --output assets/curator/curator_rules_univariate.json

python scripts/build_curator_rules.py \
  --modality multivariate \
  --benchmark assets/data/lm_training_data_M.jsonl \
  --output assets/curator/curator_rules_multivariate.json
```

### 5. Evaluation

```bash
# Univariate
mars-ts doctor --config configs/dual_encoder.json --check-gpu
mars-ts evaluate --config configs/dual_encoder.json

# Multivariate
mars-ts doctor --config configs/multivariate.json --check-gpu
mars-ts evaluate --config configs/multivariate.json
```

---

## Testing

```bash
python -m pip install '.[dev]'
python -m pytest
python -m unittest discover -s reviewer_experiments/reference_scale -p 'test_*.py'
python -m unittest discover -s reviewer_experiments/paired_supervision -p 'test_prepare_data.py'
```

---

## License

This project is released under the [MIT License](LICENSE). External models (`Qwen3.5`, `ChatTS`) and public TSAD benchmark datasets remain subject to their respective original licenses.

## Citation

If you find this repository helpful, please cite our paper:

```bibtex
@inproceedings{yan2027mars,
  title     = {{MARS}: A Memory-Augmented Reflective Agentic Framework for Time Series Anomaly Detection Model Selection},
  author    = {Yan, Siyu and Yang, Jintao and Wu, Xingjian and Qiu, Xiangfei and Hu, Jilin and Shu, Yang and Guo, Chenjuan},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```
