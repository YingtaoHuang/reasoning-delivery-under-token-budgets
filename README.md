# Learning to Stop: Reasoning Delivery Under Hard Token Budgets

This repository accompanies the IERG5050 technical report **Learning to Stop: Delivering Answers from Reasoning Models Under Hard Token Budgets**.

Small reasoning models can derive a useful conclusion and still fail because they exhaust the token budget before closing the thinking channel and returning a parseable answer. The project separates this delivery failure from mathematical failure, diagnoses why naive closing-suffix training collapses reasoning, and evaluates two student-rollout methods:

- **Prefix-Anchored Delivery Tuning (PADT):** closing-suffix cross-entropy plus forward KL along the original student reasoning prefix.
- **Same-Prefix Counterfactual DPO (CF-DPO):** preference pairs that contrast correct stopping with premature stopping and unnecessary continuation from the same prefix.

The main held-out MATH-500 result raises autonomous strict accuracy from 23% for base thinking to 57.3% with PADT and 55.3% with CF-DPO (three training seeds). On Hard-100 at 4K tokens, CF-DPO reaches 28% strict accuracy.

## Repository map

```text
report/              Paper source, figures, and compiled PDF
experiments/a30/     Data construction, PADT/CF-DPO training, evaluation, and grading code
cloud/               Shared model, I/O, configuration, and inference helpers
scripts/             Hard-100 builder and final plotting script
slurm/               Example single-A100 launch scripts
results/summary/     Aggregated audits and statistics used by the paper
```

## Start here

- Read [`report/main.pdf`](report/main.pdf) for the full argument and results.
- See [`experiments/a30/train_padt.py`](experiments/a30/train_padt.py) for the forward-KL PADT loss.
- See [`experiments/a30/train_cfdpo.py`](experiments/a30/train_cfdpo.py) for length-normalized same-prefix CF-DPO.
- See the corresponding `build_*_data.py` files for checkpoint selection and counterfactual pair construction.

## Environment and data notes

The original runs used Qwen3-1.7B with PyTorch, Transformers, PEFT, TRL, Datasets, and Math-Verify on a single NVIDIA GPU. Version constraints are recorded under `cloud/`.

The repository intentionally does not redistribute model weights, licensed benchmark files, raw chain-of-thought generations, private cluster paths, caches, or adapters. The data builders expect the same frozen rollout layout used in the project and are included to make the method precise; `results/summary/` contains the compact, non-sensitive aggregates behind the paper.

To compile the report:

```bash
cd report
tectonic --keep-logs main.tex
```

## Scope

This is a course research artifact, not a packaged training library. The central contribution is the controlled delivery diagnosis and the two anchored objectives. Public math benchmarks may overlap model pretraining, so “held-out” means not used for project training or selection, not guaranteed contamination-free.
