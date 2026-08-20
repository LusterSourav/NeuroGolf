# The 2026 NeuroGolf Championship

Smallest-neural-network solver for Kaggle's [NeuroGolf 2026](https://www.kaggle.com/competitions/neurogolf-2026) (IJCAI-ECAI 2026): 400 ARC-AGI tasks, each solved by a hand-crafted ONNX model.

## Pipeline

1. `solve.py` / `solve_efficient.py` / `batch_solvers.py` — per-task solver builders (ONNX, opset 10, `[1,10,30,30]` one-hot IO)
2. `label_grid_builder.py` — ArgMax → ops on label grid → OneHot trick for cheaper models
3. `optimize_model.py` — safe graph optimizations (node fusion, dead-branch removal)
4. `build_optimal*.py` / `blend.py` — pick the cheapest verified-correct model per task across all sources
5. `verify_real.py` — functional check against real task data
6. `build_submission_from_local.py` — assemble `submission.zip` (task001.onnx … task400.onnx)

## Scoring

`max(1, 25 - ln(cost))` per task, `cost = params + memory bytes`. See `docs/plan-400.md` for the task breakdown.
