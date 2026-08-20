#!/usr/bin/env python3
"""Main solver: load tasks, detect, solve, validate, package."""

import json
import os
import sys
import zipfile
import math
import tempfile
import traceback

# Add parent dir to path (go up one level from neurogolf/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neurogolf.solvers.identity import IdentitySolver
from neurogolf.solvers.constant import ConstantSolver
from neurogolf.solvers.colormap import ColorMapSolver
from neurogolf.solvers.spatial import TransposeSolver, FlipHSolver, FlipVSolver, RotateSolver
from neurogolf.solvers.structural import CropSolver, TranslateSolver
from neurogolf.solvers.advanced import SpatialGatherSolver, GravitySolver
from neurogolf.solvers.learned import LearnedConvSolver
from neurogolf.core.validate import validate_task_quick, calculate_params
from neurogolf.optimize import optimize_model

import onnx


# Solver order: cheapest first
SOLVERS = [
    IdentitySolver(),
    ConstantSolver(),
    ColorMapSolver(),
    TransposeSolver(),
    FlipHSolver(),
    FlipVSolver(),
    RotateSolver(),
    CropSolver(),
    TranslateSolver(),
    SpatialGatherSolver(),
    GravitySolver(),
    LearnedConvSolver(),
]


def load_tasks(data_dir):
    """Load all task JSON files."""
    tasks = {}
    for i in range(1, 401):
        path = os.path.join(data_dir, f"task{i:03d}.json")
        if os.path.exists(path):
            with open(path) as f:
                tasks[i] = json.load(f)
    return tasks


def solve_task(task_num, task_data, output_dir, verbose=False):
    """Try each solver on a task, return (solver_name, model_path) or (None, None)."""
    for solver in SOLVERS:
        try:
            if not solver.detect(task_data):
                continue
            model = solver.build_onnx(task_data)
            if model is None:
                continue

            # Save to temp file and validate
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
                onnx.save(model, f.name)
                tmp_path = f.name

            try:
                passed, failed, total, first_fail = validate_task_quick(tmp_path, task_data)
                if failed == 0 and passed > 0:
                    # Passed! Save to output
                    out_path = os.path.join(output_dir, f"task{task_num:03d}.onnx")
                    onnx.save(model, out_path)
                    if verbose:
                        print(f"  task{task_num:03d}: SOLVED by {solver.name} ({passed}/{total})")
                    return solver.name, out_path
                else:
                    if verbose and failed > 0:
                        print(f"  task{task_num:03d}: {solver.name} failed ({passed}/{total}, fail={first_fail})")
            finally:
                os.unlink(tmp_path)
        except Exception as e:
            if verbose:
                print(f"  task{task_num:03d}: {solver.name} error: {e}")
            continue

    return None, None


def create_default_onnx():
    """Create a default Identity ONNX for unsolved tasks."""
    x = onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 10, 30, 30])
    y = onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 10, 30, 30])
    node = onnx.helper.make_node("Identity", ["input"], ["output"], name="identity")
    graph = onnx.helper.make_graph([node], "g", [x], [y])
    return onnx.helper.make_model(graph, ir_version=10,
                                  opset_imports=[onnx.helper.make_opsetid("", 10)])


def main():
    import argparse
    parser = argparse.ArgumentParser(description="NeuroGolf 2026 Solver")
    parser.add_argument("--data-dir", default="neurogolf-2026",
                        help="Directory containing task JSON files")
    parser.add_argument("--output-dir", default="neurogolf/results/submission",
                        help="Output directory for ONNX files")
    parser.add_argument("--tasks", default=None,
                        help="Comma-separated task numbers to solve (e.g., 1,2,3)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print detailed progress")
    parser.add_argument("--zip", action="store_true",
                        help="Create submission.zip after solving")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load tasks
    print(f"Loading tasks from {args.data_dir}...")
    tasks = load_tasks(args.data_dir)
    print(f"Loaded {len(tasks)} tasks")

    # Determine which tasks to solve
    if args.tasks:
        task_nums = [int(x.strip()) for x in args.tasks.split(",")]
    else:
        task_nums = sorted(tasks.keys())

    # Solve each task
    solved = 0
    failed = 0
    results = {}

    for task_num in task_nums:
        if task_num not in tasks:
            print(f"task{task_num:03d}: NOT FOUND")
            failed += 1
            continue

        solver_name, model_path = solve_task(task_num, tasks[task_num], args.output_dir, args.verbose)
        if solver_name:
            solved += 1
            results[task_num] = solver_name
        else:
            # Create default identity ONNX
            default = create_default_onnx()
            out_path = os.path.join(args.output_dir, f"task{task_num:03d}.onnx")
            onnx.save(default, out_path)
            results[task_num] = "identity_default"
            failed += 1

    print(f"\n=== RESULTS ===")
    print(f"Solved: {solved}/{len(task_nums)}")
    print(f"Default (unsolved): {failed}/{len(task_nums)}")

    # Solver distribution
    from collections import Counter
    dist = Counter(results.values())
    print(f"\nSolver distribution:")
    for name, count in dist.most_common():
        print(f"  {name}: {count}")

    # Create submission.zip
    if args.zip:
        zip_path = os.path.join(args.output_dir, "..", "submission.zip")
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
            for task_num in range(1, 401):
                onnx_file = os.path.join(args.output_dir, f"task{task_num:03d}.onnx")
                if os.path.exists(onnx_file):
                    zf.write(onnx_file, f"task{task_num:03d}.onnx")
        print(f"\nCreated {zip_path}")
        print(f"Zip size: {os.path.getsize(zip_path) / 1024 / 1024:.2f} MB")

    # Estimate score
    total_score = 0
    for task_num in task_nums:
        if results.get(task_num, "").startswith("identity_default"):
            total_score += 1  # unsolved = 1 point
        else:
            # Approximate: most analytical solvers have ~0 cost
            total_score += 25  # approximate
    print(f"\nEstimated score: ~{total_score} (of {len(task_nums) * 25} max)")


if __name__ == "__main__":
    main()
