#!/usr/bin/env python3
"""
blend.py — Downloaded pre-solved ONNX blender
For each task, validate all candidates, pick smallest correct.
"""

import json, os, sys, tempfile, zipfile, shutil, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import onnx
import onnxruntime

warnings.filterwarnings("ignore")
os.environ["ORT_LOG_LEVEL"] = "3"

CH = 10
GH, GW = 30, 30
SHAPE = [1, CH, GH, GW]

BASE = Path("/Users/morningstar/Documents/The 2026 NeuroGolf Championship")
DATA_DIR = BASE / "neurogolf-2026"
OUT_DIR = BASE / "neurogolf" / "results" / "submission"

# Sources with their ONNX file locations
SOURCES = [
    ("afr1ste", BASE / "pre-solved" / "afr1ste"),
    ("biohack44", BASE / "pre-solved" / "biohack44"),
    ("konbu17", BASE / "pre-solved" / "konbu17"),
    ("massimiliano", BASE / "pre-solved" / "massimiliano" / "submission"),
    ("needless090", BASE / "pre-solved" / "needless090"),
    ("octaviograu", BASE / "pre-solved" / "octaviograu" / "submission"),
    ("thisray", BASE / "pre-solved" / "thisray" / "submission"),
    # Our own solver output
    ("ours", OUT_DIR),
]


def grid2oh(grid):
    t = np.zeros((1, CH, GH, GW), dtype=np.float32)
    h, w = len(grid), len(grid[0]) if grid else 0
    for r in range(min(h, GH)):
        for c in range(min(w, GW)):
            v = grid[r][c]
            if 0 <= v < CH:
                t[0, v, r, c] = 1.0
    return t


def validate_onnx(model_path, task_data):
    """Validate ONNX against all train+test+arc-gen examples. Returns (pass, file_size)."""
    try:
        fsize = os.path.getsize(model_path)
        sess = onnxruntime.InferenceSession(str(model_path))
        
        examples = task_data.get("train", []) + task_data.get("test", [])
        # Also check arc-gen (up to 10 for speed)
        arc_gen = task_data.get("arc-gen", [])
        if len(arc_gen) > 10:
            # Sample 10 evenly spaced
            step = max(1, len(arc_gen) // 10)
            examples += arc_gen[::step][:10]
        else:
            examples += arc_gen
        
        for ex in examples:
            inp = grid2oh(ex["input"])
            exp = grid2oh(ex["output"])
            out = sess.run(["output"], {"input": inp})[0]
            out = (out > 0.5).astype(np.float32)
            
            h_act = len(ex["output"])
            w_act = len(ex["output"][0]) if h_act else 0
            # Check active region matches
            if not np.array_equal(out[:, :, :h_act, :w_act], exp[:, :, :h_act, :w_act]):
                return False, fsize
        
        return True, fsize
    except Exception as e:
        return False, 0


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=None, help="Comma-separated task numbers")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args()

    # Load all task data
    tasks = {}
    for i in range(1, 401):
        fp = DATA_DIR / f"task{i:03d}.json"
        if fp.exists():
            with open(fp) as f:
                tasks[i] = json.load(f)
    print(f"Loaded {len(tasks)} tasks")

    # Parse task list
    if args.tasks:
        task_nums = [int(x) for x in args.tasks.split(",")]
    else:
        task_nums = sorted(tasks.keys())

    # For each task, collect candidates from all sources
    stats = defaultdict(int)
    solved = 0
    unsolved = 0
    results = {}

    for n in task_nums:
        if n not in tasks:
            continue
        
        candidates = []
        for src_name, src_dir in SOURCES:
            onnx_path = src_dir / f"task{n:03d}.onnx"
            if onnx_path.exists():
                candidates.append((src_name, onnx_path))
        
        if not candidates:
            unsolved += 1
            stats["no_candidates"] += 1
            if args.verbose:
                print(f"  task{n:03d}: NO CANDIDATES")
            continue
        
        # Validate each candidate, pick smallest correct
        best_src = None
        best_path = None
        best_size = float("inf")
        
        for src_name, onnx_path in candidates:
            ok, fsize = validate_onnx(onnx_path, tasks[n])
            if ok and fsize < best_size:
                best_src = src_name
                best_path = onnx_path
                best_size = fsize
        
        if best_path:
            # Copy best to output (skip if already there)
            out_path = OUT_DIR / f"task{n:03d}.onnx"
            if best_path.resolve() != out_path.resolve():
                shutil.copy2(best_path, out_path)
            solved += 1
            stats[best_src] += 1
            if args.verbose:
                print(f"  task{n:03d}: {best_src} ({best_size} bytes)")
        else:
            unsolved += 1
            stats["all_failed"] += 1
            if args.verbose:
                sources_tried = [s for s, _ in candidates]
                print(f"  task{n:03d}: ALL FAILED from {sources_tried}")

    print(f"\n{'='*60}")
    print(f"SOLVED: {solved}/{len(task_nums)}  |  UNSOLVED: {unsolved}/{len(task_nums)}")
    print(f"\nSource distribution:")
    for k, v in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")

    # Create submission.zip
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zp = BASE / "neurogolf" / "results" / "submission.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for i in range(1, 401):
            fp = OUT_DIR / f"task{i:03d}.onnx"
            if fp.exists():
                zf.write(fp, f"task{i:03d}.onnx")
    print(f"\nZip: {zp} ({os.path.getsize(zp)/1024/1024:.2f} MB)")

    return solved


if __name__ == "__main__":
    main()
