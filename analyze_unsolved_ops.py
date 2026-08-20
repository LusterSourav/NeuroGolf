#!/usr/bin/env python3
"""
Analyze pre-solved ONNX models from massimiliano for unsolved tasks.
Extracts op sequences, categorizes by pattern, writes summary.
"""
import json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
import onnx
import numpy as np

BASE = Path("/Users/morningstar/Documents/The 2026 NeuroGolf Championship")
TASK_DIR = BASE / "neurogolf-2026"
PRE_DIR = BASE / "pre-solved" / "massimiliano" / "submission"

# ── Step 1: Find unsolved tasks ──
sys.path.insert(0, str(BASE))
import solve

unsolved = []
solved_by = {}
for i in range(1, 401):
    fp = TASK_DIR / f"task{i:03d}.json"
    if not fp.exists():
        continue
    with open(fp) as f:
        t = json.load(f)
    found = False
    for name, fn in solve.SOLVERS:
        try:
            if fn(t) is not None:
                solved_by[i] = name
                found = True
                break
        except:
            pass
    if not found:
        unsolved.append(i)

print(f"Unsolved tasks: {len(unsolved)}")
print(f"Solved tasks: {len(solved_by)}")

# ── Step 2: Analyze pre-solved models for unsolved tasks ──
results = {}
for i in unsolved:
    onnx_path = PRE_DIR / f"task{i:03d}.onnx"
    if not onnx_path.exists():
        results[i] = {"error": "no pre-solved model"}
        continue

    model = onnx.load(str(onnx_path))
    graph = model.graph

    # Extract op types in order (skip initializers/inputs/outputs)
    node_ops = []
    for node in graph.node:
        node_ops.append(node.op_type)

    # Count non-trivial ops
    trivial = {"Constant", "Cast", "Reshape"}
    key_ops = [op for op in node_ops if op not in trivial]

    # Model size
    size_bytes = os.path.getsize(str(onnx_path))

    results[i] = {
        "ops": node_ops,
        "op_counts": dict(Counter(node_ops)),
        "key_ops": key_ops,
        "key_op_counts": dict(Counter(key_ops)),
        "num_nodes": len(node_ops),
        "size_bytes": size_bytes,
        "unique_ops": list(set(node_ops)),
    }

# ── Step 3: Categorize by op pattern ──
categories = defaultdict(list)

for i, info in results.items():
    if "error" in info:
        categories["error"].append(i)
        continue

    key_set = set(info["key_ops"])
    key_counts = info["key_op_counts"]

    # Classify based on dominant key ops
    if "Conv" in key_counts and key_counts["Conv"] >= 3:
        categories["Conv-heavy"].append(i)
    elif "ScatterND" in key_set:
        categories["ScatterND"].append(i)
    elif "CumSum" in key_set:
        categories["CumSum"].append(i)
    elif "Tile" in key_set and "Pad" in key_set:
        categories["Tile+Pad"].append(i)
    elif "Equal" in key_set or "Where" in key_set:
        categories["Equal/Where"].append(i)
    elif "Gather" in key_set or "GatherND" in key_set:
        categories["Gather"].append(i)
    elif "MaxPool" in key_set or "AveragePool" in key_set:
        categories["Pool"].append(i)
    elif "Resize" in key_set:
        categories["Resize"].append(i)
    elif "Slice" in key_set:
        categories["Slice-heavy"].append(i)
    elif "Transpose" in key_set:
        categories["Transpose"].append(i)
    elif "Neg" in key_set or "Abs" in key_set:
        categories["Arithmetic"].append(i)
    elif "OneHot" in key_set:
        categories["OneHot"].append(i)
    elif len(info["key_ops"]) <= 3:
        categories["minimal"].append(i)
    else:
        categories["other"].append(i)

# ── Step 4: Find op signature patterns (fingerprint) ──
fingerprint_groups = defaultdict(list)
for i, info in results.items():
    if "error" in info:
        continue
    # Create a fingerprint: sequence of key ops only
    fp = tuple(info["key_ops"])
    fingerprint_groups[fp].append(i)

# ── Write summary ──
out_path = BASE / "pre_solved_op_summary.md"
with open(out_path, "w") as f:
    f.write("# Pre-Solved ONNX Op Analysis — massimiliano\n\n")
    f.write(f"**Unsolved tasks:** {len(unsolved)} / 400\n\n")

    # Summary by category
    f.write("## Categories by Op Pattern\n\n")
    for cat, tasks in sorted(categories.items(), key=lambda x: -len(x[1])):
        f.write(f"### {cat} ({len(tasks)} tasks)\n")
        f.write(f"Tasks: `{tasks}`\n\n")

    # Op frequency across all unsolved
    f.write("## Op Frequency Across All Unsolved Tasks\n\n")
    all_op_counts = Counter()
    for i, info in results.items():
        if "error" not in info:
            all_op_counts.update(info["op_counts"])
    f.write("| Op | Total Count | Tasks Using |\n")
    f.write("|---|---|---|\n")
    op_task_count = Counter()
    for i, info in results.items():
        if "error" not in info:
            for op in set(info["ops"]):
                op_task_count[op] += 1
    for op, total in all_op_counts.most_common():
        f.write(f"| {op} | {total} | {op_task_count[op]} |\n")
    f.write("\n")

    # Key op frequency (non-trivial)
    f.write("## Key Op Frequency (non-trivial)\n\n")
    all_key_counts = Counter()
    key_task_count = Counter()
    for i, info in results.items():
        if "error" not in info:
            all_key_counts.update(info["key_op_counts"])
            for op in set(info["key_ops"]):
                key_task_count[op] += 1
    f.write("| Op | Total Count | Tasks Using |\n")
    f.write("|---|---|---|\n")
    for op, total in all_key_counts.most_common():
        f.write(f"| {op} | {total} | {key_task_count[op]} |\n")
    f.write("\n")

    # Common op fingerprints (top patterns)
    f.write("## Common Op Fingerprints (key ops only)\n\n")
    sorted_fps = sorted(fingerprint_groups.items(), key=lambda x: -len(x[1]))
    for fp, tasks in sorted_fps[:30]:
        if len(tasks) < 2:
            break
        f.write(f"**{len(tasks)} tasks:** `{list(fp)}`\n")
        f.write(f"Tasks: `{tasks}`\n\n")

    # Per-task detail
    f.write("## Per-Task Detail\n\n")
    for i in sorted(results.keys()):
        info = results[i]
        f.write(f"### task{i:03d}\n")
        if "error" in info:
            f.write(f"- Error: {info['error']}\n\n")
            continue
        f.write(f"- Nodes: {info['num_nodes']}, Size: {info['size_bytes']:,} bytes\n")
        f.write(f"- All ops: `{info['ops']}`\n")
        f.write(f"- Key ops: `{info['key_ops']}`\n")
        f.write(f"- Key op counts: `{info['key_op_counts']}`\n\n")

print(f"Summary written to {out_path}")
print(f"\nCategories:")
for cat, tasks in sorted(categories.items(), key=lambda x: -len(x[1])):
    print(f"  {cat}: {len(tasks)} tasks")
