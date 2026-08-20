#!/usr/bin/env python3
"""
Deeper second-pass analysis for the uncategorized tasks.
"""
import json, os, sys
from collections import Counter, defaultdict

import numpy as np

DATA_DIR = "/Users/morningstar/Documents/The 2026 NeuroGolf Championship/neurogolf-2026"
RESULTS_FILE = "/Users/morningstar/Documents/The 2026 NeuroGolf Championship/analysis_results.json"

with open(RESULTS_FILE) as f:
    results = json.load(f)

def load_task(n):
    fp = os.path.join(DATA_DIR, f"task{n:03d}.json")
    with open(fp) as f:
        return json.load(f)

def classify_size_change(task):
    """Detailed classification for size-changing tasks."""
    trains = task.get("train", [])
    if not trains:
        return "no_trains"
    ex0 = trains[0]
    h_in, w_in = len(ex0["input"]), len(ex0["input"][0])
    h_out, w_out = len(ex0["output"]), len(ex0["output"][0])

    # Ratio
    ratio_h = h_out / h_in if h_in else 0
    ratio_w = w_out / w_in if w_in else 0

    # Check if input is embedded in output (outpainting / padding)
    for ex in trains[:3]:
        inp = ex["input"]
        out = ex["output"]
        hi, wi = len(inp), len(inp[0])
        ho, wo = len(out), len(out[0])

        # Check if output contains input as subgrid (at some offset)
        for dy in range(ho - hi + 1):
            for dx in range(wo - wi + 1):
                if all(inp[r][c] == out[r+dy][c+dx]
                       for r in range(hi) for c in range(wi)):
                    # Found input embedded in output
                    # What's the rest of the output?
                    return "embed_input_in_output"
        # Check if output is a subgrid of input (crop-like)
        if ho < hi or wo < wi:
            for dy in range(hi - ho + 1):
                for dx in range(wi - wo + 1):
                    if all(out[r][c] == inp[r+dy][c+dx]
                           for r in range(ho) for c in range(wo)):
                        return "extract_subgrid"

    # Column-specific patterns
    if h_in == h_out and w_out > w_in:
        # Same height, wider output
        return f"wider_output_w{w_out}_h{h_out}"
    if w_in == w_out and h_out > h_in:
        # Same width, taller output
        return f"taller_output"
    if h_in == h_out and w_out < w_in:
        return f"narrower_output"
    if w_in == w_out and h_out < h_in:
        return f"shorter_output"

    # Both dimensions changed
    if h_out > h_in and w_out > w_in:
        return f"bigger_{h_out}x{w_out}_from_{h_in}x{w_in}"
    if h_out < h_in and w_out < w_in:
        return f"smaller_{h_out}x{w_out}_from_{h_in}x{w_in}"
    if h_out > h_in and w_out < w_in:
        return f"taller_narrower"
    if h_out < h_in and w_out > w_in:
        return f"shorter_wider"

    return f"other_{h_in}x{w_in}_to_{h_out}x{w_out}"


def classify_same_size(task):
    """Detailed classification for same-size tasks."""
    trains = task.get("train", [])
    if not trains:
        return "no_trains"
    examples = task.get("train", []) + task.get("test", [])
    ex0 = trains[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])

    # Verify all examples are actually same-size
    for ex in examples:
        hi = len(ex["input"])
        wi = len(ex["input"][0]) if hi else 0
        ho = len(ex["output"])
        wo = len(ex["output"][0]) if ho else 0
        if hi != h or wi != w:
            return f"size_mismatch_input_{hi}x{wi}_vs_{h}x{w}"
        if hi != ho or wi != wo:
            return f"size_mismatch_in_out_{hi}x{wi}_to_{ho}x{wo}"

    # ── Identity check ──
    if all(ex["input"] == ex["output"] for ex in examples):
        return "identity"

    # ── Color remap (solver already does this, but check if maybe test has different colors) ──
    mapping = {}
    is_global_colormap = True
    for ex in trains:
        for r in range(h):
            for c in range(w):
                ic = ex["input"][r][c]
                oc = ex["output"][r][c]
                if ic in mapping:
                    if mapping[ic] != oc:
                        is_global_colormap = False
                else:
                    mapping[ic] = oc
    if is_global_colormap:
        # Check test
        ok = True
        for ex in task.get("test", []):
            for r in range(h):
                for c in range(w):
                    ic = ex["input"][r][c]
                    oc = ex["output"][r][c]
                    exp = mapping.get(ic, ic)
                    if exp != oc:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok and len(mapping) > 0:
            return "global_colormap"

    # ── Check if it's a selective color change (only certain pixels change) ──
    # Count changed pixels per example
    for ex in trains:
        changes = sum(1 for r in range(h) for c in range(w) if ex["input"][r][c] != ex["output"][r][c])
        if changes <= 2:
            return "minimal_change"

    # ── Check for object counting (distinct objects colored differently) ──
    # Look at first example: are there connected components that get colored?
    inp = trains[0]["input"]
    out = trains[0]["output"]
    # Count objects in input vs output
    def count_objects(grid):
        visited = [[False]*w for _ in range(h)]
        objects = []
        for r in range(h):
            for c in range(w):
                if not visited[r][c] and grid[r][c] != 0:
                    color = grid[r][c]
                    obj = []
                    stack = [(r, c)]
                    while stack:
                        rr, cc = stack.pop()
                        if rr < 0 or rr >= h or cc < 0 or cc >= w:
                            continue
                        if visited[rr][cc]:
                            continue
                        if grid[rr][cc] != color:
                            continue
                        visited[rr][cc] = True
                        obj.append((rr, cc))
                        stack.extend([(rr-1,cc),(rr+1,cc),(rr,cc-1),(rr,cc+1)])
                    objects.append((color, obj))
        return objects

    in_objs = count_objects(inp)
    out_objs = count_objects(out)

    # If output has more objects (different colors), it might be object detection/coloring
    if len(out_objs) > len(in_objs):
        # Check: each input object gets mapped to a single output color
        mapping_ok = True
        for col_in, obj in in_objs:
            out_colors = set(out[r][c] for r, c in obj)
            if len(out_colors) > 1:
                mapping_ok = False
                break
        if mapping_ok:
            return "object_recolor"

    # ── Symmetry / reflection
    def check_sym():
        for axis_name, axis_fn in [("h", lambda r,c,w: (r, w-1-c)),
                                    ("v", lambda r,c,h: (h-1-r, c)),
                                    ("both", lambda r,c,h,w: (h-1-r, w-1-c))]:
            ok = True
            for ex in trains[:3]:
                inp2 = ex["input"]
                out2 = ex["output"]
                hi, wi = len(inp2), len(inp2[0])
                for r in range(hi):
                    for c in range(wi):
                        if axis_name == "both":
                            sr, sc = hi-1-r, wi-1-c
                        elif axis_name == "h":
                            sr, sc = r, wi-1-c
                        else:
                            sr, sc = hi-1-r, c
                        if inp2[sr][sc] != out2[r][c]:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                return f"mirror_{axis_name}"
        return None

    sym = check_sym()
    if sym:
        return sym

    # ── Check for "fill border/bounding box" that our check might have missed
    # Check: does output add border(s) around existing content?
    added = set()
    for r in range(h):
        for c in range(w):
            if inp[r][c] == 0 and out[r][c] != 0:
                added.add(out[r][c])
    if added:
        # Check if these added pixels form a border around some colored region
        border_color = added.pop()
        # Find what's inside
        seen = set()
        interior_colors = set()
        for r in range(h):
            for c in range(w):
                if out[r][c] == border_color and inp[r][c] == 0:
                    # Check neighbors
                    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                        nr, nc = r+dr, c+dc
                        if 0 <= nr < h and 0 <= nc < w and inp[nr][nc] != 0:
                            interior_colors.add(inp[nr][nc])
        if interior_colors:
            return f"adds_{border_color}_border_around_{interior_colors}"

    # ── Check if it's drawing lines/patterns connecting objects
    # See if output adds lines connecting existing pixels
    diff_count = sum(1 for r in range(h) for c in range(w) if inp[r][c] != out[r][c])
    if diff_count > 0:
        # If additions are connected and lie between existing colored pixels
        added_pixels = [(r,c) for r in range(h) for c in range(w) if inp[r][c] == 0 and out[r][c] != 0]
        if added_pixels and len(added_pixels) < h*w*0.5:
            return f"adds_{len(added_pixels)}_pixels"

    # ── Can't identify specific pattern
    # Show the first example
    return f"unrecognized_{h}x{w}_changes{diff_count}"


def main():
    by_cls = results["by_cls"]
    unsolved_details = results["unsolved_details"]

    print("=" * 80)
    print("DEEP ANALYSIS OF SIZE_CHANGE_UNCATEGORIZED")
    print("=" * 80)
    size_change_ids = by_cls.get("size_change_uncategorized", [])
    size_details = Counter()
    size_by_id = {}
    for n in size_change_ids:
        task = load_task(n)
        cls = classify_size_change(task)
        size_details[cls] += 1
        size_by_id[n] = cls
    print(f"\nTotal: {len(size_change_ids)}\n")
    for cls, count in size_details.most_common():
        ids = [n for n in size_change_ids if size_by_id[n] == cls]
        print(f"  {cls}: {count} (ids: {ids[:10]}{'...' if len(ids) > 10 else ''})")

    print()
    print("=" * 80)
    print("DEEP ANALYSIS OF SAME_SIZE_UNCATEGORIZED")
    print("=" * 80)
    same_size_ids = by_cls.get("same_size_uncategorized", [])
    same_details = Counter()
    same_by_id = {}
    for n in same_size_ids:
        task = load_task(n)
        cls = classify_same_size(task)
        same_details[cls] += 1
        same_by_id[n] = cls
    print(f"\nTotal: {len(same_size_ids)}\n")
    for cls, count in same_details.most_common():
        ids = [n for n in same_size_ids if same_by_id[n] == cls]
        print(f"  {cls}: {count} (ids: {ids[:15]}{'...' if len(ids) > 15 else ''})")

    # ── Summary of all categories ──
    print()
    print("=" * 80)
    print("CONSOLIDATED CLASSIFICATION")
    print("=" * 80)

    # Build consolidated categories from first pass + deep analysis
    consolidated = Counter()

    # Already-classified
    for cls in by_cls:
        if cls not in ("same_size_uncategorized", "size_change_uncategorized"):
            consolidated[cls] = len(by_cls[cls])

    # Add deep size-change details
    for cls, count in size_details.most_common():
        consolidated[f"size_{cls}"] = count

    # Add deep same-size details
    for cls, count in same_details.most_common():
        consolidated[f"same_{cls}"] = count

    for cls, count in consolidated.most_common():
        print(f"  {cls}: {count}")

    # Save consolidated results
    output = {
        "consolidated": dict(consolidated),
        "size_deep": dict(size_details),
        "same_deep": dict(same_details),
        "size_by_id": size_by_id,
        "same_by_id": same_by_id,
        "by_cls": by_cls
    }
    out_path = "/Users/morningstar/Documents/The 2026 NeuroGolf Championship/deep_analysis.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")

if __name__ == "__main__":
    main()
