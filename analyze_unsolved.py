#!/usr/bin/env python3
"""
Analyze unsolved ARC-AGI tasks: classify WHY each solver fails
and assign unsolved tasks to pattern categories.
"""
import json, os, sys
from pathlib import Path
from collections import Counter
from itertools import product

import numpy as np

sys.path.insert(0, "/Users/morningstar/Documents/The 2026 NeuroGolf Championship")
from solve import *

DATA_DIR = "/Users/morningstar/Documents/The 2026 NeuroGolf Championship/neurogolf-2026"

def grid_equals(a, b):
    return a == b

def get_colors(grid):
    return set(v for row in grid for v in row)

def analyze_task(task_num, task):
    """Returns dict of per-solver result and classification."""
    result = {"num": task_num, "solved_by": None, "solver_results": {}, "classification": None}

    for name, fn in SOLVERS:
        try:
            model = fn(task)
            result["solver_results"][name] = model is not None
            if model is not None and result["solved_by"] is None:
                result["solved_by"] = name
        except Exception as e:
            result["solver_results"][name] = False

    # If solved, we still classify (for awareness) but we mainly care about unsolved
    if result["solved_by"] is not None:
        return result

    trains = task.get("train", [])
    tests = task.get("test", [])
    examples = trains + tests

    if not examples:
        result["classification"] = "no_examples"
        return result

    ex0_in = examples[0]["input"]
    ex0_out = examples[0]["output"]
    h_in, w_in = len(ex0_in), len(ex0_in[0]) if ex0_in else 0
    h_out, w_out = len(ex0_out), len(ex0_out[0]) if ex0_out else 0

    # ── Size-related checks ──
    all_same_size = all(
        len(ex["input"]) == h_in and len(ex["input"][0]) == w_in
        and len(ex["output"]) == h_out and len(ex["output"][0]) == w_out
        for ex in examples
    )

    size_changed = h_in != h_out or w_in != w_out

    # ── Identity ──
    is_identity = all(ex["input"] == ex["output"] for ex in examples)

    # ── Color remap (1x1 conv) ──
    def check_colormap():
        mapping = {}
        for ex in trains:
            h = min(len(ex["input"]), len(ex["output"]), GH)
            w = min(len(ex["input"][0]) if ex["input"] else 0, len(ex["output"][0]) if ex["output"] else 0, GW)
            for r in range(h):
                for c in range(w):
                    ic = ex["input"][r][c]
                    oc = ex["output"][r][c]
                    if ic in mapping:
                        if mapping[ic] != oc:
                            return None
                    else:
                        mapping[ic] = oc
        for ex in examples:
            h = min(len(ex["input"]), len(ex["output"]), GH)
            w = min(len(ex["input"][0]) if ex["input"] else 0, len(ex["output"][0]) if ex["output"] else 0, GW)
            for r in range(h):
                for c in range(w):
                    ic = ex["input"][r][c]
                    oc = ex["output"][r][c]
                    exp = mapping.get(ic, ic)
                    if exp != oc:
                        return None
        return mapping

    colormap = check_colormap()

    # ── Spatial transforms ──
    def check_flip():
        for axis in ["h", "v"]:
            ok = True
            for ex in trains[:3]:
                inp = ex["input"]
                out = ex["output"]
                h, w = len(inp), len(inp[0])
                if len(out) != h or len(out[0]) != w:
                    ok = False
                    break
                for r in range(h):
                    for c in range(w):
                        if axis == "h":
                            sr, sc = r, w - 1 - c
                        else:
                            sr, sc = h - 1 - r, c
                        if inp[sr][sc] != out[r][c]:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                return axis
        return None

    def check_rotate():
        for label in [90, 180, 270]:
            ok = True
            for ex in trains[:3]:
                inp = ex["input"]
                out = ex["output"]
                if label == 90:
                    t = [list(row) for row in zip(*inp[::-1])]
                elif label == 180:
                    t = [row[::-1] for row in inp[::-1]]
                else:
                    t = [list(row) for row in zip(*inp)][::-1]
                if t != out:
                    ok = False
                    break
            if ok:
                return label
        return None

    def check_transpose():
        for ex in trains[:3]:
            inp = ex["input"]
            out = ex["output"]
            h, w = len(inp), len(inp[0])
            if len(out) != w or len(out[0]) != h:
                continue
            t = [list(row) for row in zip(*inp)]
            if t == out:
                return True
        return False

    flip = check_flip()
    rotate = check_rotate()
    transpose = check_transpose()

    # ── Translate ──
    def get_translate():
        if not size_changed:
            return None
        for ex in trains[:3]:
            inp = ex["input"]
            out = ex["output"]
            h, w = len(inp), len(inp[0])
            h2, w2 = len(out), len(out[0])
            # Try: output rect at (dy,dx) in larger output
            if h2 > h or w2 > w:
                for dy in range(h2 - h + 1):
                    for dx in range(w2 - w + 1):
                        ok = True
                        for r in range(h):
                            for c in range(w):
                                if inp[r][c] != out[r+dy][c+dx]:
                                    ok = False
                                    break
                            if not ok:
                                break
                        if ok:
                            return f"embed_at_({dy},{dx})"
            if h > h2 or w > w2:
                pass  # crop
        return None

    translate_embed = get_translate()

    # ── Crop ──
    def check_crop():
        if not size_changed:
            return False
        for ex in trains[:3]:
            inp = ex["input"]
            out = ex["output"]
            h, w = len(inp), len(inp[0])
            h2, w2 = len(out), len(out[0])
            if h2 > h or w2 > w:
                return False
            # check if it's a centered crop
            dr = (h - h2) // 2
            dc = (w - w2) // 2
            for r in range(h2):
                for c in range(w2):
                    if inp[r+dr][c+dc] != out[r][c]:
                        return False
            return True
        return False

    crop = check_crop()

    # ── Tile ──
    def check_tile():
        if not size_changed:
            return False
        if h_out <= h_in or w_out <= w_in:
            return False
        if h_out % h_in != 0 or w_out % w_in != 0:
            return False
        for ex in trains[:3]:
            inp = ex["input"]
            out = ex["output"]
            hi, wi = len(inp), len(inp[0])
            ho, wo = len(out), len(out[0])
            if ho % hi != 0 or wo % wi != 0:
                return False
            for r in range(ho):
                for c in range(wo):
                    if inp[r % hi][c % wi] != out[r][c]:
                        return False
        return True

    tile = check_tile()

    # ── Upscale ──
    def check_upscale():
        if not size_changed:
            return False
        if h_out <= h_in or w_out <= w_in:
            return False
        if h_out % h_in != 0 or w_out % w_in != 0:
            return False
        sh = h_out // h_in
        sw = w_out // w_in
        if sh != sw or sh < 2:
            return False
        for ex in trains[:3]:
            inp = ex["input"]
            out = ex["output"]
            hi, wi = len(inp), len(inp[0])
            ho, wo = len(out), len(out[0])
            for r in range(ho):
                for c in range(wo):
                    if inp[r // (ho//hi)][c // (wo//wi)] != out[r][c]:
                        return False
        return True

    upscale = check_upscale()

    # ── Gravity (pixels fall down) ──
    def check_gravity():
        if size_changed:
            return False
        for ex in trains[:3]:
            inp = ex["input"]
            out = ex["output"]
            h, w = len(inp), len(inp[0])
            # For each column, count non-zero colors (by value)
            for c in range(w):
                in_col = [inp[r][c] for r in range(h)]
                out_col = [out[r][c] for r in range(h)]
                # Gravity: same multi-set of colors but sorted (zeros on top)
                in_nonzero = [v for v in in_col if v != 0]
                out_nonzero = [v for v in out_col if v != 0]
                if in_nonzero != out_nonzero:
                    return False
                # Check order: zeros on top, then non-zero in order
                zero_count = sum(1 for v in out_col if v == 0)
                for i in range(zero_count, h):
                    if out_col[i] == 0:
                        return False
        return True

    gravity = check_gravity()

    # ── Flood fill / gap fill ──
    def check_floodfill():
        if size_changed:
            return False
        # Look for: a region of one color surrounded by a border color, filled with another
        for ex in trains[:3]:
            inp = ex["input"]
            out = ex["output"]
            h, w = len(inp), len(inp[0])
            # Find pixels that changed
            changed = {(r, c) for r in range(h) for c in range(w) if inp[r][c] != out[r][c]}
            if not changed:
                continue
            # Check if changed area is connected
            start = next(iter(changed))
            visited = set()
            stack = [start]
            while stack:
                r, c = stack.pop()
                if (r, c) in visited:
                    continue
                if (r, c) not in changed:
                    continue
                visited.add((r, c))
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    stack.append((r+dr, c+dc))
            if visited != changed:
                continue
            # Get the fill color
            fill_colors = {out[r][c] for r, c in changed}
            if len(fill_colors) != 1:
                continue
            fill_color = fill_colors.pop()
            # Check if changed pixels are bounded by a border color
            border_color = None
            for r, c in changed:
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if (nr, nc) not in changed:
                        if 0 <= nr < h and 0 <= nc < w:
                            bc = inp[nr][nc]
                            if border_color is None:
                                border_color = bc
                            elif border_color != bc:
                                return False
            return True
        return False

    floodfill = check_floodfill()

    # ── Kronecker / pattern tile ──
    def check_kronecker():
        if not size_changed:
            return False
        if h_out % h_in != 0 or w_out % w_in != 0:
            return False
        if h_out == h_in or w_out == w_in:
            return False
        sh = h_out // h_in
        sw = w_out // w_in
        # Extract pattern from first train
        ex0 = trains[0]
        pattern = None
        for r in range(h_in):
            for c in range(w_in):
                val = ex0["input"][r][c]
                block = [row[c*sw:(c+1)*sw] for row in ex0["output"][r*sh:(r+1)*sh]]
                if val == 0:
                    if any(block[k][l] != 0 for k in range(sh) for l in range(sw)):
                        return False
                elif pattern is None:
                    pattern = [[block[k][l] / val for l in range(sw)] for k in range(sh)]
                else:
                    for k in range(sh):
                        for l in range(sw):
                            if block[k][l] != val * pattern[k][l]:
                                return False
        return pattern is not None

    kronecker = check_kronecker()

    # ── Border / bounding box ──
    def check_border():
        if size_changed:
            return False
        for ex in trains[:3]:
            inp = ex["input"]
            out = ex["output"]
            h, w = len(inp), len(inp[0])
            # Check: some color's bounding box is drawn in output
            for color in set(v for row in inp for v in row if v != 0):
                cells = [(r, c) for r in range(h) for c in range(w) if inp[r][c] == color]
                if not cells:
                    continue
                min_r = min(r for r, c in cells)
                max_r = max(r for r, c in cells)
                min_c = min(c for r, c in cells)
                max_c = max(c for r, c in cells)
                # Check if output has color on bounding box border
                has_border = False
                for r in range(min_r, max_r + 1):
                    for c in range(min_c, max_c + 1):
                        if (r == min_r or r == max_r or c == min_c or c == max_c):
                            if out[r][c] == color and inp[r][c] != color:
                                has_border = True
                if has_border:
                    return True
        return False

    border = check_border()

    # ── Color by position (pos_colormap) ──
    def check_pos_colormap():
        # All examples must have same input and output size
        for ex in trains:
            if len(ex["input"]) != h_in or len(ex["input"][0]) != w_in:
                return None
            if len(ex["output"]) != h_out or len(ex["output"][0]) != w_out:
                return None
        if h_in != h_out or w_in != w_out:
            return None
        # Different position -> different mapping
        maps = [{} for _ in range(h_in * w_in)]
        for ex in trains:
            for r in range(h_in):
                for c in range(w_in):
                    idx = r * w_in + c
                    ic = ex["input"][r][c]
                    oc = ex["output"][r][c]
                    if ic in maps[idx]:
                        if maps[idx][ic] != oc:
                            return None
                    else:
                        maps[idx][ic] = oc
        # Check not global
        ref = maps[0]
        if all(m == ref for m in maps):
            return None
        # Check test
        for ex in tests:
            for r in range(h_in):
                for c in range(w_in):
                    idx = r * w_in + c
                    ic = ex["input"][r][c]
                    oc = ex["output"][r][c]
                    exp = maps[idx].get(ic, ic)
                    if exp != oc:
                        return None
        return maps

    pos_colormap = check_pos_colormap()

    # ── Erosion / dilation ──
    def check_morphology():
        if size_changed:
            return None
        for mode in ["erode", "dilate"]:
            ok = True
            for ex in trains[:3]:
                inp = ex["input"]
                out = ex["output"]
                h, w = len(inp), len(inp[0])
                for r in range(h):
                    for c in range(w):
                        neigh = [inp[nr][nc]
                                 for dr in [-1,0,1] for dc in [-1,0,1]
                                 for nr, nc in [(r+dr, c+dc)]
                                 if 0 <= nr < h and 0 <= nc < w]
                        if mode == "erode":
                            exp = min(neigh) if neigh else 0
                        else:
                            exp = max(neigh) if neigh else 0
                        if out[r][c] != exp:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                return mode
        return None

    morphology = check_morphology()

    # ── Symmetry / mirror ──
    def check_mirror():
        if size_changed:
            return None
        for axis, label in [("h", "mirror_h"), ("v", "mirror_v"), ("d1", "mirror_d1"), ("d2", "mirror_d2")]:
            ok = True
            for ex in trains[:3]:
                inp = ex["input"]
                out = ex["output"]
                h, w = len(inp), len(inp[0])
                for r in range(h):
                    for c in range(w):
                        if axis == "h":
                            sr, sc = r, w - 1 - c
                        elif axis == "v":
                            sr, sc = h - 1 - r, c
                        elif axis == "d1":
                            sr, sc = c, r
                        else:
                            sr, sc = w - 1 - c, h - 1 - r
                        if not (0 <= sr < h and 0 <= sc < w) or inp[sr][sc] != out[r][c]:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                return label
        return None

    mirror = check_mirror()

    # ── Outpainting / completion ──
    def check_outpaint():
        if not size_changed:
            return False
        if h_out > h_in or w_out > w_in:
            # Input pixels all present in output
            for ex in trains[:3]:
                inp = ex["input"]
                out = ex["output"]
                hi, wi = len(inp), len(inp[0])
                ho, wo = len(out), len(out[0])
                # Check: input appears somewhere in output
                found = False
                for dy in range(ho - hi + 1):
                    for dx in range(wo - wi + 1):
                        match = all(inp[r][c] == out[r+dy][c+dx]
                                    for r in range(hi) for c in range(wi))
                        if match:
                            found = True
                            break
                    if found:
                        break
                if not found:
                    return False
            return True
        return False

    outpaint = check_outpaint()

    # ── Count / classification ──

    # Determine classification
    if is_identity:
        cls = "identity"
    elif colormap and pos_colormap is None:
        cls = "color_remap"
    elif pos_colormap:
        cls = "pos_colormap"
    elif flip:
        cls = f"flip_{flip}"
    elif rotate:
        cls = f"rotate_{rotate}"
    elif transpose:
        cls = "transpose"
    elif mirror:
        cls = mirror
    elif tile:
        cls = "tile"
    elif upscale:
        cls = "upscale"
    elif kronecker:
        cls = "kronecker"
    elif crop:
        cls = "crop"
    elif outpaint:
        cls = "outpaint"
    elif translate_embed:
        cls = "translate_embed"
    elif gravity:
        cls = "gravity"
    elif floodfill:
        cls = "flood_fill"
    elif morphology:
        cls = f"morphology_{morphology}"
    elif border:
        cls = "bounding_box"
    elif size_changed:
        # Generic size change
        cls = "size_change_uncategorized"
    else:
        cls = "same_size_uncategorized"

    result["classification"] = cls
    return result

def main():
    all_results = {}
    for i in range(1, 401):
        fp = os.path.join(DATA_DIR, f"task{i:03d}.json")
        with open(fp) as f:
            task = json.load(f)
        all_results[i] = analyze_task(i, task)

    # ── Summary ──
    solved_count = sum(1 for r in all_results.values() if r["solved_by"] is not None)
    unsolved_count = 400 - solved_count

    print(f"Total: 400 tasks")
    print(f"Solved: {solved_count}")
    print(f"Unsolved: {unsolved_count}")
    print()

    # Solver distribution
    solver_dist = Counter(r["solved_by"] for r in all_results.values() if r["solved_by"] is not None)
    print("=== Solver distribution (solved tasks) ===")
    for name, count in solver_dist.most_common():
        print(f"  {name}: {count}")
    print()

    # Classification of unsolved
    unsolved = {n: r for n, r in all_results.items() if r["solved_by"] is None}
    cls_dist = Counter(r["classification"] for r in unsolved.values())
    print("=== Unsolved task classification ===")
    for cls, count in cls_dist.most_common():
        print(f"  {cls}: {count}")
    print()

    # Per-category task IDs
    by_cls = {}
    for n, r in unsolved.items():
        by_cls.setdefault(r["classification"], []).append(n)

    print("=== Unsolved task IDs by category ===")
    for cls in sorted(by_cls.keys()):
        ids = by_cls[cls]
        print(f"  {cls} ({len(ids)}): {ids}")
    print()

    # Detailed classification logic
    print("=== Detailed unsolved analysis ===")
    for n, r in sorted(unsolved.items()):
        print(f"  task{n:03d}: {r['classification']}")
        # Show which solvers passed/failed
        failures = [name for name, ok in r["solver_results"].items() if not ok]

    # Save to file
    output = {
        "total": 400,
        "solved": solved_count,
        "unsolved": unsolved_count,
        "solver_dist": dict(solver_dist),
        "cls_dist": dict(cls_dist),
        "by_cls": {cls: sorted(ids) for cls, ids in by_cls.items()},
        "unsolved_details": {n: {"classification": r["classification"], "solver_results": r["solver_results"]}
                              for n, r in sorted(unsolved.items())}
    }
    out_path = "/Users/morningstar/Documents/The 2026 NeuroGolf Championship/analysis_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nDetailed results saved to {out_path}")

if __name__ == "__main__":
    main()
