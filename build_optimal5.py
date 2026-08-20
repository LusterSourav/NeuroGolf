#!/usr/bin/env python3
"""Build correctness-aware blend: cheapest correct model per task."""
import os, sys, json, shutil, zipfile, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

BASE = Path("/Users/morningstar/Documents/The 2026 NeuroGolf Championship")
OUT = BASE / "neurogolf" / "results" / "submission"
CACHE = BASE / "scores_cache_v3.json"
CORRECT_CACHE = BASE / "correctness_cache.json"

SOURCES = {
    "massimiliano": BASE / "pre-solved/massimiliano/submission",
    "thisray": BASE / "pre-solved/thisray/submission",
    "octaviograu": BASE / "pre-solved/octaviograu/submission",
    "konbu17": BASE / "pre-solved/konbu17",
    "biohack44": BASE / "pre-solved/biohack44",
    "afr1ste": BASE / "pre-solved/afr1ste",
    "needless090": BASE / "pre-solved/needless090",
    "franksunp": BASE / "pre-solved/franksunp",
    "rogermt7167": BASE / "pre-solved/rogermt7167",
    "rogermt7152": BASE / "pre-solved/rogermt7152",
    "kojimar_base": BASE / "pre-solved/kojimar/base_submission",
    "kojimar_over": BASE / "pre-solved/kojimar/overrides",
}

def grid_to_tensor(grid):
    t = np.zeros((1, 10, 30, 30), dtype=np.float32)
    for r, row in enumerate(grid):
        for c, color in enumerate(row):
            t[0, color, r, c] = 1.0
    return t

def check_correctness(args):
    tn, src_name, fp = args
    try:
        import onnxruntime as ort
        task_path = BASE / f"neurogolf-2026/{tn}.json"
        with open(task_path) as f:
            task = json.load(f)
        sess = ort.InferenceSession(str(fp), providers=["CPUExecutionProvider"])
        for ex in task["train"] + task["test"]:
            inp = grid_to_tensor(ex["input"])
            out = sess.run(None, {"input": inp})[0]
            thresholded = (out > 0.0).astype(float)
            expected = grid_to_tensor(ex["output"])
            if not np.array_equal(thresholded, expected):
                return tn, src_name, False
        return tn, src_name, True
    except:
        return tn, src_name, False

def main():
    with open(CACHE) as f:
        cache = json.load(f)

    # Load correctness cache
    if CORRECT_CACHE.exists():
        with open(CORRECT_CACHE) as f:
            correct_cache = json.load(f)
    else:
        correct_cache = {}

    # Find all source+task combos that need correctness checking
    jobs = []
    for src_name, src_dir in SOURCES.items():
        if not src_dir.exists():
            continue
        for fp in sorted(src_dir.glob("task*.onnx")):
            tn = fp.stem
            key = f"{tn}:{src_name}"
            if key not in correct_cache:
                jobs.append((tn, src_name, str(fp)))

    if jobs:
        print(f"Checking correctness for {len(jobs)} models...")
        done = 0
        with ProcessPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(check_correctness, j): j for j in jobs}
            for f in as_completed(futs):
                tn, src, ok = f.result()
                correct_cache[f"{tn}:{src}"] = ok
                done += 1
                if done % 100 == 0:
                    print(f"  {done}/{len(jobs)}")
                    with open(CORRECT_CACHE, "w") as f:
                        json.dump(correct_cache, f)
        with open(CORRECT_CACHE, "w") as f:
            json.dump(correct_cache, f)
        print(f"Checked {len(jobs)} models, cache now {len(correct_cache)}")

    # Pick cheapest correct model per task
    best = {}
    for key, val in cache.items():
        if not val.get("ok", False):
            continue
        tn, src = key.rsplit(":", 1)
        if not correct_cache.get(f"{tn}:{src}", False):
            continue
        if tn not in best or val["cost"] < best[tn]["cost"]:
            best[tn] = {**val, "src": src}

    # Calculate score
    total = 0
    for i in range(1, 401):
        tn = f"task{i:03d}"
        if tn in best:
            c = best[tn]["cost"]
            s = max(1.0, 25.0 - math.log(max(1.0, c)))
            total += s
    print(f"\nCorrectness-aware score: {total:.2f} ({len(best)}/400)")

    # Source distribution
    src_counts = {}
    for v in best.values():
        src_counts[v["src"]] = src_counts.get(v["src"], 0) + 1
    for s, c in sorted(src_counts.items(), key=lambda x: -x[1]):
        print(f"  {s}: {c}")

    # Show worst tasks
    worst = sorted(best.items(), key=lambda x: -x[1]["cost"])[:20]
    print("\nWorst 20 tasks:")
    for tn, v in worst:
        s = max(1.0, 25.0 - math.log(max(1.0, v["cost"])))
        print(f"  {tn}: cost={v['cost']:>8} score={s:.2f} src={v['src']}")

    # Build submission
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    for i in range(1, 401):
        tn = f"task{i:03d}"
        if tn in best:
            src = best[tn]["src"]
            src_dir = SOURCES[src]
            shutil.copy(src_dir / f"{tn}.onnx", OUT / f"{tn}.onnx")
        else:
            import onnx, onnx.helper
            vi = onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 10, 30, 30])
            vo = onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, None)
            n = onnx.helper.make_node("Identity", ["input"], ["output"])
            g = onnx.helper.make_graph([n], "g", [vi], [vo])
            m = onnx.helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", 10)])
            m.ir_version = 10
            onnx.save(m, str(OUT / f"{tn}.onnx"))

    zp = BASE / "neurogolf" / "results" / "submission.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for fp in sorted(OUT.glob("task*.onnx")):
            z.write(fp, fp.name)
    print(f"\nZip: {zp} ({zp.stat().st_size / 1024:.0f} KB)")

if __name__ == "__main__":
    main()
