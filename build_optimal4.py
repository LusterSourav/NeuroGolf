#!/usr/bin/env python3
"""Profile all sources and pick cheapest per task."""
import os, sys, json, shutil, zipfile, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

BASE = Path("/Users/morningstar/Documents/The 2026 NeuroGolf Championship")
OUT = BASE / "neurogolf" / "results" / "submission"
CACHE = BASE / "scores_cache_v3.json"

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

def profile_one(args):
    task, src_name, fp = args
    try:
        import onnx, onnxruntime as ort, onnx.shape_inference
        m = onnx.load(str(fp), load_external_data=False)
        model_bytes = m.SerializeToString()
        
        unused = [i.name for i in m.graph.initializer 
                  if not any(n.input and i.name in n.input for n in m.graph.node)]
        used_names = set(i.name for i in m.graph.initializer) - set(unused)
        params = sum(math.prod(i.dims) for i in m.graph.initializer if i.name in used_names)
        
        m2 = onnx.shape_inference.infer_shapes(m)
        dtype_map = {1:1,6:4,7:4,10:8,11:8}
        mem = 0
        for t in list(m2.graph.value_info) + list(m2.graph.output):
            if not t.HasField('type') or not t.type.tensor_type.shape.dim:
                continue
            dims = [d.dim_value if d.dim_value > 0 else 1 for d in t.type.tensor_type.shape.dim]
            if dims:
                mem += math.prod(dims) * dtype_map.get(t.type.tensor_type.elem_type, 4)
        
        cost = mem + params
        return task, src_name, cost, mem, params, True
    except Exception as e:
        return task, src_name, 999999, 0, 0, False

def or_empty(inp):
    import numpy as np
    shp = [d if isinstance(d, int) else 1 for d in inp.shape]
    return np.zeros(shp, dtype=np.float32)

def main():
    if CACHE.exists():
        with open(CACHE) as f:
            cache = json.load(f)
        print(f"Loaded cache: {len(cache)} entries")
    else:
        cache = {}

    jobs = []
    for src_name, src_dir in SOURCES.items():
        if not src_dir.exists():
            continue
        for fp in sorted(src_dir.glob("task*.onnx")):
            tn = fp.stem
            key = f"{tn}:{src_name}"
            if key not in cache:
                jobs.append((tn, src_name, str(fp)))

    if jobs:
        print(f"Profiling {len(jobs)} models...")
        done = 0
        with ProcessPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(profile_one, j): j for j in jobs}
            for f in as_completed(futs):
                task, src, cost, mem, params, ok = f.result()
                cache[f"{task}:{src}"] = {"cost": cost, "mem": mem, "params": params, "ok": ok}
                done += 1
                if done % 50 == 0:
                    print(f"  {done}/{len(jobs)}")
                    with open(CACHE, "w") as f:
                        json.dump(cache, f)
        with open(CACHE, "w") as f:
            json.dump(cache, f)
        print(f"Profiled {len(jobs)} models, cache now {len(cache)}")

    best = {}
    for key, val in cache.items():
        if not val.get("ok", False):
            continue
        tn, src = key.rsplit(":", 1)
        if tn not in best or val["cost"] < best[tn]["cost"]:
            best[tn] = {**val, "src": src}

    total = 0
    for i in range(1, 401):
        tn = f"task{i:03d}"
        if tn in best:
            c = best[tn]["cost"]
            s = max(1.0, 25.0 - math.log(max(1.0, c)))
            total += s
    print(f"Real-scored total: {total:.2f} ({len(best)}/400)")

    src_counts = {}
    for v in best.values():
        src_counts[v["src"]] = src_counts.get(v["src"], 0) + 1
    for s, c in sorted(src_counts.items(), key=lambda x: -x[1]):
        print(f"  {s}: {c}")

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
            # identity fallback
            import onnx, onnx.helper, numpy as np
            X = np.zeros((1,10,30,30), dtype=np.float32)
            vi = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1,10,30,30])
            vo = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, None)
            n = onnx.helper.make_node("Identity", ["X"], ["Y"])
            g = onnx.helper.make_graph([n], "g", [vi], [vo])
            m = onnx.helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", 10)])
            m.ir_version = 10
            onnx.save(m, str(OUT / f"{tn}.onnx"))

    zp = BASE / "neurogolf" / "results" / "submission.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for fp in sorted(OUT.glob("task*.onnx")):
            z.write(fp, fp.name)
    print(f"Zip: {zp} ({zp.stat().st_size / 1024:.0f} KB)")

if __name__ == "__main__":
    main()
