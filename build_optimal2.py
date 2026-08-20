#!/usr/bin/env python3
"""Build optimal submission: pick lowest-cost model per task from ALL sources.
Uses cache for known costs, falls back to file-size estimation for missing tasks."""
import json, os, shutil, glob, zipfile, numpy as np, onnx

CACHE = 'scores_cache.json'
OUT_DIR = 'neurogolf/results/submission'
ZIP_PATH = 'neurogolf/results/submission.zip'

SOURCES = {
    'massimiliano': 'pre-solved/massimiliano/submission',
    'thisray': 'pre-solved/thisray/submission',
    'octaviograu': 'pre-solved/octaviograu/submission',
}

with open(CACHE) as f:
    cache = json.load(f)

for f in glob.glob(os.path.join(OUT_DIR, 'task*.onnx')):
    os.remove(f)

picked = {}
missing = []

for task_num in range(1, 401):
    task = f'task{task_num:03d}'
    sources = cache.get(task, {})
    
    # Find lowest-cost passing source from cache
    best_src = None
    best_cost = float('inf')
    best_score = 0
    
    for src, entry in sources.items():
        if src not in SOURCES:
            continue
        if 'cost' in entry and entry['cost'] < best_cost:
            best_cost = entry['cost']
            best_src = src
            best_score = entry['score']
    
    if best_src is not None:
        src_path = os.path.join(SOURCES[best_src], f'{task}.onnx')
        dst_path = os.path.join(OUT_DIR, f'{task}.onnx')
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            picked[task] = (best_src, best_cost, best_score)
            continue
    
    # Fallback: try all source files, estimate cost from file size
    best_src = None
    best_cost = float('inf')
    for src, src_dir in SOURCES.items():
        fp = os.path.join(src_dir, f'{task}.onnx')
        if not os.path.exists(fp):
            continue
        try:
            model = onnx.load(fp)
            params = sum(np.prod(init.dims) for init in model.graph.initializer)
            mem = os.path.getsize(fp) * 2
            cost = params + mem
            score = max(1.0, 25.0 - np.log(max(1.0, cost)))
            if cost < best_cost:
                best_cost = cost
                best_src = src
                best_score = score
        except:
            continue
    
    if best_src is not None:
        src_path = os.path.join(SOURCES[best_src], f'{task}.onnx')
        dst_path = os.path.join(OUT_DIR, f'{task}.onnx')
        shutil.copy2(src_path, dst_path)
        picked[task] = (best_src, best_cost, best_score)
    else:
        missing.append(task)

total_score = sum(s for _, _, s in picked.values())
print(f'Picked {len(picked)}/400 models')
print(f'Missing: {len(missing)} tasks')
print(f'Estimated total score: {total_score:.1f}')

from collections import Counter
src_counts = Counter(src for src, _, _ in picked.values())
print(f'\nSource distribution:')
for src, count in src_counts.most_common():
    print(f'  {src}: {count}')

# Build zip
os.makedirs(os.path.dirname(ZIP_PATH), exist_ok=True)
with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as zf:
    for task in sorted(picked.keys()):
        path = os.path.join(OUT_DIR, f'{task}.onnx')
        zf.write(path, f'{task}.onnx')

zip_size = os.path.getsize(ZIP_PATH)
print(f'\nSubmission zip: {zip_size/1024/1024:.2f} MB')

if missing:
    print(f'\nMissing tasks: {missing}')
