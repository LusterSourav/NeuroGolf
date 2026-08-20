#!/usr/bin/env python3
"""Build optimal submission: pick lowest-cost model per task from ALL sources."""
import json, os, shutil, glob, zipfile, numpy as np, onnx
from collections import Counter

OUT_DIR = 'neurogolf/results/submission'
ZIP_PATH = 'neurogolf/results/submission.zip'

SOURCES = {
    'massimiliano': 'pre-solved/massimiliano',
    'thisray': 'pre-solved/thisray',
    'octaviograu': 'pre-solved/octaviograu',
    'konbu17': 'pre-solved/konbu17',
    'biohack44': 'pre-solved/biohack44',
    'afr1ste': 'pre-solved/afr1ste',
    'needless090': 'pre-solved/needless090',
}

for f in glob.glob(os.path.join(OUT_DIR, 'task*.onnx')):
    os.remove(f)

picked = {}
missing = []

for task_num in range(1, 401):
    task = f'task{task_num:03d}'
    best_src = None
    best_cost = float('inf')
    best_score = 0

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
print(f'Average per task: {total_score/400:.2f}')

src_counts = Counter(src for src, _, _ in picked.values())
print(f'\nSource distribution:')
for src, count in src_counts.most_common():
    print(f'  {src}: {count}')

# Cost distribution
costs = [c for _, c, _ in picked.values()]
costs.sort()
print(f'\nCost stats:')
print(f'  Min: {costs[0]}, Max: {costs[-1]}')
print(f'  Median: {costs[len(costs)//2]}')
print(f'  Mean: {np.mean(costs):.0f}')
print(f'  Tasks with cost < 100: {sum(1 for c in costs if c < 100)}')
print(f'  Tasks with cost < 500: {sum(1 for c in costs if c < 500)}')
print(f'  Tasks with cost < 1000: {sum(1 for c in costs if c < 1000)}')

# Build zip
os.makedirs(os.path.dirname(ZIP_PATH), exist_ok=True)
with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as zf:
    for task in sorted(picked.keys()):
        path = os.path.join(OUT_DIR, f'{task}.onnx')
        zf.write(path, f'{task}.onnx')

zip_size = os.path.getsize(ZIP_PATH)
print(f'\nSubmission zip: {zip_size/1024/1024:.2f} MB')
