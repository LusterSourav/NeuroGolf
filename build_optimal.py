#!/usr/bin/env python3
"""Build optimal submission by picking lowest-cost model per task from pre-solved sources only."""
import json, os, shutil, glob, zipfile

CACHE = 'scores_cache.json'
OUT_DIR = 'neurogolf/results/submission'
ZIP_PATH = 'neurogolf/results/submission.zip'

# Only use pre-solved sources (not solve.py which pointed to the old submission)
SOURCES = {
    'afr1ste': 'pre-solved/afr1ste/submission',
    'biohack44': 'pre-solved/biohack44/submission',
    'konbu17': 'pre-solved/konbu17/submission',
    'massimiliano': 'pre-solved/massimiliano/submission',
    'needless090': 'pre-solved/needless090/submission',
    'octaviograu': 'pre-solved/octaviograu/submission',
    'thisray': 'pre-solved/thisray/submission',
}

with open(CACHE) as f:
    cache = json.load(f)

# Clear output dir
for f in glob.glob(os.path.join(OUT_DIR, 'task*.onnx')):
    os.remove(f)

picked = {}
missing = []

for task in sorted(cache.keys()):
    sources = cache[task]
    
    # Find lowest-cost passing source from pre-solved only
    best_src = None
    best_cost = float('inf')
    best_score = 0
    
    for src, entry in sources.items():
        if src == 'solve.py':
            continue  # Skip - those files are gone
        if src not in SOURCES:
            continue
        if 'cost' in entry and entry['cost'] < best_cost:
            best_cost = entry['cost']
            best_src = src
            best_score = entry['score']
    
    if best_src is None:
        missing.append(task)
        continue
    
    # Copy model
    src_path = os.path.join(SOURCES[best_src], f'{task}.onnx')
    dst_path = os.path.join(OUT_DIR, f'{task}.onnx')
    
    if os.path.exists(src_path):
        shutil.copy2(src_path, dst_path)
        picked[task] = (best_src, best_cost, best_score)
    else:
        missing.append(task)

# Summary
total_score = sum(s for _, _, s in picked.values())
print(f'Picked {len(picked)}/400 models')
print(f'Missing: {len(missing)} tasks')
print(f'Estimated total score (best possible): {total_score:.1f}')

# Source distribution
from collections import Counter
src_counts = Counter(src for src, _, _ in picked.values())
print(f'\nSource distribution:')
for src, count in src_counts.most_common():
    print(f'  {src}: {count}')

# Build zip
with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as zf:
    for task in sorted(picked.keys()):
        path = os.path.join(OUT_DIR, f'{task}.onnx')
        zf.write(path, f'{task}.onnx')

zip_size = os.path.getsize(ZIP_PATH)
print(f'\nSubmission zip: {zip_size/1024/1024:.2f} MB')

if missing:
    print(f'\nMissing tasks: {missing}')
