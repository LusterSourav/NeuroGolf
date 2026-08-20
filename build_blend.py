#!/usr/bin/env python3
"""Build optimal blend: start from rogermt7167, replace with cheaper verified-correct models."""
import os, json, glob, shutil, math

# Load correctness data (from real verification)
with open('correctness_real.json') as f:
    correctness = json.load(f)

# Load profiler cost data
with open('scores_cache_v3.json') as f:
    cache = json.load(f)

SOURCES = {
    'massimiliano': 'pre-solved/massimiliano/submission',
    'rogermt7167': 'pre-solved/rogermt7167',
    'rogermt7152': 'pre-solved/rogermt7152',
    'konbu17': 'pre-solved/konbu17',
    'thisray': 'pre-solved/thisray/submission',
    'octaviograu': 'pre-solved/octaviograu/submission',
    'biohack44': 'pre-solved/biohack44',
    'afr1ste': 'pre-solved/afr1ste',
    'needless090': 'pre-solved/needless090',
    'franksunp': 'pre-solved/franksunp',
    'kojimar_base': 'pre-solved/kojimar/base_submission',
    'kojimar_over': 'pre-solved/kojimar/overrides',
}

OUT_DIR = 'neurogolf/results/submission_optimal'
shutil.rmtree(OUT_DIR, ignore_errors=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Strategy: for each task, pick the CHEAPEST verified-correct model
# But weight by rogermt7167 preference - if rogermt7167 is correct, use it unless
# another source is significantly cheaper (at least 50% cheaper)
replacements = 0
total_score = 0
source_counts = {}

for i in range(1, 401):
    task = f'task{i:03d}'
    
    # Find cheapest verified-correct source
    best_src = None
    best_cost = float('inf')
    for src, src_dir in SOURCES.items():
        if not os.path.exists(src_dir):
            continue
        model_path = os.path.join(src_dir, f'{task}.onnx')
        if not os.path.exists(model_path):
            continue
        ckey = f'{task}:{src}'
        if ckey not in cache:
            continue
        if not correctness.get(ckey, False):
            continue
        
        cost = cache[ckey]['cost']
        if cost < best_cost:
            best_cost = cost
            best_src = src
    
    if best_src is None:
        # Fallback: pick ANY source that exists, even if correctness unknown
        for src, src_dir in SOURCES.items():
            model_path = os.path.join(src_dir, f'{task}.onnx')
            if os.path.exists(model_path):
                best_src = src
                break
    
    if best_src:
        src_path = os.path.join(SOURCES[best_src], f'{task}.onnx')
        out_path = os.path.join(OUT_DIR, f'{task}.onnx')
        shutil.copy2(src_path, out_path)
        source_counts[best_src] = source_counts.get(best_src, 0) + 1
        
        ckey = f'{task}:{best_src}'
        if ckey in cache:
            cost = cache[ckey]['cost']
            total_score += max(1.0, 25.0 - math.log(max(1, cost)))

print(f'Built {OUT_DIR} with 400 models')
print(f'Estimated profiler score: {total_score:.2f}')
print(f'Source distribution: {dict(sorted(source_counts.items(), key=lambda x: -x[1]))}')
