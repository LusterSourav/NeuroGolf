#!/usr/bin/env python3
"""Profile every model from every source and record scores."""
import onnxruntime as ort
import onnx, json, os, sys, glob, math, time
sys.path.insert(0, 'neurogolf-2026')
from neurogolf_utils.neurogolf_utils import sanitize_model, calculate_params, calculate_memory

INPUT_DATA = { 'input': __import__('numpy').zeros((1, 10, 30, 30), dtype='float32') }

SOURCES = {
    'solve.py': 'neurogolf/results/submission',
    'afr1ste': 'pre-solved/afr1ste/submission',
    'biohack44': 'pre-solved/biohack44/submission',
    'konbu17': 'pre-solved/konbu17/submission',
    'massimiliano': 'pre-solved/massimiliano/submission',
    'needless090': 'pre-solved/needless090/submission',
    'octaviograu': 'pre-solved/octaviograu/submission',
    'thisray': 'pre-solved/thisray/submission',
}

def score_model(path, task):
    """Return (params, memory, cost, score, error) for a single model."""
    try:
        model = onnx.load(path)
        sanitized = sanitize_model(model)
        
        opts = ort.SessionOptions()
        opts.enable_profiling = True
        opts.profile_file_prefix = f'/tmp/profile_{task}'
        
        sess = ort.InferenceSession(path, opts)
        sess.run(None, INPUT_DATA)
        prof_file = sess.end_profiling()
        
        params = calculate_params(sanitized)
        memory = calculate_memory(sanitized, prof_file)
        
        if memory is None or params is None:
            return None, None, None, None, 'score_network returned None'
        
        cost = memory + params
        score = max(1.0, 25.0 - math.log(max(1.0, cost)))
        return params, memory, cost, score, None
    except Exception as e:
        return None, None, None, None, str(e)[:100]

def main():
    cache = {}
    total = sum(len(glob.glob(os.path.join(d, 'task*.onnx'))) for d in SOURCES.values())
    done = 0
    t0 = time.time()
    
    for source_name, source_dir in SOURCES.items():
        models = sorted(glob.glob(os.path.join(source_dir, 'task*.onnx')))
        print(f'\n=== {source_name}: {len(models)} models ===', flush=True)
        
        for path in models:
            task = os.path.basename(path).replace('.onnx', '')
            if task not in cache:
                cache[task] = {}
            
            params, memory, cost, score, error = score_model(path, task)
            
            entry = {'source': source_name, 'file_size': os.path.getsize(path)}
            if error:
                entry['error'] = error
            else:
                entry['params'] = params
                entry['memory'] = memory
                entry['cost'] = cost
                entry['score'] = score
            
            cache[task][source_name] = entry
            done += 1
            
            if done % 20 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed
                eta = (total - done) / rate
                print(f'  [{done}/{total}] {elapsed:.0f}s elapsed, {eta:.0f}s remaining', flush=True)
    
    # Save cache
    out_path = 'scores_cache.json'
    with open(out_path, 'w') as f:
        json.dump(cache, f, indent=2)
    
    elapsed = time.time() - t0
    print(f'\nDone in {elapsed:.0f}s. Saved {out_path}')
    
    # Summary
    best_per_task = {}
    for task, sources in cache.items():
        best_score = 0
        best_source = None
        for src, entry in sources.items():
            if 'score' in entry and entry['score'] > best_score:
                best_score = entry['score']
                best_source = src
        best_per_task[task] = (best_source, best_score)
    
    total_best = sum(s for _, s in best_per_task.values())
    print(f'\nBest possible score (picking lowest cost per task): {total_best:.1f}')
    
    # How many tasks have a source scoring > 20?
    high = sum(1 for _, s in best_per_task.values() if s >= 20)
    print(f'Tasks with score >= 20: {high}/400')

if __name__ == '__main__':
    main()
