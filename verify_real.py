#!/usr/bin/env python3
"""Real correctness verification: run each model on actual task data, not zeros."""
import sys, os, json, time, traceback
import numpy as np
import onnxruntime
import onnx

# Override the Kaggle-specific path in neurogolf_utils
sys.path.insert(0, 'neurogolf-2026')
import neurogolf_utils.neurogolf_utils as ngu
ngu._NEUROGOLF_DIR = os.path.join(os.getcwd(), 'neurogolf-2026') + '/'

from neurogolf_utils.neurogolf_utils import (
    convert_to_numpy, run_network, sanitize_model
)

CHANNELS, HEIGHT, WIDTH = 10, 30, 30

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

def verify_model(model_path, examples):
    """Verify model on ALL task examples (train+test+arc-gen). Returns (right, wrong)."""
    try:
        model = onnx.load(model_path)
        sanitized = sanitize_model(model)
        if sanitized is None:
            return -1, -1

        opts = onnxruntime.SessionOptions()
        opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = onnxruntime.InferenceSession(sanitized.SerializeToString(), opts)

        # Check ALL examples: train + test + arc-gen
        all_examples = examples.get('train', []) + examples.get('test', []) + examples.get('arc-gen', [])
        right, wrong = 0, 0
        for ex in all_examples:
            benchmark = convert_to_numpy(ex)
            if not benchmark:
                continue
            try:
                user_output = run_network(sess, benchmark["input"])
                if np.array_equal(user_output, benchmark["output"]):
                    right += 1
                else:
                    wrong += 1
            except Exception:
                wrong += 1

        return right, wrong
    except Exception as e:
        return -1, -1

def load_task(task_num):
    """Load task JSON directly."""
    fpath = f'neurogolf-2026/task{task_num:03d}.json'
    if not os.path.exists(fpath):
        return None
    with open(fpath) as f:
        return json.load(f)

def main():
    cache = {}
    total = 400 * len(SOURCES)
    done = 0
    t0 = time.time()

    # Preload all task data
    print("Loading task data...", flush=True)
    task_data = {}
    for i in range(1, 401):
        try:
            task_data[i] = load_task(i)
        except:
            pass
    print(f"Loaded {len(task_data)} tasks", flush=True)

    for source_name, source_dir in SOURCES.items():
        if not os.path.exists(source_dir):
            print(f"\n=== {source_name}: SKIP (dir not found) ===", flush=True)
            continue

        print(f'\n=== {source_name} ===', flush=True)
        source_correct = 0
        source_total = 0
        source_wrong_tasks = []

        for i in range(1, 401):
            task = f'task{i:03d}'
            model_path = os.path.join(source_dir, f'{task}.onnx')
            if not os.path.exists(model_path):
                done += 1
                continue

            if i not in task_data:
                done += 1
                continue

            right, wrong = verify_model(model_path, task_data[i])
            is_correct = (wrong == 0 and right > 0)
            cache[f'{task}:{source_name}'] = is_correct

            if is_correct:
                source_correct += 1
            else:
                if wrong > 0:
                    source_wrong_tasks.append(task)
                else:
                    source_wrong_tasks.append(f'{task}(error)')
            source_total += 1

            done += 1
            if done % 50 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                eta = (total - done) / rate if rate > 0 else 0
                print(f'  [{done}/{total}] {elapsed:.0f}s elapsed, {eta:.0f}s remaining, {source_correct}/{source_total} correct so far', flush=True)

        print(f'  {source_name}: {source_correct}/{source_total} correct')
        if source_wrong_tasks:
            print(f'  Wrong: {", ".join(source_wrong_tasks[:20])}')

    # Save correctness cache
    with open('correctness_real.json', 'w') as f:
        json.dump(cache, f)
    print(f'\nSaved correctness_real.json ({len(cache)} entries)')

    # Summary
    for source_name in SOURCES:
        correct = sum(1 for k, v in cache.items() if k.endswith(f':{source_name}') and v)
        total_s = sum(1 for k in cache if k.endswith(f':{source_name}'))
        print(f'{source_name}: {correct}/{total_s} correct')

if __name__ == '__main__':
    main()
