import json, os, sys
from collections import Counter

data_dir = '/Users/morningstar/Documents/The 2026 NeuroGolf Championship/neurogolf-2026'
results = {}

for i in range(1, 401):
    fn = os.path.join(data_dir, f'task{i:03d}.json')
    if not os.path.exists(fn):
        continue
    with open(fn) as f:
        d = json.load(f)

    train = d.get('train', [])
    test = d.get('test', [])
    arc_gen = d.get('arc-gen', d.get('arc_gen', []))

    task_info = {
        'num_train': len(train),
        'num_test': len(test),
        'num_arc_gen': len(arc_gen),
        'examples': []
    }

    for j, ex in enumerate(train + test):
        inp = ex['input']
        out = ex['output']
        h_in, w_in = len(inp), len(inp[0])
        h_out, w_out = len(out), len(out[0])

        total_cells = 0
        changed_cells = 0
        for r in range(min(h_in, h_out)):
            for c in range(min(w_in, w_out)):
                total_cells += 1
                if inp[r][c] != out[r][c]:
                    changed_cells += 1

        pct_changed = changed_cells / max(total_cells, 1) * 100

        is_colormap = False
        if h_in == h_out and w_in == w_out:
            color_map = {}
            is_colormap = True
            for r in range(h_in):
                for c in range(w_in):
                    if inp[r][c] != out[r][c]:
                        if inp[r][c] not in color_map:
                            color_map[inp[r][c]] = out[r][c]
                        elif color_map[inp[r][c]] != out[r][c]:
                            is_colormap = False
                            break
                if not is_colormap:
                    break

        is_flip_h = False
        is_flip_v = False
        if h_in == h_out and w_in == w_out:
            is_flip_h = all(inp[r][c] == out[r][w_in-1-c] for r in range(h_in) for c in range(w_in))
            is_flip_v = all(inp[r][c] == out[h_in-1-r][c] for r in range(h_in) for c in range(w_in))

        is_transpose = False
        if h_in == w_out and w_in == h_out:
            is_transpose = all(inp[r][c] == out[c][r] for r in range(h_in) for c in range(w_in))

        is_rot90 = is_rot180 = is_rot270 = False
        if h_in == w_out and w_in == h_out:
            is_rot90 = all(inp[r][c] == out[c][w_in-1-r] for r in range(h_in) for c in range(w_in))
        if h_in == h_out and w_in == w_out:
            is_rot180 = all(inp[r][c] == out[h_in-1-r][w_in-1-c] for r in range(h_in) for c in range(w_in))
        if h_in == w_out and w_in == h_out:
            is_rot270 = all(inp[r][c] == out[h_in-1-c][r] for r in range(h_in) for c in range(w_in))

        size_ratio = (h_out * w_out) / max(h_in * w_in, 1)

        task_info['examples'].append({
            'type': 'train' if j < len(train) else 'test',
            'in_size': f'{h_in}x{w_in}',
            'out_size': f'{h_out}x{w_out}',
            'pct_changed': round(pct_changed, 1),
            'size_ratio': round(size_ratio, 2),
            'is_colormap': is_colormap,
            'is_flip_h': is_flip_h,
            'is_flip_v': is_flip_v,
            'is_transpose': is_transpose,
            'is_rot90': is_rot90,
            'is_rot180': is_rot180,
            'is_rot270': is_rot270,
            'unique_colors_in': len(set(c for row in inp for c in row)),
            'unique_colors_out': len(set(c for row in out for c in row)),
        })

    all_same_size = all(ex['in_size'] == ex['out_size'] for ex in task_info['examples'])
    all_colormap = all(ex['is_colormap'] for ex in task_info['examples'])
    any_flip_h = any(ex['is_flip_h'] for ex in task_info['examples'])
    any_flip_v = any(ex['is_flip_v'] for ex in task_info['examples'])
    any_transpose = any(ex['is_transpose'] for ex in task_info['examples'])
    any_rot = any(ex['is_rot90'] or ex['is_rot180'] or ex['is_rot270'] for ex in task_info['examples'])
    all_zero_change = all(ex['pct_changed'] == 0 for ex in task_info['examples'])

    if all_zero_change:
        classification = 'identity'
    elif all_colormap:
        classification = 'colormap'
    elif any_flip_h and all_same_size:
        classification = 'flip_h'
    elif any_flip_v and all_same_size:
        classification = 'flip_v'
    elif any_transpose:
        classification = 'transpose'
    elif any_rot:
        classification = 'rotation'
    elif all_same_size:
        avg_change = sum(ex['pct_changed'] for ex in task_info['examples']) / len(task_info['examples'])
        if avg_change < 20:
            classification = 'same_size_spatial'
        else:
            classification = 'same_size_complex'
    else:
        ratios = [ex['size_ratio'] for ex in task_info['examples']]
        if all(r > 1 for r in ratios):
            classification = 'upscale'
        elif all(r < 1 for r in ratios):
            classification = 'downscale'
        else:
            classification = 'mixed_size'

    task_info['classification'] = classification
    task_info['avg_pct_changed'] = round(
        sum(ex['pct_changed'] for ex in task_info['examples']) / len(task_info['examples']), 1
    ) if task_info['examples'] else 0
    results[f'task{i:03d}'] = task_info

class_counts = Counter(v['classification'] for v in results.values())
print("Classification summary:")
for cls, count in class_counts.most_common():
    print(f"  {cls}: {count}")

out_path = '/Users/morningstar/Documents/The 2026 NeuroGolf Championship/task_classification.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nTotal tasks classified: {len(results)}")
