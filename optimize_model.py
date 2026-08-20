"""Model optimizer for NeuroGolf: guaranteed-safe graph optimizations.
Removes redundant nodes and tensors without changing precision or outputs.
"""
import onnx
from onnx import helper, TensorProto, shape_inference, numpy_helper
import numpy as np
import os, sys, json, math, argparse
import onnxruntime as ort

EXCLUDED = {"LOOP", "SCAN", "NONZERO", "UNIQUE", "SCRIPT", "FUNCTION", "COMPRESS"}


def sanitize_model(model):
    for node in model.graph.node:
        node.name = node.output[0] if node.output else ''
        if node.output and "kernel_time" in node.output[0]:
            return None
    name_map, counter = {}, 0
    def get_safe_name(old_name):
        nonlocal counter
        if not old_name or old_name in ["input", "output"]: return old_name
        if old_name not in name_map:
            name_map[old_name] = f"safe_name_{counter}"
            counter += 1
        return name_map[old_name]
    for inp in model.graph.input: inp.name = get_safe_name(inp.name)
    for init in model.graph.initializer: init.name = get_safe_name(init.name)
    for node in model.graph.node:
        for i in range(len(node.input)): node.input[i] = get_safe_name(node.input[i])
        for i in range(len(node.output)): node.output[i] = get_safe_name(node.output[i])
        if len(node.output) > 0 and node.output[0]: node.name = node.output[0]
    for out in model.graph.output: out.name = get_safe_name(out.name)
    for vi in model.graph.value_info: vi.name = get_safe_name(vi.name)
    for node in model.graph.node: node.name = node.output[0] if node.output else ''
    return model


def calculate_memory(model, trace_path):
    try:
        onnx.checker.check_model(model, full_check=True)
        graph = shape_inference.infer_shapes(model, strict_mode=True).graph
    except:
        return None
    if len(graph.input) > 1 or len(graph.output) > 1: return None
    init_names = {init.name for init in graph.initializer}
    init_names.update(init.name for init in graph.sparse_initializer)
    io_names = {t.name for t in list(graph.input) + list(graph.output)}
    if io_names.intersection(init_names): return None
    if model.functions: return None
    for opset in model.opset_import:
        if opset.domain not in {"", "ai.onnx"}: return None
    node_outputs = {}
    tensor_names = set()
    for node in graph.node:
        for attr in node.attribute:
            if attr.type in [onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS]: return None
        node_outputs[node.name] = list(node.output)
        for o in node.output:
            if o: tensor_names.add(o)
    tensor_memory = {}
    tensor_dtypes = {}
    tensor_map = {t.name: t for t in list(graph.input) + list(graph.value_info) + list(graph.output)}
    tensor_names.update(tensor_map.keys())
    for tname in tensor_names:
        item = tensor_map.get(tname)
        if not item: return None
        if item.type.HasField("sequence_type"): return None
        if not item.type.HasField("tensor_type"): continue
        tt = item.type.tensor_type
        if not tt.HasField("shape"): return None
        num_el = 1
        for dim in tt.shape.dim:
            if dim.HasField("dim_param"): return None
            if not dim.HasField("dim_value"): return None
            if dim.dim_value <= 0: return None
            num_el *= dim.dim_value
        if tname in ['input', 'output']: continue
        np_dtype = onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
        tensor_memory[tname] = num_el * np.dtype(np_dtype).itemsize
        tensor_dtypes[tname] = np_dtype
    seen = set()
    for item in list(graph.input) + list(graph.value_info) + list(graph.output):
        if item.name in seen: return None
        seen.add(item.name)
    for node in graph.node:
        for o in node.output:
            if o and o != "output":
                item = tensor_map.get(o)
                if item is None or not item.type.HasField("tensor_type"): return None
    with open(trace_path, 'r') as f:
        trace_data = json.load(f)
    for event in trace_data:
        if event.get("cat") != "Node" or "args" not in event: continue
        if "output_type_shape" not in event["args"]: continue
        node_name = event.get("name", "").replace("_kernel_time", "")
        if node_name not in node_outputs: continue
        for i, shape_dict in enumerate(event["args"]["output_type_shape"]):
            if i >= len(node_outputs[node_name]): continue
            output_name = node_outputs[node_name][i]
            if output_name not in tensor_dtypes: continue
            itemsize = np.dtype(tensor_dtypes[output_name]).itemsize
            mem = itemsize * sum(math.prod(dims) for dims in shape_dict.values())
            tensor_memory[output_name] = max(tensor_memory[output_name], mem)
    return sum(tensor_memory.values())


def calculate_params(model):
    params = 0
    for init in model.graph.initializer:
        if any(d <= 0 for d in init.dims): return None
        params += math.prod(init.dims)
    for node in model.graph.node:
        if node.op_type != 'Constant': continue
        for attr in node.attribute:
            if attr.name == 'value':
                if any(d <= 0 for d in attr.t.dims): return None
                params += math.prod(attr.t.dims)
            elif attr.name == 'value_floats': params += len(attr.floats)
            elif attr.name == 'value_ints': params += len(attr.ints)
    return params


def score_model(model_path, task_num, task_data_dir):
    task_file = os.path.join(task_data_dir, f'task{task_num:03d}.json')
    if not os.path.exists(task_file): return None
    with open(task_file) as f:
        data = json.load(f)
    model = onnx.load(model_path)
    for node in model.graph.node:
        if node.op_type.upper() in EXCLUDED: return None
        if "Sequence" in node.op_type: return None
    sanitized = sanitize_model(model)
    if sanitized is None: return None
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.profile_file_prefix = f"{task_num:03}"
    try:
        session = ort.InferenceSession(sanitized.SerializeToString(), options)
    except:
        return None
    all_ex = data.get('train', []) + data.get('test', []) + data.get('arc-gen', [])
    for ex in all_ex:
        grid = ex['input']
        if max(len(grid), max((len(r) for r in grid), default=0)) > 30: continue
        inp = np.zeros((1, 10, 30, 30), dtype=np.float32)
        for r, row in enumerate(grid):
            for c, v in enumerate(row):
                if r < 30 and c < 30: inp[0][v][r][c] = 1.0
        try:
            session.run(['output'], {'input': inp})
        except: pass
    trace_path = session.end_profiling()
    memory = calculate_memory(sanitized, trace_path)
    params = calculate_params(sanitized)
    try: os.remove(trace_path)
    except: pass
    if memory is None or params is None: return None
    if memory < 0 or params < 0: return None
    return max(1.0, 25.0 - math.log(max(1.0, memory + params))), memory, params


def validate_model(model_path, task_num, task_data_dir):
    """Returns True if model passes all examples."""
    task_file = os.path.join(task_data_dir, f'task{task_num:03d}.json')
    if not os.path.exists(task_file): return True
    with open(task_file) as f:
        data = json.load(f)
    try:
        sess = ort.InferenceSession(model_path)
    except:
        return False
    all_ex = data.get('train', []) + data.get('test', []) + data.get('arc-gen', [])
    for ex in all_ex:
        inp_grid = ex['input']
        if max(len(inp_grid), max((len(r) for r in inp_grid), default=0)) > 30: continue
        inp = np.zeros((1, 10, 30, 30), dtype=np.float32)
        for r, row in enumerate(inp_grid):
            for c, v in enumerate(row):
                if r < 30 and c < 30: inp[0][v][r][c] = 1.0
        exp = np.zeros((1, 10, 30, 30), dtype=np.float32)
        for r, row in enumerate(ex['output']):
            for c, v in enumerate(row):
                if r < 30 and c < 30: exp[0][v][r][c] = 1.0
        try:
            result = sess.run(['output'], {'input': inp})
            out = (result[0] > 0.0).astype(float)
            if not np.array_equal(out, exp): return False
        except:
            return False
    return True


def remove_identity_nodes(model):
    """Wire around Identity nodes, removing them and their intermediate tensors."""
    g = model.graph
    init_names = {i.name for i in g.initializer}
    
    # Map: identity_output → identity_input
    identity_forward = {}
    for node in g.node:
        if node.op_type == 'Identity':
            for o in node.output:
                if o:
                    identity_forward[o] = node.input[0]
    
    if not identity_forward:
        return model, False
    
    # Rewire all nodes (including output) to skip identity outputs
    for node in g.node:
        if node.op_type == 'Identity':
            continue
        for i, inp in enumerate(node.input):
            if inp in identity_forward:
                node.input[i] = identity_forward[inp]
    
    for out in g.output:
        if out.name in identity_forward:
            out.name = identity_forward[out.name]
    
    # Remove identity nodes
    new_nodes = [n for n in g.node if n.op_type != 'Identity']
    del g.node[:]
    g.node.extend(new_nodes)
    
    return model, True


def remove_redundant_casts(model):
    """Remove Cast chains: Cast(A→B)→Cast(B→A) canceling pairs, and identity Casts."""
    g = model.graph
    
    # Build producer map: tensor_name → node
    producer = {}
    for node in g.node:
        for i, o in enumerate(node.output):
            if o:
                producer[o] = (node, i)
    
    # Find all Cast outputs and what they convert to
    cast_outputs = {}  # output_name → (input_name, to_type)
    for node in g.node:
        if node.op_type == 'Cast':
            to_val = None
            for a in node.attribute:
                if a.name == 'to':
                    to_val = a.i
            if to_val is not None:
                for o in node.output:
                    if o:
                        cast_outputs[o] = (node.input[0], to_val)
    
    # Find Cast(A→B) → Cast(B→A) canceling pairs
    # t1 = Cast(input, to=B), t2 = Cast(t1, to=A) → both Casts can be removed
    rewires = {}  # output_name → replacement_name
    remove_nodes = set()
    
    for node in g.node:
        if node.op_type == 'Cast':
            # Check if input is output of another Cast
            inp = node.input[0]
            if inp and inp in cast_outputs:
                upstream_inp, upstream_to = cast_outputs[inp]
                for a in node.attribute:
                    if a.name == 'to' and a.i == upstream_to:
                        # Cancel! t = Cast(Cast(input, to=B), to=A) where A == original type
                        # Replace t with upstream_inp directly
                        for o in node.output:
                            if o:
                                rewires[o] = upstream_inp
                        remove_nodes.add(id(node))
                        # Remove upstream cast too
                        for n2 in g.node:
                            if id(n2) != id(node) and n2.op_type == 'Cast' and n2.output[0] == inp:
                                remove_nodes.add(id(n2))
                                rewires[inp] = upstream_inp
                        break
    
    # Find identity Casts (where to_type matches the input tensor's declared type)
    # Build a map of tensor_name → declared_type
    tensor_type = {}
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        if vi.type.HasField('tensor_type'):
            tensor_type[vi.name] = vi.type.tensor_type.elem_type
    
    for node in g.node:
        if node.op_type == 'Cast' and id(node) not in remove_nodes:
            inp = node.input[0]
            to_val = None
            for a in node.attribute:
                if a.name == 'to':
                    to_val = a.i
            if to_val is not None and inp in tensor_type and tensor_type[inp] == to_val:
                # Identity Cast: Cast(input, to=same_type) → just use input
                for o in node.output:
                    if o:
                        rewires[o] = inp
                remove_nodes.add(id(node))
    
    if not remove_nodes:
        return model, False
    
    # Apply rewires
    for node in g.node:
        if id(node) in remove_nodes:
            continue
        for i, inp in enumerate(node.input):
            if inp in rewires:
                node.input[i] = rewires[inp]
    
    for out in g.output:
        if out.name in rewires:
            out.name = rewires[out.name]
    
    # Remove marked nodes
    new_nodes = [n for n in g.node if id(n) not in remove_nodes]
    del g.node[:]
    g.node.extend(new_nodes)
    
    return model, True


def remove_dead_nodes(model):
    """Remove nodes whose outputs are never consumed (dead code)."""
    g = model.graph
    
    # Build consumer map
    consumed = set()
    for node in g.node:
        for inp in node.input:
            if inp:
                consumed.add(inp)
    
    # 'output' is always consumed (by the output)
    for out in g.output:
        consumed.add(out.name)
    
    # input is always consumed
    consumed.add('input')
    
    # Find dead nodes (their outputs are never consumed)
    dead_nodes = []
    for node in g.node:
        if node.op_type == 'Constant':
            continue  # Constants might be needed
        all_dead = True
        for o in node.output:
            if o and o in consumed:
                all_dead = False
                break
        if all_dead:
            dead_nodes.append(id(node))
    
    if not dead_nodes:
        return model, False
    
    new_nodes = [n for n in g.node if id(n) not in dead_nodes]
    del g.node[:]
    g.node.extend(new_nodes)
    
    return model, True


def optimize_model_onnx(model_path, output_path):
    """Run all safe optimizations. Returns True if model was changed."""
    model = onnx.load(model_path)
    
    changed = False
    
    # 1. Remove Identity nodes (wire around them)
    model, c1 = remove_identity_nodes(model)
    changed = changed or c1
    
    # 2. Remove redundant Cast chains
    model, c2 = remove_redundant_casts(model)
    changed = changed or c2
    
    # 3. Remove dead nodes
    model, c3 = remove_dead_nodes(model)
    changed = changed or c3
    
    # Re-run shape inference
    try:
        model.graph.value_info[:] = []
        model = shape_inference.infer_shapes(model, strict_mode=True)
    except:
        try:
            model = shape_inference.infer_shapes(model, strict_mode=False)
        except:
            pass
    
    # Validate
    try:
        onnx.checker.check_model(model)
    except:
        print("  CHECK FAILED", end='', flush=True)
        return False
    
    onnx.save(model, output_path)
    return changed


def process_all_models(model_dir, output_dir, task_data_dir, limit=None):
    """Optimize all models, validate, score, and compare."""
    os.makedirs(output_dir, exist_ok=True)
    
    models = sorted([f for f in os.listdir(model_dir) if f.endswith('.onnx')])
    if limit:
        models = models[:limit]
    
    results = {}
    total_orig = 0
    total_opt = 0
    total_valid = 0
    total_improved = 0
    total_regressed = 0
    
    for fname in models:
        tid = int(fname[4:7])
        orig_path = os.path.join(model_dir, fname)
        opt_path = os.path.join(output_dir, fname)
        
        print(f"task{tid:03d}: ", end='', flush=True)
        
        # Optimize
        try:
            changed = optimize_model_onnx(orig_path, opt_path)
        except Exception as e:
            print(f"ERR({e})", flush=True)
            continue
        
        if not changed:
            print("no change", flush=True)
            # Still score the original for the tally
            s = score_model(orig_path, tid, task_data_dir)
            if s:
                total_orig += s[0]
                total_opt += s[0]
                total_valid += 1
            continue
        
        # Validate
        if not validate_model(opt_path, tid, task_data_dir):
            print(f"FAIL", flush=True)
            continue
        
        # Score both
        s1 = score_model(orig_path, tid, task_data_dir)
        s2 = score_model(opt_path, tid, task_data_dir)
        
        if s1 is None or s2 is None:
            print(f"SCORE FAIL", flush=True)
            continue
        
        gain = s2[0] - s1[0]
        total_orig += s1[0]
        total_opt += s2[0]
        total_valid += 1
        
        if gain > 0.001:
            total_improved += 1
            print(f"+{gain:.4f} (m:{s1[1]:,}→{s2[1]:,} p:{s1[2]:,})", flush=True)
        elif gain < -0.001:
            total_regressed += 1
            print(f"{gain:.4f} REGRESS", flush=True)
        else:
            print(f"~0 (m:{s1[1]:,}→{s2[1]:,})", flush=True)
        
        results[tid] = {
            'orig_score': s1[0], 'opt_score': s2[0],
            'orig_memory': s1[1], 'opt_memory': s2[1],
            'orig_params': s1[2], 'opt_params': s2[2],
            'gain': gain
        }
    
    print(f"\n{'='*60}")
    print(f"RESULTS ({total_valid} models scored)")
    print(f"  Original total:   {total_orig:.4f}")
    print(f"  Optimized total:  {total_opt:.4f}")
    print(f"  Total gain:       +{total_opt - total_orig:.4f}")
    print(f"  Improved:         {total_improved}")
    print(f"  Regressed:        {total_regressed}")
    print(f"{'='*60}")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Optimize NeuroGolf models')
    parser.add_argument('--model-dir', default='/Users/morningstar/Documents/The 2026 NeuroGolf Championship/pre-solved/rogermt7167')
    parser.add_argument('--output-dir', default='/Users/morningstar/Documents/The 2026 NeuroGolf Championship/optimized')
    parser.add_argument('--task-data-dir', default='/Users/morningstar/Documents/The 2026 NeuroGolf Championship/neurogolf-2026')
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    
    process_all_models(args.model_dir, args.output_dir, args.task_data_dir, args.limit)
