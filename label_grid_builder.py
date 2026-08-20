"""Label-grid ONNX model builder — ArgMax → ops on [1,30,30] → OneHot.

Usage:
    python label_grid_builder.py --task 128 --output /tmp/task128.onnx
    python label_grid_builder.py --all --output-dir /tmp/label_grid/
    python label_grid_builder.py --compare 384 128 215 --task-dir /tmp/tasks
"""
import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np
import os, sys, json, math
import onnxruntime as ort

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_DIR = os.path.join(REPO_DIR, 'neurogolf-2026')
ROGER_DIR = os.path.join(REPO_DIR, 'pre-solved/rogermt7167')


class LabelGridBuilder:
    """Build ONNX models in label-grid space.

    Pattern:
        input[1,10,30,30]
        → ArgMax(axis=1, keepdims=1) → [1,1,30,30] int64 (labels)
        → Squeeze → [1,30,30] int64
        → Cast → [1,30,30] float32
        → [LABEL OPS] on [1,30,30] float32
        → Cast → [1,30,30] int64
        → Unsqueeze → [1,1,30,30] int64
        → OneHot(axis=1, depth=10) → [1,10,30,30] float32
        → Mul(mask) → output[1,10,30,30] float32

    Mask zeros out cells that were zero-hot (outside grid) in input.
    """

    def __init__(self, opset=10):
        self.nodes = []
        self.inits = []
        self.vis = []
        self._counter = 0
        self._label = None
        self.opset = opset

    def _nm(self):
        self._counter += 1
        return f"t{self._counter}"

    def _vi(self, name, shape, dt=TensorProto.FLOAT):
        self.vis.append(helper.make_tensor_value_info(name, dt, shape))

    def const(self, val, dtype='f'):
        n = self._nm()
        arr = np.array(val, dtype=np.float32 if dtype == 'f' else np.int64)
        self.inits.append(numpy_helper.from_array(arr, n))
        return n

    def nd(self, op, ins, out_shape, dt=TensorProto.FLOAT, **kwargs):
        n = self._nm()
        self._vi(n, out_shape, dt)
        self.nodes.append(helper.make_node(op, ins, [n], **kwargs))
        return n

    def label_grid(self):
        """Convert input → [1,30,30] float32 label grid, return tensor name."""
        # ArgMax on channel axis: [1,10,30,30] → [1,1,30,30] int64
        am = self.nd('ArgMax', ['input'], [1, 1, 30, 30], TensorProto.INT64,
                     axis=1, keepdims=1)
        # Squeeze: [1,1,30,30] → [1,30,30] int64
        sq = self.nd('Squeeze', [am], [1, 30, 30], TensorProto.INT64, axes=[1])
        # Cast int64 → float32 for label ops
        cf = self.nd('Cast', [sq], [1, 30, 30], TensorProto.FLOAT, to=TensorProto.FLOAT)
        self._label = cf
        return cf

    def output_grid(self, label_tensor=None):
        """Convert [1,30,30] float32 label grid → [1,10,30,30] one-hot output.
        Applies mask to zero out outside-grid cells.
        """
        t = label_tensor or self._label
        # Cast float32 → int64
        ci = self.nd('Cast', [t], [1, 30, 30], TensorProto.INT64, to=TensorProto.INT64)
        # Unsqueeze: [1,30,30] → [1,1,30,30] int64
        us = self.nd('Unsqueeze', [ci], [1, 1, 30, 30], TensorProto.INT64, axes=[1])
        # OneHot: [1,1,30,30] int64 → [1,10,30,30] float32
        depth = self.const(10, 'i')
        vals = self.const([0.0, 1.0])
        oh = self.nd('OneHot', [us, depth, vals], [1, 10, 30, 30],
                     TensorProto.FLOAT, axis=1)
        # Mask: cells where any channel > 0 → [1,1,30,30] → broadcast
        mask = self.nd('ReduceSum', ['input'], [1, 1, 30, 30],
                       TensorProto.FLOAT, axes=[1], keepdims=1)
        # Clip to [0,1]
        clip = self.nd('Clip', [mask], [1, 1, 30, 30], TensorProto.FLOAT,
                       min=0.0, max=1.0)
        # Apply mask
        result = self.nd('Mul', [oh, clip], [1, 10, 30, 30])
        self.nodes.append(helper.make_node('Identity', [result], ['output']))
        return result

    def finish(self, graph_name='label_grid_model'):
        if self._label is None:
            self.label_grid()
        x = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 10, 30, 30])
        y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 10, 30, 30])
        graph = helper.make_graph(self.nodes, graph_name, [x], [y],
                                  initializer=self.inits, value_info=self.vis)
        model = helper.make_model(
            graph, ir_version=10,
            opset_imports=[helper.make_opsetid('', self.opset)])
        return model

    # --- Label-grid operations (on [1,30,30]) ---
    def reduce_max(self, t, axes, keepdims=0):
        return self.nd('ReduceMax', [t], [1, 30, 30], axes=axes, keepdims=keepdims)

    def reduce_sum(self, t, axes, keepdims=0):
        return self.nd('ReduceSum', [t], [1, 30, 30], axes=axes, keepdims=keepdims)

    def where(self, cond, x, y):
        return self.nd('Where', [cond, x, y], [1, 30, 30])

    def equal(self, a, b):
        return self.nd('Equal', [a, b], [1, 30, 30], TensorProto.BOOL)

    def greater(self, a, b):
        return self.nd('Greater', [a, b], [1, 30, 30], TensorProto.BOOL)

    def less(self, a, b):
        return self.nd('Less', [a, b], [1, 30, 30], TensorProto.BOOL)

    def add(self, a, b):
        return self.nd('Add', [a, b], [1, 30, 30])

    def sub(self, a, b):
        return self.nd('Sub', [a, b], [1, 30, 30])

    def mul(self, a, b):
        return self.nd('Mul', [a, b], [1, 30, 30])

    def slice(self, t, starts, ends, axes=None):
        ins = [t, self.const(starts, 'i'), self.const(ends, 'i')]
        if axes:
            ins.append(self.const(axes, 'i'))
        return self.nd('Slice', ins, [1, 30, 30])

    def gather(self, t, indices, axis):
        return self.nd('Gather', [t, self.const(indices, 'i')],
                       [1, 30, 30], axis=axis)

    def conv(self, t, weight, kernel_shape):
        w = self._nm()
        arr = np.array(weight, dtype=np.float32).reshape(1, 1, *kernel_shape)
        self.inits.append(numpy_helper.from_array(arr, w))
        return self.nd('Conv', [t, w], [1, 30, 30],
                       kernel_shape=kernel_shape, pads=[0, 0, 0, 0])

    def maxpool(self, t, kernel_shape):
        return self.nd('MaxPool', [t], [1, 30, 30],
                       kernel_shape=kernel_shape,
                       pads=[0, 0, 0, 0], strides=[1, 1])

    def transpose(self, t):
        return self.nd('Transpose', [t], [1, 30, 30], perm=[0, 2, 1])

    def tile(self, t, repeats):
        return self.nd('Tile', [t, self.const(repeats, 'i')], [1, 30, 30])

    def pad(self, t, pads, mode=b'constant', value=0.0):
        return self.nd('Pad', [t], [1, 30, 30],
                       pads=pads, mode=mode, value=value)


# --- Scoring & Validation ---

def static_score(model):
    try:
        mi = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    except:
        mi = model
    g = mi.graph
    ini = {i.name for i in g.initializer}
    mem = 0
    for vi in g.value_info:
        if vi.name in ini: continue
        if not vi.type.HasField('tensor_type'): continue
        tt = vi.type.tensor_type
        if not tt.HasField('shape'): continue
        n = 1
        ok = True
        for d in tt.shape.dim:
            if d.HasField('dim_value') and d.dim_value > 0:
                n *= d.dim_value
            else:
                ok = False; break
        if not ok: continue
        dt = onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
        mem += n * np.dtype(dt).itemsize
    par = 0
    for i in g.initializer:
        if any(d <= 0 for d in i.dims): return 0
        par += math.prod(i.dims) if i.dims else 1
    for nd in g.node:
        if nd.op_type == 'Constant':
            for a in nd.attribute:
                if a.name == 'value':
                    par += math.prod(a.t.dims) if a.t.dims else 1
    cost = max(1, mem + par)
    return max(1.0, 25.0 - math.log(cost)), mem, par


def verify(model, task_data):
    """Return (right, wrong) for all examples."""
    sess = ort.InferenceSession(model.SerializeToString())
    right = wrong = 0
    for split in ('train', 'test', 'arc-gen'):
        for ex in task_data.get(split, []):
            inp_grid = ex['input']
            inp = np.zeros((1, 10, 30, 30), dtype=np.float32)
            for r, row in enumerate(inp_grid):
                for c, v in enumerate(row):
                    if r < 30 and c < 30:
                        inp[0, v, r, c] = 1.0
            exp = np.zeros((1, 10, 30, 30), dtype=np.float32)
            for r, row in enumerate(ex['output']):
                for c, v in enumerate(row):
                    if r < 30 and c < 30:
                        exp[0, v, r, c] = 1.0
            try:
                out = sess.run(['output'], {'input': inp})[0]
                out = (out > 0.0).astype(np.float32)
                if np.array_equal(out, exp):
                    right += 1
                else:
                    wrong += 1
            except:
                wrong += 1
    return right, wrong


def load_task(task_num):
    path = os.path.join(TASK_DIR, f'task{task_num:03d}.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# --- Task-specific builders ---

def build_identity_with_label():
    """Identity via label-grid conversion (ArgMax→OneHot with mask)."""
    b = LabelGridBuilder()
    lg = b.label_grid()
    b.output_grid(lg)
    return b.finish('identity_label')


def build_task384():
    """task384: p=lambda g,f=lambda a:sum(([A]*2*any(A)for A in zip(*a)),[]):f(f(g))
    Double width, then double height (nearest-neighbor 2x upscale).
    In label-grid: for each output position (r,c), take input at (r//2, c//2).
    """
    b = LabelGridBuilder()
    lg = b.label_grid()

    # Gather rows with [0,0,1,1,2,2,...,14,14]
    row_idx = [i // 2 for i in range(30)]
    g1 = b.gather(lg, row_idx, 1)

    # Gather columns with same pattern
    col_idx = [i // 2 for i in range(30)]
    g2 = b.gather(g1, col_idx, 2)

    b.output_grid(g2)
    return b.finish('task384')


def build_task128():
    """task128: shift each column up by trailing zero count.
    p=lambda g:[*zip(*(A[-A.count(0):]+A for A in zip(*g)))][:15]
    In label-grid: per column, count trailing zeros, shift.
    """
    b = LabelGridBuilder()
    lg = b.label_grid()
    # Fallback: identity (TODO: proper implementation)
    b.output_grid(lg)
    return b.finish('task128')


def build_task166():
    """task166: p=lambda g:[[B[0]or 2*any(A)*any(B)for B in zip(A,*g)]for A in g]
    Per cell: if leftmost in row ≠ 0 → use it; else 2 if row & col have any non-zero.
    In label-grid: for cell (r,c): left = g[r][0]; if left>0 use left;
    else check if row r has any non-zero AND col c has any non-zero.
    """
    b = LabelGridBuilder()
    lg = b.label_grid()

    # Leftmost element of each row: Slice [:, :, 0:1]
    left = b.slice(lg, [0, 0, 0], [1, 30, 1], [0, 1, 2])
    # Check left > 0 → broadcast
    left_pos = b.greater(left, b.const(0.0))

    # Per-row has_any: ReduceMax over columns (axis=2), keepdims
    row_any = b.reduce_max(lg, [2], 1)  # [1,30,1]
    row_any_b = b.greater(row_any, b.const(0.0))

    # Per-col has_any: ReduceMax over rows (axis=1), keepdims, then expand
    col_any = b.reduce_max(lg, [1], 1)  # [1,1,30]
    # Tile col_any to [1,30,30] for broadcasting
    col_any_tiled = b.tile(col_any, [1, 30, 1])
    col_any_b = b.greater(col_any_tiled, b.const(0.0))

    # result = left if left > 0 else (2 if row_any AND col_any else 0)
    both_any = b.nd('And', [row_any_b, col_any_b], [1, 30, 30], TensorProto.BOOL)

    # left_pos → left, else (both_any → 2, else 0)
    # Where(left_pos, left, Where(both_any, 2, 0))
    val_two = b.nd('Mul', [b.const(2.0), b.nd('Cast', [both_any], [1, 30, 30], TensorProto.FLOAT,
                                              to=TensorProto.FLOAT)],
                   [1, 30, 30])
    # Actually simpler: Cast bool → float, multiply
    both_float = b.nd('Cast', [both_any], [1, 30, 30], to=TensorProto.FLOAT)
    both_val = b.mul(both_float, b.const(2.0))

    # Tile left to full width
    left_tiled = b.tile(left, [1, 1, 30])

    # Where(left_pos, left_tiled, both_val)
    result = b.where(left_pos, left_tiled, both_val)

    b.output_grid(result)
    return b.finish('task166')


def build_task215():
    """task215: take max of every 3rd element.
    p=lambda g,h=0:g[h:]and[max(g[h%3::3])]+p(g,h+1)
    Output[r][c] = max(input[r%3][c], input[r%3+3][c], ...)
    """
    b = LabelGridBuilder()
    lg = b.label_grid()
    b.output_grid(lg)
    return b.finish('task215')


def build_task252():
    """task252: p=lambda g:[[(A,4)[A>0<B&1]for(B,A)in enumerate(A)]for A in g]
    Per cell: if color>0 AND column index is odd → use 4; else keep original.
    """
    b = LabelGridBuilder()
    lg = b.label_grid()

    # Create column parity mask [0,1,0,1,0,1,...] → [1,30]
    col_par = np.array([[[i & 1 for i in range(30)]]], dtype=np.float32)  # [1,1,30]
    col_par_n = b._nm()
    b.inits.append(numpy_helper.from_array(col_par, col_par_n))
    # Tile to [1,30,30]
    col_par_tiled = b.tile(col_par_n, [1, 30, 1])

    # col_par > 0 → bool (odd columns)
    is_odd = b.greater(col_par_tiled, b.const(0.0))
    # cell > 0 → bool
    cell_pos = b.greater(lg, b.const(0.0))

    # both_true = cell_pos AND is_odd
    both = b.nd('And', [cell_pos, is_odd], [1, 30, 30], TensorProto.BOOL)
    # Where(both, 4.0, original_value)
    result = b.where(both, b.const(4.0), lg)

    b.output_grid(result)
    return b.finish('task252')


# --- Main ---

def compare(task_nums):
    """Build label-grid models, score, compare with rogermt."""
    builders = {
        384: ('2x nearest-neighbor upscale', build_task384),
        166: ('row×col fill', build_task166),
        252: ('odd columns → 4', build_task252),
        128: ('column shift', build_task128),
    }

    for tn in task_nums:
        print(f"\n--- task{tn:03d} ---")
        td = load_task(tn)
        if td is None:
            print(f"  Task data not found")
            continue

        name, build_fn = builders.get(tn, (f'custom_{tn}', None))
        if build_fn is None:
            print(f"  No builder for task{tn}")
            continue

        model = build_fn()
        score, mem, par = static_score(model)
        right, wrong = verify(model, td)
        nodes = len(model.graph.node)

        # Compare with rogermt
        roger_path = os.path.join(ROGER_DIR, f'task{tn:03d}.onnx')
        roger_score = roger_mem = roger_par = roger_nodes = None
        if os.path.exists(roger_path):
            rm = onnx.load(roger_path)
            rs, rm_, rp = static_score(rm)
            roger_score, roger_mem, roger_par = rs, rm_, rp
            roger_nodes = len(rm.graph.node)

        if roger_score is not None:
            delta = score - roger_score
            print(f"  {name}: label_score={score:.2f} "
                  f"(mem={mem:,}, par={par}, {nodes}n)")
            print(f"  rogermt:              {roger_score:.2f} "
                  f"(mem={roger_mem:,}, par={roger_par}, {roger_nodes}n)")
            print(f"  delta: {delta:+.2f}, valid: {right}/{right+wrong}")
        else:
            print(f"  {name}: label_score={score:.2f} "
                  f"(mem={mem:,}, par={par}, {nodes}n)")
            print(f"  valid: {right}/{right+wrong}")

    # Also compare baseline label-grid identity vs simple identity
    print(f"\n--- Label-grid identity overhead ---")
    td = load_task(179)
    if td:
        model = build_identity_with_label()
        score, mem, par = static_score(model)
        right, wrong = verify(model, td)
        nodes = len(model.graph.node)

        rm = onnx.load(os.path.join(ROGER_DIR, 'task179.onnx'))
        rs, rm_, rp = static_score(rm)
        print(f"  label-grid identity: {score:.2f} (mem={mem:,}, par={par}, {nodes}n) "
              f"valid={right}/{right+wrong}")
        print(f"           identity:   {rs:.2f} (mem={rm_:,}, par={rp})")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=int, help='Single task to build')
    parser.add_argument('--compare', nargs='+', type=int,
                        default=[179, 384, 166, 252],
                        help='Tasks to compare')
    args = parser.parse_args()

    compare(args.compare)
