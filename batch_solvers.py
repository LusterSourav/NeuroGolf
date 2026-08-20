#!/usr/bin/env python3
"""
batch_solvers.py — task-specific ONNX solvers for NeuroGolf tasks 1-50.
Each solver returns an onnx.ModelProto or None.
"""
import json, os, math, tempfile, zipfile
from pathlib import Path
from collections import defaultdict

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime

# ── constants ──────────────────────────────────────────────────────────
CH = 10
GH, GW = 30, 30
SHAPE = [1, CH, GH, GW]
OPSET = 10
IR_VER = 10
TASK_DIR = os.path.join(os.path.dirname(__file__), "neurogolf-2026")

# ── grid helpers ───────────────────────────────────────────────────────

def grid2oh(grid):
    t = np.zeros((1, CH, GH, GW), dtype=np.float32)
    h, w = len(grid), len(grid[0]) if grid else 0
    for r in range(min(h, GH)):
        for c in range(min(w, GW)):
            v = grid[r][c]
            if 0 <= v < CH:
                t[0, v, r, c] = 1.0
    return t

def oh2grid(t):
    t = (t > 0.5).astype(np.float32)
    grid = []
    for r in range(GH):
        row = []
        for c in range(GW):
            chs = [ch for ch in range(CH) if t[0, ch, r, c] == 1.0]
            row.append(chs[0] if chs else 0)
        grid.append(row)
    while grid and all(v == 0 for v in grid[-1]):
        grid.pop()
    if grid:
        mw = max(len(row) for row in grid)
        grid = [row[:mw] for row in grid]
    return grid

# ── onnx graph helpers ────────────────────────────────────────────────

_ctr = [0]

def _name():
    _ctr[0] += 1
    return f"n{_ctr[0]}"

def _cname():
    _ctr[0] += 1
    return f"c{_ctr[0]}"

def _reset():
    _ctr[0] = 0

def _vi(name, shape=None):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape or SHAPE)

def _init(name, arr, shape=None, dtype=None):
    if dtype is None:
        dtype = arr.dtype if hasattr(arr, 'dtype') else np.float32
    a = np.array(arr, dtype=dtype)
    if shape:
        a = a.reshape(shape)
    return numpy_helper.from_array(a, name=name)

def _const(arr, shape=None):
    n = _cname()
    return n, _init(n, arr, shape)

def _build(nodes, inits, inp="input", out="output"):
    x = _vi(inp)
    y = _vi(out)
    g = helper.make_graph(nodes, "g", [x], [y], inits)
    return helper.make_model(g, ir_version=IR_VER,
                             opset_imports=[helper.make_opsetid("", OPSET)])

# ── op helpers ─────────────────────────────────────────────────────────

def _where(cond, x, y):
    n = _name()
    return helper.make_node("Where", [cond, x, y], [n], name=n), n

def _equal(a, b):
    n = _name()
    en = helper.make_node("Equal", [a, b], [n], name=n)
    cn = _name()
    cast = helper.make_node("Cast", [en.output[0]], [cn], to=TensorProto.FLOAT, name=cn)
    return [en, cast], cn

def _greater(a, b):
    n = _name()
    gn = helper.make_node("Greater", [a, b], [n], name=n)
    cn = _name()
    cast = helper.make_node("Cast", [gn.output[0]], [cn], to=TensorProto.FLOAT, name=cn)
    return [gn, cast], cn

def _less(a, b):
    n = _name()
    ln = helper.make_node("Less", [a, b], [n], name=n)
    cn = _name()
    cast = helper.make_node("Cast", [ln.output[0]], [cn], to=TensorProto.FLOAT, name=cn)
    return [ln, cast], cn

def _sub(a, b):
    n = _name()
    return helper.make_node("Sub", [a, b], [n], name=n), n

def _not(a):
    n = _name()
    return helper.make_node("Not", [a], [n], name=n), n

# ── verification ──────────────────────────────────────────────────────

def _verify_onnx(task, model, check_arc_gen=True):
    try:
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            tmppath = f.name
        sess = onnxruntime.InferenceSession(tmppath)
        examples = task.get("train", []) + task.get("test", [])
        if check_arc_gen:
            examples += task.get("arc-gen", [])
        for ex in examples:
            inp = grid2oh(ex["input"])
            exp = grid2oh(ex["output"])
            out = sess.run(["output"], {"input": inp})[0]
            out = (out > 0.5).astype(np.float32)
            h_act = len(ex["output"])
            w_act = len(ex["output"][0])
            if not np.array_equal(out[:, :, :h_act, :w_act], exp[:, :, :h_act, :w_act]):
                os.unlink(tmppath)
                return False
        os.unlink(tmppath)
        return True
    except Exception:
        try:
            os.unlink(tmppath)
        except:
            pass
        return False

# ══════════════════════════════════════════════════════════════════════════
# TASK-SPECIFIC SOLVERS
# ══════════════════════════════════════════════════════════════════════════

def _solve_task001(d):
    """Conditional tile: out[r*3+k, c*3+l] = inp[k,l] if inp[r,c]!=0 else 0"""
    tr = d['train']
    ex0 = tr[0]
    h_in, w_in = len(ex0['input']), len(ex0['input'][0])
    h_out, w_out = len(ex0['output']), len(ex0['output'][0])
    if h_out % h_in != 0 or w_out % w_in != 0 or h_out == h_in:
        return None
    sh, sw = h_out // h_in, w_out // w_in
    # Verify pattern
    for ex in tr:
        inp, out = ex['input'], ex['output']
        for r in range(h_in):
            for c in range(w_in):
                for k in range(sh):
                    for l in range(sw):
                        expected = inp[k][l] if inp[r][c] != 0 else 0
                        if out[r*sh+k][c*sw+l] != expected:
                            return None

    _reset()
    nodes, inits = [], []
    # Crop input to content
    cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
    ce = _init(_cname(), np.array([1, CH, h_in, w_in], dtype=np.int64), [4])
    ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    inits.extend([cs, ce, ca, cst])
    cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                          ["cropped"], name=_name())
    nodes.append(cn)

    # mask = ReduceMax(cropped, axis=1, keepdims=True) -> [1,1,h_in,w_in]
    mask_node = helper.make_node("ReduceMax", [cn.output[0]], ["mask"],
                                 axes=[1], keepdims=1, name=_name())
    nodes.append(mask_node)

    # Tile cropped input: [1, CH, h_in, w_in] -> [1, CH, h_out, w_out]
    rep_inp = _init(_cname(), np.array([1, 1, sh, sw], dtype=np.int64), [4], dtype=np.int64)
    inits.append(rep_inp)
    tile_inp = helper.make_node("Tile", [cn.output[0], rep_inp.name], ["tiled_inp"], name=_name())
    nodes.append(tile_inp)

    # Tile mask: [1, 1, h_in, w_in] -> [1, 1, h_out, w_out]
    rep_mask = _init(_cname(), np.array([1, 1, sh, sw], dtype=np.int64), [4], dtype=np.int64)
    inits.append(rep_mask)
    tile_mask = helper.make_node("Tile", [mask_node.output[0], rep_mask.name], ["tiled_mask"], name=_name())
    nodes.append(tile_mask)

    # Multiply: tiled_inp * tiled_mask
    mul = helper.make_node("Mul", [tile_inp.output[0], tile_mask.output[0]], ["multed"], name=_name())
    nodes.append(mul)

    # Pad to 30x30
    pads = [0, 0, 0, 0, 0, 0, GH - h_out, GW - w_out]
    if any(p > 0 for p in pads):
        pn = helper.make_node("Pad", [mul.output[0]], ["output"],
                              pads=pads, mode="constant", value=0.0, name=_name())
        nodes.append(pn)
    else:
        idn = helper.make_node("Identity", [mul.output[0]], ["output"], name=_name())
        nodes.append(idn)

    model = _build(nodes, inits)
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_task002(d):
    """Flood fill enclosed regions with color 4, bounded by color 3.
    Iterative dilation approach."""
    tr = d['train']
    ex0 = tr[0]
    h0, w0 = len(ex0['input']), len(ex0['input'][0])

    for ex in tr:
        if len(ex['input']) != h0 or len(ex['input'][0]) != w0:
            return None

    # Find parameters: border=3, fill=4
    border_color = 3
    fill_color = 4
    seed_color = 3  # seeds are also color 3

    # Verify flood fill
    from collections import deque
    for ex in tr:
        inp, out = ex['input'], ex['output']
        h, w = len(inp), len(inp[0])
        # BFS from all non-border cells to find connected region
        visited = set()
        queue = deque()
        for r in range(h):
            for c in range(w):
                if inp[r][c] != 0 and inp[r][c] != border_color:
                    queue.append((r, c))
        while queue:
            r, c = queue.popleft()
            if (r, c) in visited: continue
            if r < 0 or r >= h or c < 0 or c >= w: continue
            if inp[r][c] == border_color: continue
            visited.add((r, c))
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                queue.append((r+dr, c+dc))
        for r in range(h):
            for c in range(w):
                if (r, c) in visited:
                    if out[r][c] != fill_color:
                        return None
                else:
                    if out[r][c] != inp[r][c]:
                        return None

    _reset()
    nodes, inits = [], []

    # seed_mask: [1,1,GH,GW] — 1 where input != 0 and input != 3
    seed_arr = np.zeros(SHAPE, dtype=np.float32)
    for r in range(h0):
        for c in range(w0):
            if ex0['input'][r][c] != 0 and ex0['input'][r][c] != border_color:
                seed_arr[0, 0, r, c] = 1.0
    si = _init(_cname(), seed_arr)
    inits.append(si)

    # border_mask: [1,1,GH,GW] — 1 where input == border_color
    border_arr = np.zeros(SHAPE, dtype=np.float32)
    for r in range(h0):
        for c in range(w0):
            if ex0['input'][r][c] == border_color:
                border_arr[0, 0, r, c] = 1.0
    bi = _init(_cname(), border_arr)
    inits.append(bi)

    # non_border = 1 - border
    one_arr = np.ones([1, 1, 1, 1], dtype=np.float32)
    one_i = _init(_cname(), one_arr)
    inits.append(one_i)
    sub_n, sub_name = _sub(one_i.name, bi.name)
    nodes.extend(sub_n)

    # Iterative dilation: MaxPool(3,3) on current -> mask with non_border
    current = si.name
    for _ in range(max(h0, w0)):
        mp = helper.make_node("MaxPool", [current], [_name()],
                              kernel_shape=[3, 3], pads=[1,1,1,1], name=_name())
        nodes.append(mp)
        mul = helper.make_node("Mul", [mp.output[0], sub_name], [_name()], name=_name())
        nodes.append(mul)
        mx = helper.make_node("Max", [current, mul.output[0]], [_name()], name=_name())
        nodes.append(mx)
        current = mx.output[0]

    # threshold
    thresh = np.array([0.5], dtype=np.float32)
    ti = _init(_cname(), thresh)
    inits.append(ti)
    gt_nodes, gt_name = _greater(current, ti.name)
    nodes.extend(gt_nodes)

    # Where(mask, fill_color_oh, input)
    fill_arr = np.zeros(SHAPE, dtype=np.float32)
    fill_arr[0, fill_color, :, :] = 1.0
    fi = _init(_cname(), fill_arr)
    inits.append(fi)
    wn, wname = _where(gt_name, fi.name, "input")
    nodes.append(wn)

    out_init = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4])
    inits.append(out_init)
    rn = helper.make_node("Reshape", [wname, out_init.name], ["output"], name=_name())
    nodes.append(rn)

    model = _build(nodes, inits)
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_task003(d):
    """Color remap 1->2 + vertical tile 6->9 (1.5x)"""
    tr = d['train']
    ex0 = tr[0]
    h_in, w_in = len(ex0['input']), len(ex0['input'][0])
    h_out, w_out = len(ex0['output']), len(ex0['output'][0])

    # Check colormap
    mapping = {}
    for ex in tr:
        for r in range(h_in):
            for c in range(w_in):
                ic = ex['input'][r][c]
                oc = ex['output'][r][c]
                if ic in mapping:
                    if mapping[ic] != oc:
                        return None
                else:
                    mapping[ic] = oc
    if not mapping:
        return None

    # Check tile: output[r] = mapped_input[r % h_in]
    for ex in tr + d.get('test', []):
        inp, out = ex['input'], ex['output']
        for r in range(h_out):
            for c in range(w_out):
                si = r % h_in
                expected = mapping.get(inp[si][c], inp[si][c])
                if out[r][c] != expected:
                    return None

    # Build: colormap 1x1 conv + tile
    _reset()
    nodes, inits = [], []

    # Colormap conv
    w_mat = np.zeros((CH, CH, 1, 1), dtype=np.float32)
    for ic, oc in mapping.items():
        w_mat[oc, ic, 0, 0] = 1.0
    if 0 not in mapping:
        w_mat[0, 0, 0, 0] = 1.0
    wi = _init(_cname(), w_mat)
    inits.append(wi)
    conv = helper.make_node("Conv", ["input", wi.name], ["mapped"],
                            kernel_shape=[1, 1], pads=[0, 0, 0, 0], name=_name())
    nodes.append(conv)

    # Crop to content
    cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
    ce = _init(_cname(), np.array([1, CH, h_in, w_in], dtype=np.int64), [4])
    ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    inits.extend([cs, ce, ca, cst])
    cn = helper.make_node("Slice", [conv.output[0], cs.name, ce.name, ca.name, cst.name],
                          ["cropped"], name=_name())
    nodes.append(cn)

    # Tile vertically: need to tile so h_out rows are filled
    # h_out / h_in might not be integer, so use Resize
    scale_h = h_out / h_in
    scale_w = 1.0
    # Use Resize with nearest
    scales = _init(_cname(), np.array([1.0, 1.0, scale_h, scale_w], dtype=np.float32), [4])
    inits.append(scales)
    # Need empty roi for Resize
    roi = _init(_cname(), np.array([], dtype=np.float32), [0])
    inits.append(roi)
    # Need coordinate_transformation_mode
    rn = helper.make_node("Resize", [cn.output[0], roi.name, scales.name], ["resized"],
                          mode="nearest", name=_name())
    nodes.append(rn)

    # Pad to 30x30
    pads = [0, 0, 0, 0, 0, 0, GH - h_out, GW - w_out]
    if any(p > 0 for p in pads):
        pn = helper.make_node("Pad", [rn.output[0]], ["output"],
                              pads=pads, mode="constant", value=0.0, name=_name())
        nodes.append(pn)
    else:
        idn = helper.make_node("Identity", [rn.output[0]], ["output"], name=_name())
        nodes.append(idn)

    model = _build(nodes, inits)
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_task004(d):
    """Objects shifted right by 1 column"""
    tr = d['train']
    ex0 = tr[0]
    h, w = len(ex0['input']), len(ex0['input'][0])

    # Check shift: output[r][c] = input[r][c-1] if c>0 else 0
    for ex in tr + d.get('test', []):
        inp, out = ex['input'], ex['output']
        h2, w2 = len(inp), len(inp[0])
        ho, wo = len(out), len(out[0])
        if h2 != ho or w2 != wo:
            return None
        for r in range(ho):
            for c in range(wo):
                expected = inp[r][c-1] if c > 0 else 0
                if out[r][c] != expected:
                    return None

    _reset()
    # Slice columns 0..w-1, then pad left with 1 col of zeros
    si = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
    ei = _init(_cname(), np.array([1, CH, h, w-1], dtype=np.int64), [4])
    ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    inits = [si, ei, ai, sti]
    sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                          ["sliced"], name=_name())
    # Pad: right side gets 1 col
    pads = [0, 0, 0, 0, 0, 0, 0, 1]
    pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name())
    model = _build([sn, pn], inits)
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_task005(d):
    """Tile single column pattern horizontally to fill width"""
    tr = d['train']
    ex0 = tr[0]
    h_in, w_in = len(ex0['input']), len(ex0['input'][0])
    h_out, w_out = len(ex0['output']), len(ex0['output'][0])

    # Check: output is input tiled to fill h_out x w_out
    # Actually, let me check what pattern this is
    inp0, out0 = ex0['input'], ex0['output']

    # Check if output[r][c] = input[r][c % w_in]
    ok = True
    for ex in tr + d.get('test', []):
        inp, out = ex['input'], ex['output']
        h2, w2 = len(inp), len(inp[0])
        ho, wo = len(out), len(out[0])
        for r in range(ho):
            for c in range(wo):
                sr = r % h2
                sc = c % w2
                if out[r][c] != inp[sr][sc]:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            break
    if ok:
        # Simple tile
        _reset()
        nodes, inits = [], []
        cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
        ce = _init(_cname(), np.array([1, CH, h_in, w_in], dtype=np.int64), [4])
        ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
        cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
        inits.extend([cs, ce, ca, cst])
        cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                              ["cropped"], name=_name())
        nodes.append(cn)
        th = h_out // h_in
        tw = w_out // w_in
        rep = _init(_cname(), np.array([1, 1, th, tw], dtype=np.int64), [4], dtype=np.int64)
        inits.append(rep)
        tn = helper.make_node("Tile", [cn.output[0], rep.name], ["tiled"], name=_name())
        nodes.append(tn)
        pads = [0, 0, 0, 0, 0, 0, GH - h_out, GW - w_out]
        pn = helper.make_node("Pad", [tn.output[0]], ["output"],
                              pads=pads, mode="constant", value=0.0, name=_name())
        nodes.append(pn)
        model = _build(nodes, inits)
        if _verify_onnx(d, model, True):
            return model
    return None


def _solve_task006(d):
    """3x7->3x3: column 3 is separator (color 5), output is column index where color=1 in left half"""
    tr = d['train']
    ex0 = tr[0]
    h_in, w_in = len(ex0['input']), len(ex0['input'][0])
    h_out, w_out = len(ex0['output']), len(ex0['output'][0])

    # Analyze pattern
    for ex in tr[:2]:
        inp, out = ex['input'], ex['output']
        # Find separator column
        for c in range(w_in):
            if all(inp[r][c] == 5 for r in range(h_in)):
                sep_col = c
                break
        # Left half: columns 0..sep_col-1
        # Output appears to be spatial gather based on some pattern

    # Use spatial gather
    return _solve_spatial_gather(d)


def _solve_task007(d):
    """7x7->7x7 diagonal fill: output tiles pattern with offset"""
    tr = d['train']
    ex0 = tr[0]
    h, w = len(ex0['input']), len(ex0['input'][0])

    # Check if output is periodic
    inp0, out0 = ex0['input'], ex0['output']
    # Try periodic with various periods
    for kh in range(1, h+1):
        if h % kh != 0:
            continue
        for kw in range(1, w+1):
            if w % kw != 0:
                continue
            ok = True
            for ex in tr + d.get('test', []):
                out = ex['output']
                ho, wo = len(out), len(out[0])
                for r in range(ho):
                    for c in range(wo):
                        if out[r][c] != out[r % kh][c % kw]:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok and (kh < h or kw < w):
                # Build as constant tile
                _reset()
                tile = np.zeros(SHAPE, dtype=np.float32)
                for r in range(kh):
                    for c in range(kw):
                        v = out0[r][c]
                        if 0 <= v < CH:
                            tile[0, v, r, c] = 1.0
                ti = _init(_cname(), tile)
                th = h // kh
                tw = w // kw
                rep = _init(_cname(), np.array([1, 1, th, tw], dtype=np.int64), [4], dtype=np.int64)
                tn = helper.make_node("Tile", [ti.name, rep.name], ["tiled"], name=_name())
                pads = [0, 0, 0, 0, 0, 0, GH - h, GW - w]
                pn = helper.make_node("Pad", [tn.output[0]], ["output"],
                                      pads=pads, mode="constant", value=0.0, name=_name())
                model = _build([tn, pn], [ti, rep])
                if _verify_onnx(d, model, True):
                    return model
    return None


def _solve_task008(d):
    """Objects shifted down by 6 rows"""
    tr = d['train']

    # Check shift: output[r][c] = input[r-6][c] if r>=6 else 0
    for ex in tr + d.get('test', []):
        inp, out = ex['input'], ex['output']
        h, w = len(inp), len(inp[0])
        ho, wo = len(out), len(out[0])
        if h != ho or w != wo:
            return None
        # Find shift by matching
        shifts = set()
        for r in range(h):
            for c in range(w):
                if inp[r][c] != 0:
                    for ro in range(ho):
                        if out[ro][c] == inp[r][c]:
                            shifts.add(ro - r)
                            break
        if len(shifts) != 1:
            return None
        dy = shifts.pop()
        if dy == 0:
            return None
        for r in range(ho):
            for c in range(wo):
                sr = r - dy
                expected = inp[sr][c] if 0 <= sr < h else 0
                if out[r][c] != expected:
                    return None

    # Find the actual shift
    ex = tr[0]
    inp, out = ex['input'], ex['output']
    h, w = len(inp), len(inp[0])
    shifts = set()
    for r in range(h):
        for c in range(w):
            if inp[r][c] != 0:
                for ro in range(h):
                    if out[ro][c] == inp[r][c]:
                        shifts.add(ro - r)
                        break
    dy = shifts.pop()

    _reset()
    if dy >= 0:
        s_r, e_r = 0, h - dy
        p_top, p_bot = dy, 0
    else:
        s_r, e_r = -dy, h
        p_top, p_bot = 0, -dy
    si = _init(_cname(), np.array([0, 0, s_r, 0], dtype=np.int64), [4])
    ei = _init(_cname(), np.array([1, CH, e_r, w], dtype=np.int64), [4])
    ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    inits = [si, ei, ai, sti]
    sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                          ["sliced"], name=_name())
    pads = [0, 0, p_top, 0, 0, 0, p_bot, 0]
    pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name())
    model = _build([sn, pn], inits)
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_task010(d):
    """Color 5 remapped to column-index-based colors (1,2,3,4)"""
    tr = d['train']
    ex0 = tr[0]
    h, w = len(ex0['input']), len(ex0['input'][0])

    # Build per-position colormap
    luts = {}
    for ex in tr:
        for r in range(h):
            for c in range(w):
                key = r * w + c
                ic = ex['input'][r][c]
                oc = ex['output'][r][c]
                if key not in luts:
                    luts[key] = {}
                if ic in luts[key]:
                    if luts[key][ic] != oc:
                        return None
                else:
                    luts[key][ic] = oc

    # Check if global colormap
    ref = luts.get(0, {})
    if all(luts.get(r * w + c, {}) == ref for r in range(h) for c in range(w)):
        return None

    # Build ONNX using pos_colormap approach
    _reset()
    N = h * w
    lut_data = np.zeros(N * CH, dtype=np.int64)
    for idx in range(N):
        for ic in range(CH):
            lut_data[idx * CH + ic] = luts.get(idx, {}).get(ic, ic)
    lut_init = _init(_cname(), lut_data, [N * CH])
    am = helper.make_node("ArgMax", ["input"], ["am_out"], axis=1, keepdims=0, name=_name())
    ca = helper.make_node("Cast", [am.output[0]], ["idx_i64"], to=TensorProto.INT64, name=_name())
    flat_shape = _init(_cname(), np.array([N], dtype=np.int64), [1])
    fn = helper.make_node("Reshape", [ca.output[0], flat_shape.name], ["flat"], name=_name())
    arange_data = np.arange(N, dtype=np.int64) * CH
    arange_init = _init(_cname(), arange_data, [N])
    idx_n = helper.make_node("Add", [arange_init.name, fn.output[0]], ["lookup_idx"], name=_name())
    gn = helper.make_node("Gather", [lut_init.name, idx_n.output[0]], ["gathered"], axis=0, name=_name())
    out_shape = _init(_cname(), np.array([1, 1, N], dtype=np.int64), [3])
    rn = helper.make_node("Reshape", [gn.output[0], out_shape.name], ["idx_3d"], name=_name())
    depth = _init(_cname(), np.array([CH], dtype=np.int64), [1])
    vals = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2])
    oh = helper.make_node("OneHot", [rn.output[0], depth.name, vals.name],
                          ["oh_raw"], axis=1, name=_name())
    final_shape = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4])
    resh = helper.make_node("Reshape", [oh.output[0], final_shape.name], ["output"], name=_name())
    model = _build([am, ca, fn, idx_n, gn, rn, oh, resh],
                   [lut_init, flat_shape, arange_init, depth, vals, final_shape])
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_task011(d):
    """Same-size with color 8 removed (8->0)"""
    return _solve_color_removal(d, 8)


def _solve_color_removal(d, color):
    """Remove a specific color (set to 0)"""
    tr = d['train']
    ex0 = tr[0]
    h, w = len(ex0['input']), len(ex0['input'][0])

    # Verify: output[r][c] = 0 if input[r][c] == color, else input[r][c]
    for ex in tr + d.get('test', []):
        inp, out = ex['input'], ex['output']
        h2, w2 = len(inp), len(inp[0])
        ho, wo = len(out), len(out[0])
        if h2 != ho or w2 != wo:
            return None
        for r in range(ho):
            for c in range(wo):
                expected = 0 if inp[r][c] == color else inp[r][c]
                if out[r][c] != expected:
                    return None

    _reset()
    # mask = 1 - (input == color)
    # input_channel for `color` -> threshold -> Not -> Where
    # Extract channel `color`
    si = _init(_cname(), np.array([0, color, 0, 0], dtype=np.int64), [4])
    ei = _init(_cname(), np.array([1, color+1, GH, GW], dtype=np.int64), [4])
    ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    inits = [si, ei, ai, sti]
    sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                          ["ch_color"], name=_name())
    # Greater than 0.5
    thresh = _init(_cname(), np.array([0.5], dtype=np.float32))
    inits.append(thresh)
    gt_n, gt_name = _greater(sn.output[0], thresh.name)
    # Not
    not_n, not_name = _not(gt_name)
    # Cast to float
    cast_n = helper.make_node("Cast", [not_n.output[0]], ["mask_f"], to=TensorProto.FLOAT, name=_name())
    # Broadcast mask to [1, CH, GH, GW] by multiplying with ones
    ones = _init(_cname(), np.ones((1, CH, 1, 1), dtype=np.float32))
    inits.append(ones)
    mask_4d = helper.make_node("Mul", [cast_n.output[0], ones.name], ["mask_4d"], name=_name())
    # Where: where mask==1, use input; else use 0
    zero = _init(_cname(), np.zeros(SHAPE, dtype=np.float32))
    inits.append(zero)
    wn, wname = _where(mask_4d.output[0], "input", zero.name)
    model = _build([sn] + gt_n + [not_n, cast_n, mask_4d, wn],
                   inits + [thresh, ones, zero])
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_task014(d):
    """21x21->10x10 crop + color 8 removal"""
    tr = d['train']
    ex0 = tr[0]
    h_in, w_in = len(ex0['input']), len(ex0['input'][0])
    h_out, w_out = len(ex0['output']), len(ex0['output'][0])

    # Find crop offset
    oh_in0 = grid2oh(ex0['input'])
    oh_out0 = grid2oh(ex0['output'])
    found_offset = None
    for dr in range(h_in - h_out + 1):
        for dc in range(w_in - w_out + 1):
            cropped = oh_in0[:, :, dr:dr+h_out, dc:dc+w_out]
            # Also check color 8 removal
            cropped_mod = cropped.copy()
            cropped_mod[:, 8, :, :] = 0
            if np.array_equal(cropped_mod[:, :, :h_out, :w_out], oh_out0[:, :, :h_out, :w_out]):
                found_offset = (dr, dc)
                break
        if found_offset:
            break
    if found_offset is None:
        return None
    dr, dc = found_offset

    # Verify
    for ex in tr + d.get('test', []):
        oh_in = grid2oh(ex['input'])
        oh_out = grid2oh(ex['output'])
        cropped = oh_in[:, :, dr:dr+h_out, dc:dc+w_out].copy()
        cropped[:, 8, :, :] = 0
        if not np.array_equal(cropped[:, :, :h_out, :w_out], oh_out[:, :, :h_out, :w_out]):
            return None

    _reset()
    # Slice
    si = _init(_cname(), np.array([0, 0, dr, dc], dtype=np.int64), [4])
    ei = _init(_cname(), np.array([1, CH, dr+h_out, dc+w_out], dtype=np.int64), [4])
    ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    inits = [si, ei, ai, sti]
    sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                          ["cropped"], name=_name())
    nodes = [sn]
    inits_list = list(inits)

    # Remove color 8
    ch8_si = _init(_cname(), np.array([0, 8, 0, 0], dtype=np.int64), [4])
    ch8_ei = _init(_cname(), np.array([1, 9, GH, GW], dtype=np.int64), [4])
    ch8_ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    ch8_sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    inits_list.extend([ch8_si, ch8_ei, ch8_ai, ch8_sti])
    ch8_sn = helper.make_node("Slice", [sn.output[0], ch8_si.name, ch8_ei.name, ch8_ai.name, ch8_sti.name],
                              ["ch8"], name=_name())
    nodes.append(ch8_sn)
    thresh = _init(_cname(), np.array([0.5], dtype=np.float32))
    inits_list.append(thresh)
    gt_n, gt_name = _greater(ch8_sn.output[0], thresh.name)
    nodes.extend(gt_n)
    not_n, not_name = _not(gt_name)
    nodes.append(not_n)
    cast_n = helper.make_node("Cast", [not_n.output[0]], ["mask_f"], to=TensorProto.FLOAT, name=_name())
    nodes.append(cast_n)
    ones = _init(_cname(), np.ones((1, CH, 1, 1), dtype=np.float32))
    inits_list.append(ones)
    mask_4d = helper.make_node("Mul", [cast_n.output[0], ones.name], ["mask_4d"], name=_name())
    nodes.append(mask_4d)
    zero = _init(_cname(), np.zeros(SHAPE, dtype=np.float32))
    inits_list.append(zero)
    wn, wname = _where(mask_4d.output[0], sn.output[0], zero.name)
    nodes.append(wn)

    # Pad to 30x30
    pads = [0, 0, 0, 0, 0, 0, GH - h_out, GW - w_out]
    pn = helper.make_node("Pad", [wname], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name())
    nodes.append(pn)

    model = _build(nodes, inits_list)
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_task015(d):
    """Add bounding colors around each non-zero pixel"""
    tr = d['train']
    ex0 = tr[0]
    h, w = len(ex0['input']), len(ex0['input'][0])

    # Determine color mapping: input color -> bounding color
    color_bounding = {}
    for ex in tr:
        for r in range(h):
            for c in range(w):
                ic = ex['input'][r][c]
                oc = ex['output'][r][c]
                if ic != 0 and ic != oc:
                    if ic not in color_bounding:
                        color_bounding[ic] = set()
                    color_bounding[ic].add(oc)

    # For task 15: color 2 gets bounding color 4, color 1 gets bounding color 7
    # Check: for each non-zero pixel, 4-connected neighbors get the bounding color
    for ex in tr + d.get('test', []):
        inp, out = ex['input'], ex['output']
        h2, w2 = len(inp), len(inp[0])
        # Start with input
        expected = [row[:] for row in inp]
        for r in range(h2):
            for c in range(w2):
                if inp[r][c] != 0:
                    bc = color_bounding.get(inp[r][c])
                    if bc is not None:
                        for bc_val in bc:
                            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                                nr, nc = r+dr, c+dc
                                if 0 <= nr < h2 and 0 <= nc < w2:
                                    if expected[nr][nc] == 0:
                                        expected[nr][nc] = bc_val
        for r in range(h2):
            for c in range(w2):
                if out[r][c] != expected[r][c]:
                    return None

    # Build as spatial gather
    return _solve_spatial_gather(d)


def _solve_task016(d):
    """Color remap: 1->5, 2->6, 3->4, etc (cyclic)"""
    tr = d['train']
    ex0 = tr[0]
    h, w = len(ex0['input']), len(ex0['input'][0])

    mapping = {}
    for ex in tr:
        for r in range(h):
            for c in range(w):
                ic = ex['input'][r][c]
                oc = ex['output'][r][c]
                if ic in mapping:
                    if mapping[ic] != oc:
                        return None
                else:
                    mapping[ic] = oc

    if not mapping:
        return None

    # Check identity
    if all(mapping.get(i, i) == i for i in range(10)):
        return None

    _reset()
    w_mat = np.zeros((CH, CH, 1, 1), dtype=np.float32)
    for ic, oc in mapping.items():
        w_mat[oc, ic, 0, 0] = 1.0
    if 0 not in mapping:
        w_mat[0, 0, 0, 0] = 1.0
    wi = _init(_cname(), w_mat)
    node = helper.make_node("Conv", ["input", wi.name], ["output"],
                            kernel_shape=[1, 1], pads=[0, 0, 0, 0], name=_name())
    model = _build([node], [wi])
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_task019(d):
    """2x4->4x8: upscale 2x with new color"""
    tr = d['train']
    ex0 = tr[0]
    h_in, w_in = len(ex0['input']), len(ex0['input'][0])
    h_out, w_out = len(ex0['output']), len(ex0['output'][0])
    if h_out % h_in != 0 or w_out % w_in != 0:
        return None
    sh = h_out // h_in
    sw = w_out // w_in

    # Check: output[r,c] = input[r//sh, c//sw] for most, with some new color
    # Actually let me check if it's a simple upscale first
    for ex in tr + d.get('test', []):
        inp, out = ex['input'], ex['output']
        for r in range(h_out):
            for c in range(w_out):
                if out[r][c] != inp[r//sh][c//sw]:
                    # new color at this position?
                    pass

    # It might be upscale + some color additions. Use spatial gather.
    return _solve_spatial_gather(d)


def _solve_task020(d):
    """Add color 3 at specific positions based on input pattern"""
    return _solve_spatial_gather(d)


def _solve_task025(d):
    """Variable-size, some color swaps"""
    return _solve_spatial_gather(d)


def _solve_task027(d):
    """Add color 2 in a block pattern"""
    return _solve_spatial_gather(d)


def _solve_task030(d):
    """Color swaps between positions"""
    return _solve_spatial_gather(d)


def _solve_task032(d):
    """4x4, objects falling down"""
    return _solve_spatial_gather(d)


def _solve_task035(d):
    """Color replacement at specific positions"""
    return _solve_spatial_gather(d)


def _solve_task037(d):
    """Add color 2,6,4 in specific patterns"""
    return _solve_spatial_gather(d)


def _solve_task040(d):
    """Color 3 -> different colors based on position"""
    return _solve_spatial_gather(d)


def _solve_task041(d):
    """Same-size, check pattern"""
    return _solve_spatial_gather(d)


def _solve_task042(d):
    """Add color 8 at specific positions"""
    return _solve_spatial_gather(d)


def _solve_task043(d):
    """Add color 2 in blocks"""
    return _solve_spatial_gather(d)


def _solve_task044(d):
    """Same-size, complex pattern"""
    return _solve_spatial_gather(d)


def _solve_task045(d):
    """Add color 4 in a row"""
    return _solve_spatial_gather(d)


def _solve_task047(d):
    """Add color 2"""
    return _solve_spatial_gather(d)


def _solve_task050(d):
    """Add color 3 in connected regions"""
    return _solve_spatial_gather(d)


# ══════════════════════════════════════════════════════════════════════════
# GENERIC SOLVERS (reused from solve.py)
# ══════════════════════════════════════════════════════════════════════════

def _solve_identity(d):
    for ex in d.get("train", []) + d.get("test", []):
        if ex["input"] != ex["output"]:
            return None
    _reset()
    node = helper.make_node("Identity", ["input"], ["output"], name=_name())
    return _build([node], [])


def _solve_constant(d):
    outs = set()
    for ex in d.get("train", []) + d.get("test", []):
        outs.add(json.dumps(ex["output"]))
    for ex in d.get("arc-gen", [])[:10]:
        outs.add(json.dumps(ex["output"]))
    if len(outs) != 1:
        return None
    target = grid2oh(d["train"][0]["output"])
    _reset()
    zw = _init(_cname(), np.zeros([1, CH, 1, 1]))
    co = _init(_cname(), target)
    m = helper.make_node("Mul", ["input", zw.name], [_name()], name=_name())
    a = helper.make_node("Add", [m.output[0], co.name], ["output"], name=_name())
    return _build([m, a], [zw, co])


def _solve_colormap(d):
    """Position-independent color remap via 1x1 conv"""
    tr = d.get("train", [])
    if not tr:
        return None
    mapping = {}
    for ex in tr:
        h = len(ex["input"])
        w = len(ex["input"][0]) if h else 0
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        for r in range(min(h, GH)):
            for c in range(min(w, GW)):
                ic = np.argmax(oh_in[0, :, r, c])
                oc = np.argmax(oh_out[0, :, r, c])
                if oh_in[0, ic, r, c] < 0.5:
                    continue
                if ic in mapping:
                    if mapping[ic] != oc:
                        return None
                else:
                    mapping[ic] = oc
    if not mapping:
        return None
    for ex in d.get("train", []) + d.get("test", []):
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        h = len(ex["input"])
        w = len(ex["input"][0]) if h else 0
        for r in range(min(h, GH)):
            for c in range(min(w, GW)):
                ic = np.argmax(oh_in[0, :, r, c])
                oc = np.argmax(oh_out[0, :, r, c])
                if oh_in[0, ic, r, c] < 0.5:
                    continue
                exp = mapping.get(ic, ic)
                if exp != oc:
                    return None
    _reset()
    w_mat = np.zeros((CH, CH, 1, 1), dtype=np.float32)
    for ic, oc in mapping.items():
        w_mat[oc, ic, 0, 0] = 1.0
    if 0 not in mapping:
        w_mat[0, 0, 0, 0] = 1.0
    wi = _init(_cname(), w_mat)
    node = helper.make_node("Conv", ["input", wi.name], ["output"],
                            kernel_shape=[1, 1], pads=[0, 0, 0, 0], name=_name())
    return _build([node], [wi])


def _solve_transpose(d):
    tr = d.get("train", [])
    if not tr:
        return None
    for perm in [(0, 1, 3, 2), (0, 3, 2, 1), (0, 2, 1, 3),
                 (0, 3, 1, 2), (0, 2, 3, 1)]:
        ok = True
        for ex in tr[:3]:
            oh_in = grid2oh(ex["input"])
            oh_out = grid2oh(ex["output"])
            t = np.transpose(oh_in, perm)
            if not np.array_equal(t, oh_out):
                ok = False
                break
        if ok:
            _reset()
            node = helper.make_node("Transpose", ["input"], ["output"], perm=perm, name=_name())
            model = _build([node], [])
            if _verify_onnx(d, model, True):
                return model
    return None


def _solve_flip(d):
    """horizontal or vertical flip"""
    tr = d.get("train", [])
    if not tr:
        return None
    for axis in [3, 2]:
        ok = True
        for ex in tr[:3]:
            oh_in = grid2oh(ex["input"])
            oh_out = grid2oh(ex["output"])
            flipped = np.flip(oh_in, axis=axis).copy()
            if not np.array_equal(flipped, oh_out):
                ok = False
                break
        if ok:
            _reset()
            if axis == 3:
                starts = [0, 0, 0, 29]
                ends = [1, 10, 30, -30]
                steps = [1, 1, 1, -1]
            else:
                starts = [0, 0, 29, 0]
                ends = [1, 10, -30, 30]
                steps = [1, 1, -1, 1]
            si = _init(_cname(), np.array(starts, dtype=np.int64), [4])
            ei = _init(_cname(), np.array(ends, dtype=np.int64), [4])
            ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
            sti = _init(_cname(), np.array(steps, dtype=np.int64), [4])
            sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                                  ["output"], name=_name())
            model = _build([sn], [si, ei, ai, sti])
            if _verify_onnx(d, model, True):
                return model
    return None


def _solve_rotate(d):
    """90/180/270 rotation"""
    tr = d.get("train", [])
    if not tr:
        return None
    def rot90(g): return [list(row) for row in zip(*g[::-1])]
    def rot180(g): return [row[::-1] for row in g[::-1]]
    def rot270(g): return [list(row) for row in zip(*g)][::-1]

    for fn, perm in [(rot90, (0, 1, 3, 2)), (rot180, None), (rot270, None)]:
        ok = True
        for ex in tr[:3]:
            if fn(ex["input"]) != ex["output"]:
                ok = False
                break
        if ok:
            _reset()
            if perm:
                node = helper.make_node("Transpose", ["input"], ["output"], perm=perm, name=_name())
                model = _build([node], [])
            else:
                if fn == rot180:
                    # Flip both axes
                    s1 = helper.make_node("Slice", ["input"],
                                          [_name()],
                                          starts=[0,0,29,29], ends=[1,10,30,30],
                                          axes=[0,1,2,3], steps=[1,1,-1,-1],
                                          name=_name())
                    id_n = helper.make_node("Identity", [s1.output[0]], ["output"], name=_name())
                    model = _build([s1, id_n], [])
                else:
                    continue
            if _verify_onnx(d, model, True):
                return model
    return None


def _solve_crop(d):
    """Fixed crop"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h_in, w_in = len(ex0["input"]), len(ex0["input"][0])
    h_out, w_out = len(ex0["output"]), len(ex0["output"][0])
    if h_in == h_out and w_in == w_out:
        return None
    if h_out > h_in or w_out > w_in:
        return None
    oh_in0 = grid2oh(ex0["input"])
    oh_out0 = grid2oh(ex0["output"])
    found_offset = None
    for dr in range(h_in - h_out + 1):
        for dc in range(w_in - w_out + 1):
            cropped = oh_in0[:, :, dr:dr+h_out, dc:dc+w_out]
            if np.array_equal(cropped, oh_out0):
                found_offset = (dr, dc)
                break
        if found_offset:
            break
    if found_offset is None:
        return None
    dr, dc = found_offset
    for ex in tr:
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        cropped = oh_in[:, :, dr:dr+h_out, dc:dc+w_out]
        if not np.array_equal(cropped, oh_out):
            return None
    _reset()
    si = _init(_cname(), np.array([0, 0, dr, dc], dtype=np.int64), [4])
    ei = _init(_cname(), np.array([1, CH, dr+h_out, dc+w_out], dtype=np.int64), [4])
    ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                          ["sliced"], name=_name())
    pads = [0, 0, 0, 0, 0, 0, GH-h_out, GW-w_out]
    pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name())
    return _build([sn, pn], [si, ei, ai, sti])


def _solve_upscale(d):
    """Nearest-neighbor upscale"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h_in, w_in = len(ex0["input"]), len(ex0["input"][0])
    h_out, w_out = len(ex0["output"]), len(ex0["output"][0])
    if h_out <= h_in or w_out <= w_in:
        return None
    if h_out % h_in != 0 or w_out % w_in != 0:
        return None
    sh = h_out // h_in
    sw = w_out // w_in
    for ex in tr:
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        for r in range(h_out):
            for c in range(w_out):
                if not np.array_equal(oh_out[0, :, r, c], oh_in[0, :, r//sh, c//sw]):
                    return None
    _reset()
    cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
    ce = _init(_cname(), np.array([1, CH, h_in, w_in], dtype=np.int64), [4])
    ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                          ["cropped"], name=_name())
    scales = _init(_cname(), np.array([1.0, 1.0, float(sh), float(sw)], dtype=np.float32), [4])
    sn = helper.make_node("Resize", [cn.output[0], "", scales.name], ["resized"],
                          mode="nearest", name=_name())
    pads = [0, 0, 0, 0, 0, 0, GH-h_out, GW-w_out]
    if any(p > 0 for p in pads):
        pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                              pads=pads, mode="constant", value=0.0, name=_name())
        return _build([cn, sn, pn], [cs, ce, ca, cst, scales])
    idn = helper.make_node("Identity", [sn.output[0]], ["output"], name=_name())
    return _build([cn, sn, idn], [cs, ce, ca, cst, scales])


def _solve_tile(d):
    """Tile input to fill output"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h_in, w_in = len(ex0["input"]), len(ex0["input"][0])
    h_out, w_out = len(ex0["output"]), len(ex0["output"][0])
    if h_out <= h_in or w_out <= w_in:
        return None
    if h_out % h_in != 0 or w_out % w_in != 0:
        return None
    th = h_out // h_in
    tw = w_out // w_in
    for ex in tr:
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        h2, w2 = len(ex["input"]), len(ex["input"][0])
        for r in range(h_out):
            for c in range(w_out):
                if not np.array_equal(oh_out[0, :, r, c], oh_in[0, :, r % h2, c % w2]):
                    return None
    _reset()
    cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
    ce = _init(_cname(), np.array([1, CH, h_in, w_in], dtype=np.int64), [4])
    ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                          ["cropped"], name=_name())
    ri = _init(_cname(), np.array([1, 1, th, tw], dtype=np.int64), [4], dtype=np.int64)
    tn = helper.make_node("Tile", [cn.output[0], ri.name], ["tiled"], name=_name())
    pads = [0, 0, 0, 0, 0, 0, GH-h_out, GW-w_out]
    pn = helper.make_node("Pad", [tn.output[0]], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name())
    return _build([cn, tn, pn], [cs, ce, ca, cst, ri])


def _solve_spatial_gather(d):
    """Per-pixel gather: output[r,c] = input[sr,sc] or constant"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h_out = len(ex0["output"])
    w_out = len(ex0["output"][0]) if h_out else 0
    h_in = len(ex0["input"])
    w_in = len(ex0["input"][0]) if h_in else 0

    # All train examples must have same output size
    for ex in tr:
        if len(ex["output"]) != h_out or len(ex["output"][0]) != w_out:
            return None

    row_map = np.full((GH, GW), -1, dtype=np.int64)
    col_map = np.full((GH, GW), -1, dtype=np.int64)
    const_val = np.full((GH, GW), -1, dtype=np.int64)

    for r in range(h_out):
        for c in range(w_out):
            valid_sources = None
            sources_exist = False
            for ex in tr:
                inp = ex["input"]
                out = ex["output"]
                if r >= len(out) or c >= len(out[0]):
                    continue
                oc = out[r][c]
                if not (0 <= oc < CH):
                    valid_sources = set()
                    break
                sources = set()
                for ri, row in enumerate(inp):
                    for ci, v in enumerate(row):
                        if v == oc:
                            sources.add((ri, ci))
                if sources:
                    sources_exist = True
                if valid_sources is None:
                    valid_sources = sources
                else:
                    valid_sources &= sources

            if valid_sources is not None and valid_sources:
                ri, ci = next(iter(valid_sources))
                row_map[r, c] = ri
                col_map[r, c] = ci
            elif not sources_exist:
                const_val[r, c] = ex0["output"][r][c]
            else:
                return None

    # Check if identity
    is_identity = True
    for r in range(h_out):
        for c in range(w_out):
            if row_map[r, c] >= 0 and (row_map[r, c] != r or col_map[r, c] != c):
                is_identity = False
                break
            if const_val[r, c] >= 0:
                is_identity = False
                break
        if not is_identity:
            break
    if is_identity:
        return None

    # Verify on all examples
    for ex in tr + d.get("test", []):
        inp = ex["input"]
        out = ex["output"]
        h2 = len(inp)
        w2 = len(inp[0]) if h2 else 0
        for r in range(h_out):
            for c in range(w_out):
                if r >= len(out) or c >= len(out[0]):
                    continue
                if row_map[r, c] >= 0:
                    ri, ci = row_map[r, c], col_map[r, c]
                    if ri < h2 and ci < w2:
                        if inp[ri][ci] != out[r][c]:
                            return None
                elif const_val[r, c] >= 0:
                    if const_val[r, c] != out[r][c]:
                        return None

    _reset()
    flat_shape = _init(_cname(), np.array([1, CH, GH*GW], dtype=np.int64), [3])
    rn = helper.make_node("Reshape", ["input", flat_shape.name], ["flat"], name=_name())

    idx = np.zeros(GH*GW, dtype=np.int64)
    mask = np.zeros((1, CH, GH*GW), dtype=np.float32)
    const_oh = np.zeros((1, CH, GH*GW), dtype=np.float32)

    for r in range(h_out):
        for c in range(w_out):
            flat_idx = r * GW + c
            if row_map[r, c] >= 0:
                ri, ci = row_map[r, c], col_map[r, c]
                idx[flat_idx] = ri * GW + ci
                mask[0, :, flat_idx] = 1.0
            elif const_val[r, c] >= 0:
                cv = const_val[r, c]
                const_oh[0, cv, flat_idx] = 1.0
                mask[0, :, flat_idx] = 1.0

    ii = _init(_cname(), idx)
    gi = helper.make_node("Gather", [rn.output[0], ii.name], ["gathered"],
                          axis=2, name=_name())
    mi = _init(_cname(), mask)
    mn = helper.make_node("Mul", [gi.output[0], mi.name], ["masked"], name=_name())
    ci_init = _init(_cname(), const_oh)
    an = helper.make_node("Add", [mn.output[0], ci_init.name], ["flat_out"], name=_name())
    out_shape = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4])
    resh = helper.make_node("Reshape", [an.output[0], out_shape.name], ["output"], name=_name())

    model = _build([rn, gi, mn, an, resh], [flat_shape, ii, mi, ci_init, out_shape])
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_translate(d):
    """Same-size shift"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    for ex in tr:
        if len(ex["input"]) != h or len(ex["input"][0]) != w:
            return None
        if len(ex["output"]) != h or len(ex["output"][0]) != w:
            return None

    def find_shift(ex):
        inp, out = ex["input"], ex["output"]
        shifts = set()
        for r in range(h):
            for c in range(w):
                ic = inp[r][c]
                if ic == 0:
                    continue
                for ro in range(h):
                    for co in range(w):
                        if out[ro][co] == ic:
                            shifts.add((ro - r, co - c))
                            break
                    else:
                        continue
                    break
        return shifts

    shifts0 = find_shift(tr[0])
    if not shifts0:
        return None

    for dy, dx in sorted(shifts0):
        if dy == 0 and dx == 0:
            continue
        ok = True
        for ex in tr:
            inp, out = ex["input"], ex["output"]
            for r in range(h):
                for c in range(w):
                    sr, sc = r - dy, c - dx
                    expected = inp[sr][sc] if 0 <= sr < h and 0 <= sc < w else 0
                    if out[r][c] != expected:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            _reset()
            if dy >= 0:
                s_r, e_r = 0, h - dy
                p_top, p_bot = dy, 0
            else:
                s_r, e_r = -dy, h
                p_top, p_bot = 0, -dy
            if dx >= 0:
                s_c, e_c = 0, w - dx
                p_left, p_right = dx, 0
            else:
                s_c, e_c = -dx, w
                p_left, p_right = 0, -dx
            si = _init(_cname(), np.array([0, 0, s_r, s_c], dtype=np.int64), [4])
            ei = _init(_cname(), np.array([1, CH, e_r, e_c], dtype=np.int64), [4])
            ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
            sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
            sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                                  ["sliced"], name=_name())
            pads = [0, 0, p_top, p_left, 0, 0, p_bot, p_right]
            pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                                  pads=pads, mode="constant", value=0.0, name=_name())
            model = _build([sn, pn], [si, ei, ai, sti])
            if _verify_onnx(d, model, True):
                return model
    return None


def _solve_block_downscale(d):
    """Block downscale: output[r,c] = aggregate(input[r*k:(r+1)*k, c*k:(c+1)*k])"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h_in, w_in = len(ex0["input"]), len(ex0["input"][0])
    h_out, w_out = len(ex0["output"]), len(ex0["output"][0])
    if h_out >= h_in or w_out >= w_in:
        return None
    if h_in % h_out != 0 or w_in % w_out != 0:
        return None
    kh = h_in // h_out
    kw = w_in // w_out
    if kh < 2 or kw < 2:
        return None
    for mode in ["avg", "max", "min"]:
        ok = True
        for ex in tr:
            inp, out = ex["input"], ex["output"]
            for r in range(h_out):
                for c in range(w_out):
                    block = [inp[r*kh+dr][c*kw+dc] for dr in range(kh) for dc in range(kw)]
                    if mode == "avg":
                        expected = round(sum(block) / len(block))
                    elif mode == "max":
                        expected = max(block)
                    else:
                        expected = min(block)
                    if out[r][c] != expected:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            _reset()
            cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
            ce = _init(_cname(), np.array([1, CH, h_in, w_in], dtype=np.int64), [4])
            ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
            cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
            cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                                  ["cropped"], name=_name())
            if mode == "avg":
                pn = helper.make_node("AveragePool", [cn.output[0]], ["pooled"],
                                      kernel_shape=[kh, kw], strides=[kh, kw], name=_name())
                nodes = [cn, pn]
            elif mode == "max":
                pn = helper.make_node("MaxPool", [cn.output[0]], ["pooled"],
                                      kernel_shape=[kh, kw], strides=[kh, kw], name=_name())
                nodes = [cn, pn]
            else:
                neg1 = helper.make_node("Neg", [cn.output[0]], ["neg1"], name=_name())
                mp = helper.make_node("MaxPool", [neg1.output[0]], ["mp"],
                                      kernel_shape=[kh, kw], strides=[kh, kw], name=_name())
                neg2 = helper.make_node("Neg", [mp.output[0]], ["pooled"], name=_name())
                nodes = [cn, neg1, mp, neg2]
            pads = [0, 0, 0, 0, 0, 0, GH-h_out, GW-w_out]
            if any(p > 0 for p in pads):
                pad = helper.make_node("Pad", [nodes[-1].output[0]], ["output"],
                                       pads=pads, mode="constant", value=0.0, name=_name())
                nodes.append(pad)
            else:
                idn = helper.make_node("Identity", [nodes[-1].output[0]], ["output"], name=_name())
                nodes.append(idn)
            model = _build(nodes, [cs, ce, ca, cst])
            if _verify_onnx(d, model, True):
                return model
    return None


def _solve_downscale_crop(d):
    """crop to bbox THEN downscale"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h_in, w_in = len(ex0["input"]), len(ex0["input"][0])
    h_out, w_out = len(ex0["output"]), len(ex0["output"][0])
    if h_out >= h_in or w_out >= w_in:
        return None
    # Find consistent bbox
    offsets = set()
    for ex in tr:
        oh = grid2oh(ex["input"])
        active = oh[0]
        spatial = np.any(active != 0, axis=0)
        row_mask = np.any(spatial, axis=1)
        col_mask = np.any(spatial, axis=0)
        if not np.any(row_mask) or not np.any(col_mask):
            return None
        r1 = int(np.argmax(row_mask))
        r2 = GH - 1 - int(np.argmax(row_mask[::-1]))
        c1 = int(np.argmax(col_mask))
        c2 = GW - 1 - int(np.argmax(col_mask[::-1]))
        offsets.add((r1, c1, r2, c2))
    if len(offsets) != 1:
        return None
    r1, c1, r2, c2 = offsets.pop()
    crop_h = r2 - r1 + 1
    crop_w = c2 - c1 + 1
    if crop_h % h_out != 0 or crop_w % w_out != 0:
        return None
    kh = crop_h // h_out
    kw = crop_w // w_out
    if kh < 2 or kw < 2:
        return None
    for mode in ["avg", "max"]:
        ok = True
        for ex in tr:
            oh_in = grid2oh(ex["input"])
            oh_out = grid2oh(ex["output"])
            cropped = oh_in[:, :, r1:r2+1, c1:c2+1]
            for r in range(h_out):
                for c in range(w_out):
                    block = [cropped[0, ch, r*kh+dr, c*kw+dc] for ch in range(CH) for dr in range(kh) for dc in range(kw)]
                    if mode == "avg":
                        pred = np.argmax([sum(block[ch::CH]) for ch in range(CH)])
                    else:
                        pred = np.argmax([max(block[ch::CH]) for ch in range(CH)])
                    if pred != np.argmax(oh_out[0, :, r, c]):
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            _reset()
            si = _init(_cname(), np.array([0, 0, r1, c1], dtype=np.int64), [4])
            ei = _init(_cname(), np.array([1, CH, r2+1, c2+1], dtype=np.int64), [4])
            ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
            sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
            cn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                                  ["cropped"], name=_name())
            if mode == "avg":
                pn = helper.make_node("AveragePool", [cn.output[0]], ["pooled"],
                                      kernel_shape=[kh, kw], strides=[kh, kw], name=_name())
            else:
                pn = helper.make_node("MaxPool", [cn.output[0]], ["pooled"],
                                      kernel_shape=[kh, kw], strides=[kh, kw], name=_name())
            pads = [0, 0, 0, 0, 0, 0, GH-h_out, GW-w_out]
            padn = helper.make_node("Pad", [pn.output[0]], ["output"],
                                    pads=pads, mode="constant", value=0.0, name=_name())
            model = _build([cn, pn, padn], [si, ei, ai, sti])
            if _verify_onnx(d, model, True):
                return model
    return None


def _solve_bbox_crop(d):
    """crop to bounding box"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h_in, w_in = len(ex0["input"]), len(ex0["input"][0])
    h_out, w_out = len(ex0["output"]), len(ex0["output"][0])
    if h_out >= h_in or w_out >= w_in:
        return None
    offsets = set()
    for ex in tr:
        inp = ex['input']
        h, w = len(inp), len(inp[0])
        rows_with = set()
        cols_with = set()
        for r in range(h):
            for c in range(w):
                if inp[r][c] != 0:
                    rows_with.add(r)
                    cols_with.add(c)
        if not rows_with or not cols_with:
            return None
        r1 = min(rows_with)
        r2 = max(rows_with)
        c1 = min(cols_with)
        c2 = max(cols_with)
        offsets.add((r1, c1, r2, c2))
    if len(offsets) != 1:
        return None
    r1, c1, r2, c2 = offsets.pop()
    if r2-r1+1 != h_out or c2-c1+1 != w_out:
        return None
    ok = True
    for ex in tr:
        inp = ex['input']
        out = ex['output']
        for r in range(h_out):
            for c in range(w_out):
                if inp[r1+r][c1+c] != out[r][c]:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            break
    if not ok:
        return None
    _reset()
    si = _init(_cname(), np.array([0, 0, r1, c1], dtype=np.int64), [4])
    ei = _init(_cname(), np.array([1, CH, r2+1, c2+1], dtype=np.int64), [4])
    ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                          ["cropped"], name=_name())
    pads = [0, 0, 0, 0, 0, 0, GH-h_out, GW-w_out]
    pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name())
    model = _build([sn, pn], [si, ei, ai, sti])
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_pos_colormap(d):
    """per-position colormap via LUT"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h0 = len(ex0["input"])
    w0 = len(ex0["input"][0])
    for ex in tr:
        if len(ex["input"]) != h0 or len(ex["input"][0]) != w0:
            return None
        if len(ex["output"]) != h0 or len(ex["output"][0]) != w0:
            return None

    pos_luts = [{} for _ in range(h0 * w0)]
    for ex in tr:
        for r in range(h0):
            for c in range(w0):
                ic = ex["input"][r][c]
                oc = ex["output"][r][c]
                idx = r * w0 + c
                if ic in pos_luts[idx]:
                    if pos_luts[idx][ic] != oc:
                        return None
                else:
                    pos_luts[idx][ic] = oc

    ref = pos_luts[0]
    is_global = all(m == ref for m in pos_luts)
    if is_global:
        return None

    for ex in d.get("test", []) + d.get("arc-gen", []):
        for r in range(h0):
            for c in range(w0):
                ic = ex["input"][r][c]
                oc = ex["output"][r][c]
                idx = r * w0 + c
                expected = pos_luts[idx].get(ic, ic)
                if expected != oc:
                    return None

    _reset()
    N = h0 * w0
    lut_data = np.zeros(N * CH, dtype=np.int64)
    for idx in range(N):
        for ic in range(CH):
            lut_data[idx * CH + ic] = pos_luts[idx].get(ic, ic)

    lut_init = _init(_cname(), lut_data, [N * CH])
    am = helper.make_node("ArgMax", ["input"], ["am_out"], axis=1, keepdims=0, name=_name())
    ca = helper.make_node("Cast", [am.output[0]], ["idx_i64"], to=TensorProto.INT64, name=_name())
    flat_shape = _init(_cname(), np.array([N], dtype=np.int64), [1])
    fn = helper.make_node("Reshape", [ca.output[0], flat_shape.name], ["flat"], name=_name())
    arange_data = np.arange(N, dtype=np.int64) * CH
    arange_init = _init(_cname(), arange_data, [N])
    idx_n = helper.make_node("Add", [arange_init.name, fn.output[0]], ["lookup_idx"], name=_name())
    gn = helper.make_node("Gather", [lut_init.name, idx_n.output[0]], ["gathered"], axis=0, name=_name())
    out_shape = _init(_cname(), np.array([1, 1, N], dtype=np.int64), [3])
    rn = helper.make_node("Reshape", [gn.output[0], out_shape.name], ["idx_3d"], name=_name())
    depth = _init(_cname(), np.array([CH], dtype=np.int64), [1])
    vals = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2])
    oh = helper.make_node("OneHot", [rn.output[0], depth.name, vals.name],
                          ["oh_raw"], axis=1, name=_name())
    final_shape = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4])
    resh = helper.make_node("Reshape", [oh.output[0], final_shape.name], ["output"], name=_name())

    model = _build([am, ca, fn, idx_n, gn, rn, oh, resh],
                   [lut_init, flat_shape, arange_init, depth, vals, final_shape])
    if _verify_onnx(d, model, True):
        return model
    return None


def _solve_kronecker(d):
    """Kronecker product: out[r*sh+k, c*sw+l] = inp[r,c] * inp[k,l]"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h_in = len(ex0["input"])
    w_in = len(ex0["input"][0])
    h_out = len(ex0["output"])
    w_out = len(ex0["output"][0])
    if h_out % h_in != 0 or w_out % w_in != 0:
        return None
    if h_out == h_in or w_out == w_in:
        return None
    sh = h_out // h_in
    sw = w_out // w_in

    ok = True
    for ex in tr + d.get("test", []):
        inp, out = ex["input"], ex["output"]
        for r in range(h_in):
            for c in range(w_in):
                for k in range(sh):
                    for l in range(sw):
                        if out[r*sh+k][c*sw+l] != inp[r][c] * inp[k][l]:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            break

    if ok:
        _reset()
        cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
        ce = _init(_cname(), np.array([1, CH, h_in, w_in], dtype=np.int64), [4])
        ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
        cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
        sn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                              ["sliced"], name=_name())
        rep = _init(_cname(), np.array([1, 1, sh, sw], dtype=np.int64), [4])
        tn = helper.make_node("Tile", [sn.output[0], rep.name], ["tiled"], name=_name())
        # Also tile input as pattern
        rep2 = _init(_cname(), np.array([1, 1, h_in, w_in], dtype=np.int64), [4])
        tn2 = helper.make_node("Tile", [sn.output[0], rep2.name], ["pat_tiled"], name=_name())
        mn = helper.make_node("Mul", [tn.output[0], tn2.output[0]], ["multiplied"], name=_name())
        pads = [0, 0, 0, 0, 0, 0, GH - h_out, GW - w_out]
        if any(p > 0 for p in pads):
            pn = helper.make_node("Pad", [mn.output[0]], ["output"],
                                  pads=pads, mode="constant", value=0.0, name=_name())
            model = _build([sn, tn, tn2, mn, pn], [cs, ce, ca, cst, rep, rep2])
        else:
            osi = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
            oei = _init(_cname(), np.array([1, CH, h_out, w_out], dtype=np.int64), [4])
            oai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
            ost = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
            osn = helper.make_node("Slice", [mn.output[0], osi.name, oei.name, oai.name, ost.name],
                                   ["output"], name=_name())
            model = _build([sn, tn, tn2, mn, osn], [cs, ce, ca, cst, rep, rep2, osi, oei, oai, ost])
        if _verify_onnx(d, model, True):
            return model
    return None


def _solve_erosion_dilation(d):
    """morphological erosion or dilation"""
    tr = d.get("train", [])
    if not tr:
        return None
    ex0 = tr[0]
    h0 = len(ex0["input"])
    w0 = len(ex0["input"][0])
    for ex in tr:
        if len(ex["input"]) != h0 or len(ex["input"][0]) != w0:
            return None
        if len(ex["output"]) != h0 or len(ex["output"][0]) != w0:
            return None
    for mode in ["erode", "dilate"]:
        for ks in [3, 5, 7]:
            ok = True
            for ex in tr[:3]:
                inp = ex["input"]
                out = ex["output"]
                pad = ks // 2
                for r in range(h0):
                    for c in range(w0):
                        neighbors = []
                        for dr in range(-pad, pad+1):
                            for dc in range(-pad, pad+1):
                                nr, nc = r+dr, c+dc
                                if 0 <= nr < h0 and 0 <= nc < w0:
                                    neighbors.append(inp[nr][nc])
                        expected = min(neighbors) if mode == "erode" else max(neighbors)
                        if out[r][c] != expected:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                _reset()
                if mode == "dilate":
                    pn = helper.make_node("MaxPool", ["input"], ["output"],
                                          kernel_shape=[ks, ks], strides=[1, 1],
                                          pads=[ks//2]*4, name=_name())
                    model = _build([pn], [])
                else:
                    neg1 = helper.make_node("Neg", ["input"], ["neg1"], name=_name())
                    mp = helper.make_node("MaxPool", [neg1.output[0]], ["mp"],
                                          kernel_shape=[ks, ks], strides=[1, 1],
                                          pads=[ks//2]*4, name=_name())
                    neg2 = helper.make_node("Neg", [mp.output[0]], ["output"], name=_name())
                    model = _build([neg1, mp, neg2], [])
                if _verify_onnx(d, model, True):
                    return model
    return None


# ══════════════════════════════════════════════════════════════════════════
# GENERIC LEARNED CONV (fallback)
# ══════════════════════════════════════════════════════════════════════════

def _softmax(x, axis=-1):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)

def _cross_entropy(pred, target):
    p = np.clip(pred, 1e-15, 1.0)
    return -np.mean(np.sum(target * np.log(p), axis=-1))

def _refine_lstsq(W, X, Y, lr=1e-2, steps=200):
    din, dout = W.shape
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_W = W.copy()
    best_loss = float("inf")
    for epoch in range(steps):
        t += 1
        logits = X @ W
        probs = _softmax(logits, axis=1)
        loss = _cross_entropy(probs, Y)
        grad = X.T @ (probs - Y) / X.shape[0]
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        W -= lr * m_hat / (np.sqrt(v_hat) + eps)
        if loss < best_loss:
            best_loss = loss
            best_W = W.copy()
    return best_W

def _extract_patches(task, ks, use_coords=False):
    pad = ks // 2
    X_rows, Y_rows = [], []
    for ex in task.get("train", []):
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        h_in = len(ex["input"])
        w_in = len(ex["input"][0]) if h_in else 0
        h_out = len(ex["output"])
        w_out = len(ex["output"][0]) if h_out else 0
        for r in range(h_out):
            for c in range(w_out):
                oc = np.argmax(oh_out[0, :, r, c])
                if oh_out[0, oc, r, c] < 0.5:
                    continue
                patch = np.zeros((CH, ks, ks), dtype=np.float32)
                for ci2 in range(CH):
                    for kr in range(ks):
                        for kc in range(ks):
                            sr, sc = r + kr - pad, c + kc - pad
                            if 0 <= sr < h_in and 0 <= sc < w_in:
                                patch[ci2, kr, kc] = oh_in[0, ci2, sr, sc]
                flat = patch.flatten()
                if use_coords:
                    flat = np.append(flat, [r / max(h_out, 1), c / max(w_out, 1)])
                X_rows.append(flat)
                y = np.zeros(CH, dtype=np.float32)
                y[oc] = 1.0
                Y_rows.append(y)
    if not X_rows:
        return None, None
    return np.array(X_rows, dtype=np.float32), np.array(Y_rows, dtype=np.float32)

def _build_onnx_conv(w_conv, ks):
    _reset()
    wi = _init(_cname(), w_conv)
    cn = helper.make_node("Conv", ["input", wi.name], ["raw"],
                          kernel_shape=[ks, ks], pads=[ks//2]*4, name=_name())
    am = helper.make_node("ArgMax", ["raw"], ["idx"], axis=1, keepdims=0, name=_name())
    depth = _init(_cname(), np.array([CH], dtype=np.int64), [1])
    vals = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2])
    oh = helper.make_node("OneHot", [am.output[0], depth.name, vals.name],
                          ["oh_out"], axis=1, name=_name())
    pn = helper.make_node("Identity", [oh.output[0]], ["output"], name=_name())
    return _build([cn, am, oh, pn], [wi, depth, vals])

def _solve_learned_conv(d):
    """Learned conv fallback"""
    for ks in [1, 3, 5, 7, 9, 11, 13]:
        X, Y = _extract_patches(d, ks, False)
        if X is None or X.shape[1] > 30000:
            continue
        try:
            W, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        Y_pred = X @ W
        pred_cls = np.argmax(Y_pred, axis=1)
        true_cls = np.argmax(Y, axis=1)
        if not np.array_equal(pred_cls, true_cls):
            continue
        w_conv = W.T.reshape(CH, CH, ks, ks).astype(np.float32)
        model = _build_onnx_conv(w_conv, ks)
        if _verify_onnx(d, model, False):
            return model
    return None


# ══════════════════════════════════════════════════════════════════════════
# BATCH_SOLVERS dict
# ══════════════════════════════════════════════════════════════════════════

def _make_solver(task_num):
    """Return a lambda that loads the task and tries solvers"""
    def solver():
        fp = os.path.join(TASK_DIR, f"task{task_num:03d}.json")
        with open(fp) as f:
            d = json.load(f)
        return _try_all(d, task_num)
    return solver

def _try_all(d, task_num):
    """Try all solvers in order, return first that works"""
    _reset()

    # Task-specific solvers first (highest confidence)
    specific = {
        1: _solve_task001,
        2: _solve_task002,
        3: _solve_task003,
        4: _solve_task004,
        5: _solve_task005,
        8: _solve_task008,
        10: _solve_task010,
        11: _solve_task011,
        14: _solve_task014,
        15: _solve_task015,
        16: _solve_task016,
    }

    # Generic solvers (in order of specificity)
    generic = [
        _solve_identity,
        _solve_constant,
        _solve_colormap,
        _solve_pos_colormap,
        _solve_transpose,
        _solve_flip,
        _solve_rotate,
        _solve_crop,
        _solve_upscale,
        _solve_tile,
        _solve_kronecker,
        _solve_translate,
        _solve_bbox_crop,
        _solve_block_downscale,
        _solve_downscale_crop,
        _solve_erosion_dilation,
        _solve_spatial_gather,
        _solve_learned_conv,
    ]

    # Try task-specific first
    if task_num in specific:
        try:
            _reset()
            model = specific[task_num](d)
            if model is not None:
                return model
        except Exception:
            pass

    # Then try all generic
    for fn in generic:
        try:
            _reset()
            model = fn(d)
            if model is not None:
                return model
        except Exception:
            pass

    # Default: identity
    _reset()
    node = helper.make_node("Identity", ["input"], ["output"], name=_name())
    return _build([node], [])


# Build the dict
BATCH_SOLVERS = {}
for _i in range(1, 51):
    BATCH_SOLVERS[_i] = _make_solver(_i)


# ── main ──────────────────────────────────────────────────────────────

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=None, help="comma-separated task numbers")
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--output-dir", default="neurogolf/results/submission")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    nums = [int(x) for x in args.tasks.split(",")] if args.tasks else list(range(1, 51))

    solved, unsolved = 0, 0
    dist = defaultdict(int)

    for n in nums:
        _reset()
        try:
            model = BATCH_SOLVERS[n]()
            path = os.path.join(args.output_dir, f"task{n:03d}.onnx")
            onnx.save(model, path)
            # Check if it's identity
            is_id = any(nop.op_type == "Identity" for nop in model.graph.node)
            if is_id:
                dist["identity/default"] += 1
                unsolved += 1
            else:
                dist["solved"] += 1
                solved += 1
            if args.verbose:
                print(f"  task{n:03d}: {'solved' if not is_id else 'default'}")
        except Exception as e:
            unsolved += 1
            dist["error"] += 1
            if args.verbose:
                print(f"  task{n:03d}: error: {e}")

    print(f"\nsolved: {solved}/{len(nums)}  |  default: {unsolved}/{len(nums)}")
    for k, v in sorted(dist.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
