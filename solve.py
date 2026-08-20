#!/usr/bin/env python3
"""
neurogolf solver
~~~~~~~~~~~~~~~~
builds tiny onnx nets that solve arc-agi tasks.
each task gets its own .onnx file, all 400 go into submission.zip.

usage:
    python solve.py                        # solve all 400
    python solve.py --tasks 1,2,3          # solve specific ones
    python solve.py --verbose              # print what's happening
    python solve.py --zip                  # create submission.zip after
"""

import json, os, sys, math, tempfile, zipfile
from pathlib import Path
from collections import Counter

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime

# ── constants ──────────────────────────────────────────────────────────
CH = 10          # colour channels
GH, GW = 30, 30  # grid dimensions (max)
SHAPE = [1, CH, GH, GW]
OPSET = 10
IR_VER = 10


# ── grid helpers ───────────────────────────────────────────────────────

def grid2oh(grid):
    """grid (list of lists of ints) -> one-hot [1,10,30,30]"""
    t = np.zeros((1, CH, GH, GW), dtype=np.float32)
    h, w = len(grid), len(grid[0]) if grid else 0
    for r in range(min(h, GH)):
        for c in range(min(w, GW)):
            v = grid[r][c]
            if 0 <= v < CH:
                t[0, v, r, c] = 1.0
    return t


def oh2grid(t):
    """one-hot [1,10,30,30] -> grid (list of lists)"""
    t = (t > 0.5).astype(np.float32)
    grid = []
    for r in range(GH):
        row = []
        for c in range(GW):
            chs = [ch for ch in range(CH) if t[0, ch, r, c] == 1.0]
            row.append(chs[0] if chs else 0)
        grid.append(row)
    # trim trailing zero rows
    while grid and all(v == 0 for v in grid[-1]):
        grid.pop()
    # trim trailing zero cols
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


# ── op helpers (where, compare, arithmetic, gathernd) ─────────────────

def _where(cond, x, y):
    """Where(cond, x, y) — element-wise conditional. All float32."""
    n = _name()
    return helper.make_node("Where", [cond, x, y], [n], name=n), n

def _equal(a, b):
    """Equal(a, b) → float32 0/1 mask."""
    n = _name()
    en = helper.make_node("Equal", [a, b], [n], name=n)
    cn = _name()
    cast = helper.make_node("Cast", [en.output[0]], [cn], to=TensorProto.FLOAT, name=cn)
    return [en, cast], cn

def _greater(a, b):
    """Greater(a, b) → float32 0/1 mask."""
    n = _name()
    gn = helper.make_node("Greater", [a, b], [n], name=n)
    cn = _name()
    cast = helper.make_node("Cast", [gn.output[0]], [cn], to=TensorProto.FLOAT, name=cn)
    return [gn, cast], cn

def _less(a, b):
    """Less(a, b) → float32 0/1 mask."""
    n = _name()
    ln = helper.make_node("Less", [a, b], [n], name=n)
    cn = _name()
    cast = helper.make_node("Cast", [ln.output[0]], [cn], to=TensorProto.FLOAT, name=cn)
    return [ln, cast], cn

def _greater_equal(a, b):
    """GreaterOrEqual(a, b) → float32 0/1 mask. Uses Not(Less) for opset 10 compat."""
    n = _name()
    ln = helper.make_node("Less", [a, b], [n], name=n)
    nn = _name()
    notn = helper.make_node("Not", [ln.output[0]], [nn], name=nn)
    cn = _name()
    cast = helper.make_node("Cast", [notn.output[0]], [cn], to=TensorProto.FLOAT, name=cn)
    return [ln, notn, cast], cn

def _less_equal(a, b):
    """LessOrEqual(a, b) → float32 0/1 mask. Uses Not(Greater) for opset 10 compat."""
    n = _name()
    gn = helper.make_node("Greater", [a, b], [n], name=n)
    nn = _name()
    notn = helper.make_node("Not", [gn.output[0]], [nn], name=nn)
    cn = _name()
    cast = helper.make_node("Cast", [notn.output[0]], [cn], to=TensorProto.FLOAT, name=cn)
    return [gn, notn, cast], cn

def _sub(a, b):
    """Sub(a, b)."""
    n = _name()
    return helper.make_node("Sub", [a, b], [n], name=n), n

def _abs(a):
    """Abs(a)."""
    n = _name()
    return helper.make_node("Abs", [a], [n], name=n), n

def _elem_max(a, b):
    """Element-wise Max(a, b)."""
    n = _name()
    return helper.make_node("Max", [a, b], [n], name=n), n

def _elem_min(a, b):
    """Element-wise Min(a, b)."""
    n = _name()
    return helper.make_node("Min", [a, b], [n], name=n), n

def _mod(a, b):
    """Mod(a, b)."""
    n = _name()
    return helper.make_node("Mod", [a, b], [n], name=n), n

def _floor_div(a, b):
    """FloorDiv(a, b)."""
    n = _name()
    return helper.make_node("Div", [a, b], [n], name=n), n

def _gather_nd(data, indices):
    """GatherND(data, indices) — multi-dim indexing."""
    n = _name()
    return helper.make_node("GatherND", [data, indices], [n], name=n), n

def _reduce_max(a, axes, keepdims=False):
    """ReduceMax along axes."""
    n = _name()
    return helper.make_node("ReduceMax", [a], [n], axes=axes, keepdims=keepdims, name=n), n, None

def _reduce_min(a, axes, keepdims=False):
    """ReduceMin along axes."""
    n = _name()
    ax = _init(_cname(), np.array(axes, dtype=np.int64), [len(axes)])
    return helper.make_node("ReduceMin", [a, ax.name], [n], keepdims=keepdims, name=n), n, ax

def _concat(tensors, axis):
    """Concat tensors along axis."""
    n = _name()
    return helper.make_node("Concat", tensors + [_init(_cname(), np.array(axis, dtype=np.int64), [1]).name],
                            [n], axis=axis, name=n), n

def _not(a):
    """Not(a) — logical not on float32 0/1."""
    n = _name()
    return helper.make_node("Not", [a], [n], name=n), n

def _and(a, b):
    """And(a, b)."""
    n = _name()
    return helper.make_node("And", [a, b], [n], name=n), n

def _or(a, b):
    """Or(a, b)."""
    n = _name()
    return helper.make_node("Or", [a, b], [n], name=n), n


# ── analytical solvers ────────────────────────────────────────────────

def _try_identity(task):
    """check if input == output for all examples"""
    for ex in task.get("train", []) + task.get("test", []):
        if ex["input"] != ex["output"]:
            return None
    # also spot-check arc-gen
    for ex in task.get("arc-gen", [])[:10]:
        if ex["input"] != ex["output"]:
            return None
    _reset()
    node = helper.make_node("Identity", ["input"], ["output"], name=_name())
    return _build([node], [])


def _try_constant(task):
    """check if all outputs are the same grid"""
    outs = set()
    for ex in task.get("train", []) + task.get("test", []):
        outs.add(json.dumps(ex["output"]))
    for ex in task.get("arc-gen", [])[:10]:
        outs.add(json.dumps(ex["output"]))
    if len(outs) != 1:
        return None
    target = grid2oh(task["train"][0]["output"])
    _reset()
    zw = _init(_cname(), np.zeros([1, CH, 1, 1]))
    co = _init(_cname(), target)
    m = helper.make_node("Mul", ["input", zw.name], [_name()], name=_name())
    a = helper.make_node("Add", [m.output[0], co.name], ["output"], name=_name())
    return _build([m, a], [zw, co])


def _try_colormap(task):
    """per-pixel colour remap (position-independent). 1x1 conv."""
    mapping = {}
    for ex in task.get("train", []):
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
    # verify on all train+test
    for ex in task.get("train", []) + task.get("test", []):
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


def _try_transpose(task):
    """out == inp.T"""
    for perm in [(0, 1, 3, 2), (0, 3, 2, 1), (0, 2, 1, 3),
                 (0, 1, 3, 2), (0, 3, 1, 2), (0, 2, 3, 1)]:
        ok = True
        for ex in task.get("train", [])[:3]:
            oh_in = grid2oh(ex["input"])
            oh_out = grid2oh(ex["output"])
            t = np.transpose(oh_in, perm)
            if not np.array_equal(t, oh_out):
                ok = False
                break
        if ok:
            _reset()
            node = helper.make_node("Transpose", ["input"], ["output"], perm=perm, name=_name())
            return _build([node], [])
    return None


def _check_flip_axis(task, axis):
    """check if all train+test examples follow a flip along axis (2=v, 3=h).
    Returns (h, w) of content if True, else None."""
    inps = task.get("train", []) + task.get("test", [])
    if not inps:
        return None
    h = len(inps[0]["input"])
    w = len(inps[0]["input"][0])
    for ex in inps:
        inp, out = ex["input"], ex["output"]
        if len(inp) != h or len(inp[0]) != w:
            return None
        if len(out) != h or len(out[0]) != w:
            return None
        oh_in = grid2oh(inp)
        oh_out = grid2oh(out)
        flipped = np.flip(oh_in[:, :, :h, :w], axis=axis).copy()
        if not np.array_equal(flipped, oh_out[:, :, :h, :w]):
            return None
    return (h, w)


def _build_flip_onnx(axis, h, w):
    """build a flip ONNX model. axis=3 for h, axis=2 for v. Crops content first."""
    _reset()
    nodes = []
    inits = []
    # crop content
    cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
    ce = _init(_cname(), np.array([1, CH, h, w], dtype=np.int64), [4])
    ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                          ["cropped"], name=_name())
    inits.extend([cs, ce, ca, cst])
    nodes.append(cn)
    # flip along the axis (on the cropped content)
    if axis == 3:
        starts = [0, 0, 0, w-1]
        ends = [1, CH, h, -w-1]
    else:
        starts = [0, 0, h-1, 0]
        ends = [1, CH, -h-1, w]
    steps = [1, 1, 1, 1]
    steps[axis] = -1
    si = _init(_cname(), np.array(starts, dtype=np.int64), [4])
    ei = _init(_cname(), np.array(ends, dtype=np.int64), [4])
    ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    sti = _init(_cname(), np.array(steps, dtype=np.int64), [4])
    inits.extend([si, ei, ai, sti])
    sn = helper.make_node("Slice", [cn.output[0], si.name, ei.name, ai.name, sti.name],
                          ["flipped"], name=_name())
    nodes.append(sn)
    # pad to full size
    pads = [0, 0, 0, 0, 0, GH-h, 0, GW-w]
    pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name())
    nodes.append(pn)
    return _build(nodes, inits)


def _try_flip(task):
    """horizontal or vertical flip. Handles variable-sized examples."""
    dims = _check_flip_axis(task, 3)
    if dims:
        return _build_flip_onnx(3, dims[0], dims[1])
    dims = _check_flip_axis(task, 2)
    if dims:
        return _build_flip_onnx(2, dims[0], dims[1])
    return None


def _try_rotate(task):
    """90/180/270 rotation"""
    def _rot90(g):
        return [list(row) for row in zip(*g[::-1])]
    def _rot180(g):
        return [row[::-1] for row in g[::-1]]
    def _rot270(g):
        return [list(row) for row in zip(*g)][::-1]

    for fn, label in [(_rot90, 90), (_rot180, 180), (_rot270, 270)]:
        ok = True
        for ex in task.get("train", [])[:3]:
            if fn(ex["input"]) != ex["output"]:
                ok = False
                break
        if ok:
            _reset()
            nodes = []
            inits = []
            inps = task.get("train", [])
            h, w = len(inps[0]["input"]), len(inps[0]["input"][0])
            if label == 90:
                # crop content -> transpose -> flip height -> pad
                cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
                ce = _init(_cname(), np.array([1, CH, h, w], dtype=np.int64), [4])
                ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
                cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
                cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                                      ["cropped"], name=_name())
                inits.extend([cs, ce, ca, cst])
                nodes.append(cn)
                tn = helper.make_node("Transpose", [cn.output[0]], [_name()], perm=[0, 1, 3, 2], name=_name())
                nodes.append(tn)
                # After transpose: shape is [1, CH, w, h]. Flip axis 2 (now has size w)
                si = _init(_cname(), np.array([0, 0, w-1, 0], dtype=np.int64), [4])
                ei = _init(_cname(), np.array([1, CH, -w-1, h], dtype=np.int64), [4])
                ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
                sti = _init(_cname(), np.array([1, 1, -1, 1], dtype=np.int64), [4])
                inits.extend([si, ei, ai, sti])
                sn = helper.make_node("Slice",
                                      [tn.output[0], si.name, ei.name, ai.name, sti.name],
                                      ["rotated"], name=_name())
                nodes.append(sn)
                pads = [0, 0, 0, 0, 0, GH-h, 0, GW-w]
                pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                                      pads=pads, mode="constant", value=0.0, name=_name())
                nodes.append(pn)
            elif label == 180:
                cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
                ce = _init(_cname(), np.array([1, CH, h, w], dtype=np.int64), [4])
                ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
                cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
                cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                                      ["cropped"], name=_name())
                inits.extend([cs, ce, ca, cst])
                nodes.append(cn)
                si = _init(_cname(), np.array([0, 0, h-1, w-1], dtype=np.int64), [4])
                ei = _init(_cname(), np.array([1, CH, -h-1, -w-1], dtype=np.int64), [4])
                ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
                sti = _init(_cname(), np.array([1, 1, -1, -1], dtype=np.int64), [4])
                inits.extend([si, ei, ai, sti])
                sn = helper.make_node("Slice",
                                      [cn.output[0], si.name, ei.name, ai.name, sti.name],
                                      ["rotated"], name=_name())
                nodes.append(sn)
                pads = [0, 0, 0, 0, 0, GH-h, 0, GW-w]
                pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                                      pads=pads, mode="constant", value=0.0, name=_name())
                nodes.append(pn)
            elif label == 270:
                cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
                ce = _init(_cname(), np.array([1, CH, h, w], dtype=np.int64), [4])
                ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
                cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
                cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                                      ["cropped"], name=_name())
                inits.extend([cs, ce, ca, cst])
                nodes.append(cn)
                tn = helper.make_node("Transpose", [cn.output[0]], [_name()], perm=[0, 1, 3, 2], name=_name())
                nodes.append(tn)
                # After transpose: [1, CH, w, h]. Flip axis 3 (now has size h)
                si = _init(_cname(), np.array([0, 0, 0, h-1], dtype=np.int64), [4])
                ei = _init(_cname(), np.array([1, CH, w, -h-1], dtype=np.int64), [4])
                ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
                sti = _init(_cname(), np.array([1, 1, 1, -1], dtype=np.int64), [4])
                inits.extend([si, ei, ai, sti])
                sn = helper.make_node("Slice",
                                      [tn.output[0], si.name, ei.name, ai.name, sti.name],
                                      ["rotated"], name=_name())
                nodes.append(sn)
                pads = [0, 0, 0, 0, 0, GH-h, 0, GW-w]
                pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                                      pads=pads, mode="constant", value=0.0, name=_name())
                nodes.append(pn)
            return _build(nodes, inits)
    return None


def _try_crop(task):
    """fixed rectangular crop (detect exact offset from training data)"""
    inps = task.get("train", [])
    if not inps:
        return None
    h_in = len(inps[0]["input"])
    w_in = len(inps[0]["input"][0]) if h_in else 0
    h_out = len(inps[0]["output"])
    w_out = len(inps[0]["output"][0]) if h_out else 0
    if h_in == h_out and w_in == w_out:
        return None
    if h_out > h_in or w_out > w_in:
        return None

    # find exact crop offset from train data
    oh_in0 = grid2oh(inps[0]["input"])
    oh_out0 = grid2oh(inps[0]["output"])
    found_offset = None
    for dr in range(h_in - h_out + 1):
        for dc in range(w_in - w_out + 1):
            cropped = oh_in0[:, :, dr:dr+h_out, dc:dc+w_out]
            if np.array_equal(cropped, oh_out0[:, :, :h_out, :w_out]):
                found_offset = (dr, dc)
                break
        if found_offset:
            break
    if found_offset is None:
        return None
    dr, dc = found_offset

    # verify on all train examples
    for ex in inps:
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        cropped = oh_in[:, :, dr:dr+h_out, dc:dc+w_out]
        if not np.array_equal(cropped, oh_out[:, :, :h_out, :w_out]):
            return None

    _reset()
    si = _init(_cname(), np.array([0, 0, dr, dc], dtype=np.int64), [4])
    ei = _init(_cname(), np.array([1, CH, dr+h_out, dc+w_out], dtype=np.int64), [4])
    ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                          ["sliced"], name=_name())
    pads = [0, 0, 0, 0, 0, GH-h_out, 0, GW-w_out]
    pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name())
    return _build([sn, pn], [si, ei, ai, sti])


def _try_upscale(task):
    """nearest-neighbor upscale (equal scale factor). Crop → Resize → Pad."""
    inps = task.get("train", [])
    if not inps:
        return None
    h_in = len(inps[0]["input"])
    w_in = len(inps[0]["input"][0]) if h_in else 0
    h_out = len(inps[0]["output"])
    w_out = len(inps[0]["output"][0]) if h_out else 0
    if h_out <= h_in or w_out <= w_in:
        return None
    if h_out % h_in != 0 or w_out % w_in != 0:
        return None
    sh = h_out // h_in
    sw = w_out // w_in
    if sh != sw or sh < 2:
        return None
    for ex in inps:
        h2, w2 = len(ex["input"]), len(ex["input"][0])
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        for r in range(h_out):
            for c in range(w_out):
                if not np.array_equal(oh_out[0, :, r, c], oh_in[0, :, r//sh, c//sw]):
                    return None
    _reset()
    # Step 1: crop to content size
    cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
    ce = _init(_cname(), np.array([1, CH, h_in, w_in], dtype=np.int64), [4])
    ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                          ["cropped"], name=_name())
    # Step 2: Resize cropped content with scales
    scales = _init(_cname(), np.array([1.0, 1.0, float(sh), float(sw)], dtype=np.float32), [4])
    sn = helper.make_node("Resize", [cn.output[0], "", scales.name], ["resized"],
                          mode="nearest", name=_name())
    # Step 3: crop to exact output size
    osi = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
    oei = _init(_cname(), np.array([1, CH, h_out, w_out], dtype=np.int64), [4])
    oai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    ost = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    pads = [0, 0, 0, 0, 0, GH-h_out, 0, GW-w_out]
    if any(p > 0 for p in pads):
        ocn = helper.make_node("Slice", [sn.output[0], osi.name, oei.name, oai.name, ost.name],
                               ["sized"], name=_name())
        pn = helper.make_node("Pad", [ocn.output[0]], ["output"],
                              pads=pads, mode="constant", value=0.0, name=_name())
        return _build([cn, sn, ocn, pn], [cs, ce, ca, cst, scales, osi, oei, oai, ost])
    ocn = helper.make_node("Slice", [sn.output[0], osi.name, oei.name, oai.name, ost.name],
                           ["output"], name=_name())
    return _build([cn, sn, ocn], [cs, ce, ca, cst, scales, osi, oei, oai, ost])


def _try_tile(task):
    """out[r,c] == inp[r % H, c % W], handles padding via crop-then-tile"""
    inps = task.get("train", [])
    if not inps:
        return None
    h_in = len(inps[0]["input"])
    w_in = len(inps[0]["input"][0]) if h_in else 0
    h_out = len(inps[0]["output"])
    w_out = len(inps[0]["output"][0]) if h_out else 0
    if h_out <= h_in or w_out <= w_in:
        return None
    if h_out % h_in != 0 or w_out % w_in != 0:
        return None
    th = h_out // h_in
    tw = w_out // w_in
    for ex in inps:
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        h2, w2 = len(ex["input"]), len(ex["input"][0]) if ex["input"] else 0
        for r in range(h_out):
            for c in range(w_out):
                if not np.array_equal(oh_out[0, :, r, c], oh_in[0, :, r % h2, c % w2]):
                    return None
    _reset()
    # Step 1: crop input to content size
    cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
    ce = _init(_cname(), np.array([1, CH, h_in, w_in], dtype=np.int64), [4])
    ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                          ["cropped"], name=_name())
    # Step 2: tile cropped content
    ri = _init(_cname(), np.array([1, 1, th, tw], dtype=np.int64), [4], dtype=np.int64)
    tn = helper.make_node("Tile", [cn.output[0], ri.name], ["tiled"], name=_name())
    # Step 3: pad to 30x30
    pads = [0, 0, 0, 0, 0, GH-h_out, 0, GW-w_out]
    pn = helper.make_node("Pad", [tn.output[0]], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name())
    return _build([cn, tn, pn], [cs, ce, ca, cst, ri])


def _try_translate(task):
    """out is input shifted by (dy, dx), zero-filled. Same-size only."""
    inps = task.get("train", [])
    if not inps:
        return None
    h = len(inps[0]["input"])
    w = len(inps[0]["input"][0]) if h else 0
    # must be same-size
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w:
            return None
        if len(ex["output"]) != h or len(ex["output"][0]) != w:
            return None

    # find shift from first example: match each non-zero input pixel to its output position
    def find_shift(task_ex):
        inp, out = task_ex["input"], task_ex["output"]
        shifts = set()
        for r in range(h):
            for c in range(w):
                ic = inp[r][c]
                if ic == 0:
                    continue
                # find this color in output
                for ro in range(h):
                    for co in range(w):
                        if out[ro][co] == ic:
                            shifts.add((ro - r, co - c))
                            break
                    else:
                        continue
                    break
        return shifts

    shifts0 = find_shift(inps[0])
    if not shifts0:
        return None

    for dy, dx in sorted(shifts0):
        if dy == 0 and dx == 0:
            continue
        ok = True
        for ex in inps:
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
            # Build Slice + Pad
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
            pads = [0, 0, p_top, p_left, 0, GH - h + p_bot, 0, GW - w + p_right]
            pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                                  pads=pads, mode="constant", value=0.0, name=_name())
            return _build([sn, pn], [si, ei, ai, sti])

    return None


def _try_spatial_gather(task):
    """per-pixel remap: each output pixel copies from one input pixel or is constant.
    Uses intersection-based matching across ALL train examples to handle
    tasks with duplicate-colored input pixels."""
    ex0 = task["train"][0]
    h_out = len(ex0["output"])
    w_out = len(ex0["output"][0]) if h_out else 0

    # all train examples must have same output and input size
    for ex in task["train"]:
        if len(ex["output"]) != h_out or len(ex["output"][0]) != w_out:
            return None
        if len(ex["input"]) != len(ex0["input"]) or len(ex["input"][0]) != len(ex0["input"][0]):
            return None

    row_map = np.full((GH, GW), -1, dtype=np.int64)
    col_map = np.full((GH, GW), -1, dtype=np.int64)
    const_val = np.full((GH, GW), -1, dtype=np.int64)

    for r in range(h_out):
        for c in range(w_out):
            # Find intersection of valid source positions across ALL train examples
            valid_sources = None
            sources_exist = False
            for ex in task["train"]:
                inp = ex["input"]
                out = ex["output"]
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

    # verify on all train examples
    for ex in task.get("train", []):
        inp = ex["input"]
        out = ex["output"]
        h_in2, w_in2 = len(inp), len(inp[0]) if inp else 0
        for r in range(h_out):
            for c in range(w_out):
                oc = out[r][c]
                if not (0 <= oc < CH):
                    continue
                if row_map[r, c] >= 0:
                    ri, ci = row_map[r, c], col_map[r, c]
                    if ri < h_in2 and ci < w_in2:
                        if inp[ri][ci] != oc:
                            return None
                elif const_val[r, c] >= 0:
                    if const_val[r, c] != oc:
                        return None
                else:
                    return None

    # check if mapping is actually different from identity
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
        return None  # identity solver handles this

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
    ci = _init(_cname(), const_oh)
    an = helper.make_node("Add", [mn.output[0], ci.name], ["flat_out"], name=_name())
    out_shape = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4])
    resh = helper.make_node("Reshape", [an.output[0], out_shape.name], ["output"], name=_name())

    return _build([rn, gi, mn, an, resh], [flat_shape, ii, mi, ci, out_shape])


# ── analytical solvers ────────────────────────────────────────────────

def _try_flood_fill(task):
    """flood-fill from seed colors, bounded by border colors.
    Uses iterative dilation (ONNX-compatible, no Loop op)."""
    inps = task.get("train", [])
    if not inps:
        return None
    ex0 = inps[0]
    h0, w0 = len(ex0["input"]), len(ex0["input"][0])
    for ex in inps:
        if len(ex["input"]) != h0 or len(ex["input"][0]) != w0:
            return None
        if len(ex["output"]) != h0 or len(ex["output"][0]) != w0:
            return None

    # try all (seed_color, fill_color, border_color) triples
    for border_color in range(10):
        for fill_color in range(10):
            if fill_color == border_color:
                continue
            for seed_color in range(10):
                if seed_color == border_color or seed_color == fill_color:
                    continue
                # check: output = fill all cells connected to seed_color that aren't border_color
                ok = True
                for ex in inps[:3]:
                    inp, out = ex["input"], ex["output"]
                    h, w = len(inp), len(inp[0])
                    seeds = set()
                    for r in range(h):
                        for c in range(w):
                            if inp[r][c] == seed_color:
                                seeds.add((r, c))
                    if not seeds:
                        ok = False; break
                    visited = set()
                    queue = list(seeds)
                    while queue:
                        r, c = queue.pop()
                        if (r, c) in visited: continue
                        if r < 0 or r >= h or c < 0 or c >= w: continue
                        if inp[r][c] == border_color: continue
                        visited.add((r, c))
                        queue.extend([(r-1,c),(r+1,c),(r,c-1),(r,c+1)])
                    for r in range(h):
                        for c in range(w):
                            if (r, c) in visited:
                                if out[r][c] != fill_color:
                                    ok = False; break
                            else:
                                if out[r][c] != inp[r][c]:
                                    ok = False; break
                        if not ok: break
                    if not ok: break
                if not ok:
                    continue

                # build ONNX: iterative dilation
                _reset()
                nodes, inits = [], []

                # seed_mask = (input == seed_color) as float [1,1,GH,GW]
                seed_arr = np.zeros(SHAPE, dtype=np.float32)
                seed_arr[0, seed_color, :h0, :w0] = 1.0
                si = _init(_cname(), seed_arr); inits.append(si)

                # border_mask = (input == border_color) as float [1,1,GH,GW]
                border_arr = np.zeros(SHAPE, dtype=np.float32)
                border_arr[0, border_color, :h0, :w0] = 1.0
                bi = _init(_cname(), border_arr); inits.append(bi)

                # zero_mask = 1 - border_mask (can fill where there's no border)
                sub_nodes, sub_name = _sub(np.ones([1,1,1,1], dtype=np.float32), bi.name)
                nodes.extend(sub_nodes)

                # iterative dilation: dilate seed, mask with non-border, combine
                current = si.name
                for _ in range(max(h0, w0)):
                    # MaxPool(3,3) on current → dilate by 1
                    mp = helper.make_node("MaxPool", [current], [_name()],
                                          kernel_shape=[3, 3], pads=[1,1,1,1], name=_name())
                    nodes.append(mp)
                    # mask: only fill non-border cells
                    mul = helper.make_node("Mul", [mp.output[0], sub_name], [_name()], name=_name())
                    nodes.append(mul)
                    # combine with current (take max)
                    mx = helper.make_node("Max", [current, mul.output[0]], [_name()], name=_name())
                    nodes.append(mx)
                    current = mx.output[0]

                # final mask: current > 0.5
                thresh = np.array([0.5], dtype=np.float32)
                ti = _init(_cname(), thresh); inits.append(ti)
                gt_nodes, gt_name = _greater(current, ti.name)
                nodes.extend(gt_nodes)

                # Where(mask, fill_color_oh, input)
                fill_arr = np.zeros(SHAPE, dtype=np.float32)
                fill_arr[0, fill_color, :, :] = 1.0
                fi = _init(_cname(), fill_arr); inits.append(fi)
                wn, wname = _where(gt_name, fi.name, "input")
                nodes.append(wn)

                # final reshape to output
                out_init = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4]); inits.append(out_init)
                rn = helper.make_node("Reshape", [wname, out_init.name], ["output"], name=_name())
                nodes.append(rn)

                model = _build(nodes, inits)
                if _verify_onnx(task, model, True):
                    return model
    return None


def _try_mirror(task):
    """mirror/reflect along an axis"""
    inps = task.get("train", [])
    if not inps:
        return None

    for axis, label in [("h", "mirror_h"), ("v", "mirror_v"), ("d1", "mirror_d1"), ("d2", "mirror_d2")]:
        ok = True
        for ex in inps[:3]:
            inp = ex["input"]
            out = ex["output"]
            h, w = len(inp), len(inp[0])
            h2, w2 = len(out), len(out[0])
            if h != h2 or w != w2:
                ok = False
                break
            for r in range(h):
                for c in range(w):
                    if axis == "h":
                        sr, sc = r, w - 1 - c
                    elif axis == "v":
                        sr, sc = h - 1 - r, c
                    elif axis == "d1":
                        sr, sc = c, r
                    else:
                        sr, sc = w - 1 - c, h - 1 - r
                    if 0 <= sr < h and 0 <= sc < w:
                        if inp[sr][sc] != out[r][c]:
                            ok = False
                            break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            _reset()
            h, w = len(inps[0]["input"]), len(inps[0]["input"][0])
            if axis == "h":
                flat_shape = _init(_cname(), np.array([1, CH, GH*GW], dtype=np.int64), [3], dtype=np.int64)
                rn = helper.make_node("Reshape", ["input", flat_shape.name], ["flat"], name=_name())
                idx = np.zeros(GH*GW, dtype=np.int64)
                for r in range(h):
                    for c in range(w):
                        idx[r*GW+c] = r*GW + (w-1-c)
                ii = _init(_cname(), idx)
                gn = helper.make_node("Gather", [rn.output[0], ii.name], ["gathered"],
                                      axis=2, name=_name())
                out_shape = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4], dtype=np.int64)
                resh = helper.make_node("Reshape", [gn.output[0], out_shape.name], ["output"], name=_name())
                return _build([rn, gn, resh], [flat_shape, ii, out_shape])
            elif axis == "v":
                flat_shape = _init(_cname(), np.array([1, CH, GH*GW], dtype=np.int64), [3], dtype=np.int64)
                rn = helper.make_node("Reshape", ["input", flat_shape.name], ["flat"], name=_name())
                idx = np.zeros(GH*GW, dtype=np.int64)
                for r in range(h):
                    for c in range(w):
                        idx[r*GW+c] = (h-1-r)*GW + c
                ii = _init(_cname(), idx)
                gn = helper.make_node("Gather", [rn.output[0], ii.name], ["gathered"],
                                      axis=2, name=_name())
                out_shape = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4], dtype=np.int64)
                resh = helper.make_node("Reshape", [gn.output[0], out_shape.name], ["output"], name=_name())
                return _build([rn, gn, resh], [flat_shape, ii, out_shape])
            elif axis == "d1":
                # Transpose using Transpose op
                tn = helper.make_node("Transpose", ["input"], ["output"], perm=[0, 1, 3, 2], name=_name())
                return _build([tn], [])
    return None


def _try_color_bounding_box(task):
    """draw bounding box around each non-zero color"""
    inps = task.get("train", [])
    if not inps:
        return None
    h0 = len(inps[0]["input"])
    w0 = len(inps[0]["input"][0])
    for ex in inps:
        if len(ex["input"]) != h0 or len(ex["input"][0]) != w0:
            return None
        if len(ex["output"]) != h0 or len(ex["output"][0]) != w0:
            return None

    # check if output = input + bounding box around each color
    ex0 = inps[0]
    # find what changed
    added = set()
    for r in range(h0):
        for c in range(w0):
            if ex0["input"][r][c] == 0 and ex0["output"][r][c] != 0:
                added.add(ex0["output"][r][c])

    if not added:
        return None

    # check: for each added color, is it a bounding box outline around the same color in input?
    ok = True
    for ex in inps[:3]:
        inp = ex["input"]
        out = ex["output"]
        h, w = len(inp), len(inp[0])
        # for each non-zero color in input, find bounding box
        for color in range(1, 10):
            cells = [(r, c) for r in range(h) for c in range(w) if inp[r][c] == color]
            if not cells:
                continue
            min_r = min(r for r, c in cells)
            max_r = max(r for r, c in cells)
            min_c = min(c for r, c in cells)
            max_c = max(c for r, c in cells)
            # check if output has color at bounding box border
            for r in range(min_r, max_r + 1):
                for c in range(min_c, max_c + 1):
                    if r == min_r or r == max_r or c == min_c or c == max_c:
                        if out[r][c] != color and out[r][c] != inp[r][c]:
                            ok = False
                            break
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            break

    if ok:
        # build as spatial gather
        return None  # skip for now, too complex
    return None


def _try_connected_components(task):
    """fill connected components with a color"""
    inps = task.get("train", [])
    if not inps:
        return None
    # check same-size
    h0 = len(inps[0]["input"])
    w0 = len(inps[0]["input"][0])
    for ex in inps:
        if len(ex["input"]) != h0 or len(ex["input"][0]) != w0:
            return None
        if len(ex["output"]) != h0 or len(ex["output"][0]) != w0:
            return None

    # check if output labels connected components
    ex0 = inps[0]
    # BFS to find components
    visited = [[False]*w0 for _ in range(h0)]
    components = []
    for r in range(h0):
        for c in range(w0):
            if not visited[r][c] and ex0["input"][r][c] != 0:
                color = ex0["input"][r][c]
                comp = []
                queue = [(r, c)]
                while queue:
                    rr, cc = queue.pop()
                    if rr < 0 or rr >= h0 or cc < 0 or cc >= w0:
                        continue
                    if visited[rr][cc]:
                        continue
                    if ex0["input"][rr][cc] != color:
                        continue
                    visited[rr][cc] = True
                    comp.append((rr, cc))
                    queue.extend([(rr-1,cc),(rr+1,cc),(rr,cc-1),(rr,cc+1)])
                components.append((color, comp))

    # check if output assigns different colors to different components
    comp_colors = {}
    for color, comp in components:
        out_colors = set(ex0["output"][r][c] for r, c in comp)
        if len(out_colors) == 1:
            out_color = out_colors.pop()
            if out_color != color:
                comp_colors[color] = out_color

    if not comp_colors:
        return None

    # verify on all train
    ok = True
    for ex in inps[:3]:
        inp = ex["input"]
        out = ex["output"]
        h, w = len(inp), len(inp[0])
        visited2 = [[False]*w for _ in range(h)]
        for r in range(h):
            for c in range(w):
                if not visited2[r][c] and inp[r][c] != 0:
                    color = inp[r][c]
                    comp = []
                    queue = [(r, c)]
                    while queue:
                        rr, cc = queue.pop()
                        if rr < 0 or rr >= h or cc < 0 or cc >= w:
                            continue
                        if visited2[rr][cc]:
                            continue
                        if inp[rr][cc] != color:
                            continue
                        visited2[rr][cc] = True
                        comp.append((rr, cc))
                        queue.extend([(rr-1,cc),(rr+1,cc),(rr,cc-1),(rr,cc+1)])
                    expected = comp_colors.get(color, color)
                    for rr, cc in comp:
                        if out[rr][cc] != expected:
                            ok = False
                            break
                    if not ok:
                        break
            if not ok:
                break
        if not ok:
            break

        if ok:
            return None
    return None


def _try_kronecker(task):
    """output = kron(input, pattern) or similar tile pattern"""
    inps = task.get("train", [])
    if not inps:
        return None
    ex0 = inps[0]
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

    # check if output[r*sh+k, c*sw+l] = input[r,c] * pattern[k,l]
    # find the pattern from first example
    pattern = None
    ok = True
    for r in range(h_in):
        for c in range(w_in):
            val = ex0["input"][r][c]
            block = [row[c*sw:(c+1)*sw] for row in ex0["output"][r*sh:(r+1)*sh]]
            if pattern is None:
                if val == 0:
                    # pattern should be all zeros
                    if any(block[k][l] != 0 for k in range(sh) for l in range(sw)):
                        ok = False
                        break
                else:
                    pattern = [[block[k][l] // val if val != 0 else block[k][l] for l in range(sw)] for k in range(sh)]
            else:
                # verify
                for k in range(sh):
                    for l in range(sw):
                        expected = val * pattern[k][l] if val != 0 else 0
                        if block[k][l] != expected:
                            ok = False
                            break
                    if not ok:
                        break
            if not ok:
                break
        if not ok:
            break

    if ok and pattern is not None:
        # verify on all train
        for ex in inps[:3]:
            inp = ex["input"]
            out = ex["output"]
            h, w = len(inp), len(inp[0])
            for r in range(h):
                for c in range(w):
                    val = inp[r][c]
                    for k in range(sh):
                        for l in range(sw):
                            expected = val * pattern[k][l] if val != 0 else 0
                            if out[r*sh+k][c*sw+l] != expected:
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
            pat_arr = np.array(pattern, dtype=np.float32).reshape(1, 1, sh, sw)
            pi = _init(_cname(), pat_arr)
            rep2 = _init(_cname(), np.array([1, 1, h_in, w_in], dtype=np.int64), [4])
            tn2 = helper.make_node("Tile", [pi.name, rep2.name], ["pat_tiled"], name=_name())
            mn = helper.make_node("Mul", [tn.output[0], tn2.output[0]], ["multiplied"], name=_name())
            pads = [0, 0, 0, 0, 0, GH - h_out, 0, GW - w_out]
            if any(p > 0 for p in pads):
                pn = helper.make_node("Pad", [mn.output[0]], ["output"],
                                      pads=pads, mode="constant", value=0.0, name=_name())
                return _build([sn, tn, tn2, mn, pn], [cs, ce, ca, cst, rep, pi, rep2])
            osi = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
            oei = _init(_cname(), np.array([1, CH, h_out, w_out], dtype=np.int64), [4])
            oai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
            ost = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
            osn = helper.make_node("Slice", [mn.output[0], osi.name, oei.name, oai.name, ost.name],
                                   ["output"], name=_name())
            return _build([sn, tn, tn2, mn, osn], [cs, ce, ca, cst, rep, pi, rep2, osi, oei, oai, ost])
    return None


def _try_erosion_dilation(task):
    """morphological erosion or dilation"""
    inps = task.get("train", [])
    if not inps:
        return None
    h0 = len(inps[0]["input"])
    w0 = len(inps[0]["input"][0])
    for ex in inps:
        if len(ex["input"]) != h0 or len(ex["input"][0]) != w0:
            return None
        if len(ex["output"]) != h0 or len(ex["output"][0]) != w0:
            return None

    # try 3x3 erosion: output[r,c] = min of 3x3 neighborhood in input
    for mode in ["erode", "dilate"]:
        ok = True
        for ex in inps[:3]:
            inp = ex["input"]
            out = ex["output"]
            h, w = len(inp), len(inp[0])
            for r in range(h):
                for c in range(w):
                    neighbors = []
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            nr, nc = r+dr, c+dc
                            if 0 <= nr < h and 0 <= nc < w:
                                neighbors.append(inp[nr][nc])
                    if mode == "erode":
                        expected = min(neighbors) if neighbors else 0
                    else:
                        expected = max(neighbors) if neighbors else 0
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
                # MaxPool for dilation
                pn = helper.make_node("MaxPool", ["input"], ["output"],
                                      kernel_shape=[3, 3], strides=[1, 1],
                                      pads=[1, 1, 1, 1], name=_name())
                return _build([pn], [])
            else:
                # erosion = neg -> maxpool -> neg
                neg1 = helper.make_node("Neg", ["input"], ["neg1"], name=_name())
                mp = helper.make_node("MaxPool", [neg1.output[0]], ["maxneg"],
                                      kernel_shape=[3, 3], strides=[1, 1],
                                      pads=[1, 1, 1, 1], name=_name())
                neg2 = helper.make_node("Neg", [mp.output[0]], ["output"], name=_name())
                return _build([neg1, mp, neg2], [])
    return None


def _try_pos_colormap(task):
    """per-position colormap: output[r,c] = LUT[input[r,c], r, c]
    Each pixel position has its own input->output color mapping."""
    inps = task.get("train", [])
    if not inps:
        return None
    h0 = len(inps[0]["input"])
    w0 = len(inps[0]["input"][0])
    for ex in inps:
        if len(ex["input"]) != h0 or len(ex["input"][0]) != w0:
            return None
        if len(ex["output"]) != h0 or len(ex["output"][0]) != w0:
            return None

    pos_luts = [{} for _ in range(h0 * w0)]
    for ex in inps:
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

    for ex in task.get("test", []) + task.get("arc-gen", []):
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

    # ArgMax: [1,10,H,W] → [1,1,H,W] (color indices)
    am = helper.make_node("ArgMax", ["input"], ["am_out"], axis=1, keepdims=0, name=_name())
    # Cast to int64
    ca = helper.make_node("Cast", [am.output[0]], ["idx_i64"], to=TensorProto.INT64, name=_name())
    # Flatten: [1,H,W] → [N]
    flat_shape = _init(_cname(), np.array([N], dtype=np.int64), [1])
    fn = helper.make_node("Reshape", [ca.output[0], flat_shape.name], ["flat"], name=_name())

    # index = arange(N)*CH + flat
    arange_data = np.arange(N, dtype=np.int64) * CH
    arange_init = _init(_cname(), arange_data, [N])
    idx_n = helper.make_node("Add", [arange_init.name, fn.output[0]], ["lookup_idx"], name=_name())

    # gather from LUT
    gn = helper.make_node("Gather", [lut_init.name, idx_n.output[0]], ["gathered"], axis=0, name=_name())
    # reshape to [1, 1, N]
    out_shape = _init(_cname(), np.array([1, 1, N], dtype=np.int64), [3])
    rn = helper.make_node("Reshape", [gn.output[0], out_shape.name], ["idx_3d"], name=_name())
    # OneHot: [1,1,N] → [1, CH, N]
    depth = _init(_cname(), np.array([CH], dtype=np.int64), [1])
    vals = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2])
    oh = helper.make_node("OneHot", [rn.output[0], depth.name, vals.name],
                          ["oh_raw"], axis=1, name=_name())
    # reshape to [1, CH, H, W]
    final_shape = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4])
    resh = helper.make_node("Reshape", [oh.output[0], final_shape.name], ["output"], name=_name())

    model = _build([am, ca, fn, idx_n, gn, rn, oh, resh],
                   [lut_init, flat_shape, arange_init, depth, vals, final_shape])

    # validate
    try:
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            tmppath = f.name
        sess = onnxruntime.InferenceSession(tmppath)
        for ex in inps + task.get("test", []) + task.get("arc-gen", []):
            inp = grid2oh(ex["input"])
            exp = grid2oh(ex["output"])
            out = sess.run(["output"], {"input": inp})[0]
            out = (out > 0.5).astype(np.float32)
            if not np.array_equal(out, exp):
                os.unlink(tmppath)
                return None
        os.unlink(tmppath)
        return model
    except Exception:
        return None


# ── global features conv solver ──────────────────────────────────────
#   features per cell: local patch + row_max per color + col_max per color
#   LSQ-fit on train, then build ONNX: Conv(k) + ReduceMax(row) + ReduceMax(col) → Add → ArgMax → OneHot

def _extract_global_features(task, ks):
    """extract local patch + row_max + col_max features per cell.
    Returns (X, Y). X shape [N, CH*ks*ks + 2*CH]."""
    pad = ks // 2
    X_rows, Y_rows = [], []

    for ex in task.get("train", []):
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        h_in = len(ex["input"])
        w_in = len(ex["input"][0]) if h_in else 0
        h_out = len(ex["output"])
        w_out = len(ex["output"][0]) if h_out else 0

        row_max = np.max(oh_in[0, :, :h_in, :w_in], axis=2)
        col_max = np.max(oh_in[0, :, :h_in, :w_in], axis=1)

        for r in range(h_out):
            for c in range(w_out):
                oc = np.argmax(oh_out[0, :, r, c])
                if oh_out[0, oc, r, c] < 0.5:
                    continue
                patch = np.zeros((CH, ks, ks), dtype=np.float32)
                for ci in range(CH):
                    for kr in range(ks):
                        for kc in range(ks):
                            sr, sc = r + kr - pad, c + kc - pad
                            if 0 <= sr < h_in and 0 <= sc < w_in:
                                patch[ci, kr, kc] = oh_in[0, ci, sr, sc]
                flat = patch.flatten()
                flat = np.append(flat, row_max[:, r] if r < h_in else np.zeros(CH))
                flat = np.append(flat, col_max[:, c] if c < w_in else np.zeros(CH))
                X_rows.append(flat)
                y = np.zeros(CH, dtype=np.float32)
                y[oc] = 1.0
                Y_rows.append(y)

    if not X_rows:
        return None, None
    return np.array(X_rows, dtype=np.float32), np.array(Y_rows, dtype=np.float32)


def _build_onnx_global_conv(w_conv, w_row, w_col, ks):
    """build ONNX: Conv(ks) + row_max_fc + col_max_fc → ArgMax → OneHot."""
    _reset()
    wi = _init(_cname(), w_conv)
    cn = helper.make_node("Conv", ["input", wi.name], ["conv_out"],
                          kernel_shape=[ks, ks], pads=[ks // 2] * 4, name=_name())
    # row max: ReduceMax along width (axis=3), keepdims → [1,CH,30,1]
    rm = helper.make_node("ReduceMax", ["input"], ["row_max"],
                          axes=[3], keepdims=1, name=_name())
    w_ri = _init(_cname(), w_row.reshape(CH, CH, 1, 1))
    rn = helper.make_node("Conv", [rm.output[0], w_ri.name], ["row_logits"],
                          kernel_shape=[1, 1], pads=[0, 0, 0, 0], name=_name())
    rep_r = _init(_cname(), np.array([1, 1, 1, GW], dtype=np.int64), [4], dtype=np.int64)
    tr = helper.make_node("Tile", [rn.output[0], rep_r.name], ["row_tiled"], name=_name())
    # col max: ReduceMax along height (axis=2), keepdims → [1,CH,1,30]
    cm = helper.make_node("ReduceMax", ["input"], ["col_max"],
                          axes=[2], keepdims=1, name=_name())
    w_ci = _init(_cname(), w_col.reshape(CH, CH, 1, 1))
    cn2 = helper.make_node("Conv", [cm.output[0], w_ci.name], ["col_logits"],
                           kernel_shape=[1, 1], pads=[0, 0, 0, 0], name=_name())
    rep_c = _init(_cname(), np.array([1, 1, GH, 1], dtype=np.int64), [4], dtype=np.int64)
    tc = helper.make_node("Tile", [cn2.output[0], rep_c.name], ["col_tiled"], name=_name())
    # Add → ArgMax → OneHot
    a1 = helper.make_node("Add", [cn.output[0], tr.output[0]], ["sum1"], name=_name())
    a2 = helper.make_node("Add", [a1.output[0], tc.output[0]], ["logits"], name=_name())
    am = helper.make_node("ArgMax", [a2.output[0]], ["idx"], axis=1, keepdims=0, name=_name())
    depth = _init(_cname(), np.array([CH], dtype=np.int64), [1])
    vals = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2])
    oh = helper.make_node("OneHot", [am.output[0], depth.name, vals.name],
                          ["oh_out"], axis=1, name=_name())
    pn = helper.make_node("Identity", [oh.output[0]], ["output"], name=_name())
    return _build([cn, rm, rn, tr, cm, cn2, tc, a1, a2, am, oh, pn],
                  [wi, w_ri, rep_r, w_ci, rep_c, depth, vals])


def _try_global_conv(task):
    """local patch + row_max + col_max features, LSQ-fit."""
    for ks in [1, 3, 5, 7]:
        X, Y = _extract_global_features(task, ks)
        if X is None or X.shape[0] == 0 or X.shape[1] > 30000:
            continue
        try:
            W, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        Y_pred = X @ W
        pred_cls = np.argmax(Y_pred, axis=1)
        true_cls = np.argmax(Y, axis=1)
        if not np.array_equal(pred_cls, true_cls):
            W = _refine_lstsq(W, X, Y, lr=1e-2, steps=400)
            Y_pred = X @ W
            pred_cls = np.argmax(Y_pred, axis=1)
        if np.array_equal(pred_cls, true_cls):
            feat_per_patch = CH * ks * ks
            w_conv = W[:feat_per_patch].T.reshape(CH, CH, ks, ks).astype(np.float32)
            w_row = W[feat_per_patch:feat_per_patch + CH].T.astype(np.float32)
            w_col = W[feat_per_patch + CH:feat_per_patch + 2 * CH].T.astype(np.float32)
            model = _build_onnx_global_conv(w_conv, w_row, w_col, ks)
            if _verify_onnx(task, model, False):
                return model
    return None


# enhanced global: local + row_max + row_sum + col_max + col_sum
def _extract_global_cnt_features(task, ks):
    """extract local patch + row_max + row_sum + col_max + col_sum features.
    Returns (X, Y). X shape [N, CH*ks*ks + 4*CH]."""
    pad = ks // 2
    X_rows, Y_rows = [], []
    for ex in task.get("train", []):
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        h_in = len(ex["input"])
        w_in = len(ex["input"][0]) if h_in else 0
        h_out = len(ex["output"])
        w_out = len(ex["output"][0]) if h_out else 0
        oh_in_crop = oh_in[0, :, :h_in, :w_in]
        row_max = np.max(oh_in_crop, axis=2)
        row_sum = np.sum(oh_in_crop, axis=2)
        col_max = np.max(oh_in_crop, axis=1)
        col_sum = np.sum(oh_in_crop, axis=1)
        for r in range(h_out):
            for c in range(w_out):
                oc = np.argmax(oh_out[0, :, r, c])
                if oh_out[0, oc, r, c] < 0.5:
                    continue
                patch = np.zeros((CH, ks, ks), dtype=np.float32)
                for ci in range(CH):
                    for kr in range(ks):
                        for kc in range(ks):
                            sr, sc = r + kr - pad, c + kc - pad
                            if 0 <= sr < h_in and 0 <= sc < w_in:
                                patch[ci, kr, kc] = oh_in[0, ci, sr, sc]
                flat = patch.flatten()
                flat = np.append(flat, row_max[:, r] if r < h_in else np.zeros(CH))
                flat = np.append(flat, row_sum[:, r] if r < h_in else np.zeros(CH))
                flat = np.append(flat, col_max[:, c] if c < w_in else np.zeros(CH))
                flat = np.append(flat, col_sum[:, c] if c < w_in else np.zeros(CH))
                X_rows.append(flat)
                y = np.zeros(CH, dtype=np.float32)
                y[oc] = 1.0
                Y_rows.append(y)
    if not X_rows:
        return None, None
    return np.array(X_rows, dtype=np.float32), np.array(Y_rows, dtype=np.float32)


def _build_onnx_global_cnt_conv(w_conv, w_row, w_row_s, w_col, w_col_s, ks):
    """build ONNX: Conv(ks) + row_max_fc + row_sum_fc + col_max_fc + col_sum_fc → ArgMax → OneHot."""
    _reset()
    wi = _init(_cname(), w_conv)
    cn = helper.make_node("Conv", ["input", wi.name], ["conv_out"],
                          kernel_shape=[ks, ks], pads=[ks // 2] * 4, name=_name())
    # row features: max + sum
    rm = helper.make_node("ReduceMax", ["input"], ["row_max"],
                          axes=[3], keepdims=1, name=_name())
    w_ri = _init(_cname(), w_row.reshape(CH, CH, 1, 1))
    rn = helper.make_node("Conv", [rm.output[0], w_ri.name], ["row_logits"],
                          kernel_shape=[1, 1], pads=[0, 0, 0, 0], name=_name())
    rs = helper.make_node("ReduceSum", ["input"], ["row_sum"],
                          axes=[3], keepdims=1, name=_name())
    w_rs = _init(_cname(), w_row_s.reshape(CH, CH, 1, 1))
    rsn = helper.make_node("Conv", [rs.output[0], w_rs.name], ["row_sum_logits"],
                           kernel_shape=[1, 1], pads=[0, 0, 0, 0], name=_name())
    ra = helper.make_node("Add", [rn.output[0], rsn.output[0]], ["row_total"], name=_name())
    rep_r = _init(_cname(), np.array([1, 1, 1, GW], dtype=np.int64), [4], dtype=np.int64)
    tr = helper.make_node("Tile", [ra.output[0], rep_r.name], ["row_tiled"], name=_name())
    # col features: max + sum
    cm = helper.make_node("ReduceMax", ["input"], ["col_max"],
                          axes=[2], keepdims=1, name=_name())
    w_ci = _init(_cname(), w_col.reshape(CH, CH, 1, 1))
    cn2 = helper.make_node("Conv", [cm.output[0], w_ci.name], ["col_logits"],
                           kernel_shape=[1, 1], pads=[0, 0, 0, 0], name=_name())
    cs = helper.make_node("ReduceSum", ["input"], ["col_sum"],
                          axes=[2], keepdims=1, name=_name())
    w_cs = _init(_cname(), w_col_s.reshape(CH, CH, 1, 1))
    csn = helper.make_node("Conv", [cs.output[0], w_cs.name], ["col_sum_logits"],
                           kernel_shape=[1, 1], pads=[0, 0, 0, 0], name=_name())
    ca = helper.make_node("Add", [cn2.output[0], csn.output[0]], ["col_total"], name=_name())
    rep_c = _init(_cname(), np.array([1, 1, GH, 1], dtype=np.int64), [4], dtype=np.int64)
    tc = helper.make_node("Tile", [ca.output[0], rep_c.name], ["col_tiled"], name=_name())
    # Add → ArgMax → OneHot
    a1 = helper.make_node("Add", [cn.output[0], tr.output[0]], ["sum1"], name=_name())
    a2 = helper.make_node("Add", [a1.output[0], tc.output[0]], ["logits"], name=_name())
    am = helper.make_node("ArgMax", [a2.output[0]], ["idx"], axis=1, keepdims=0, name=_name())
    depth = _init(_cname(), np.array([CH], dtype=np.int64), [1])
    vals = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2])
    oh = helper.make_node("OneHot", [am.output[0], depth.name, vals.name],
                          ["oh_out"], axis=1, name=_name())
    pn = helper.make_node("Identity", [oh.output[0]], ["output"], name=_name())
    return _build([cn, rm, rn, rs, rsn, ra, tr, cm, cn2, cs, csn, ca, tc, a1, a2, am, oh, pn],
                  [wi, w_ri, w_rs, rep_r, w_ci, w_cs, rep_c, depth, vals])


def _try_global_cnt_conv(task):
    """local patch + row_max + row_sum + col_max + col_sum, LSQ-fit."""
    for ks in [1, 3, 5, 7]:
        X, Y = _extract_global_cnt_features(task, ks)
        if X is None or X.shape[0] == 0 or X.shape[1] > 30000:
            continue
        try:
            W, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        Y_pred = X @ W
        pred_cls = np.argmax(Y_pred, axis=1)
        true_cls = np.argmax(Y, axis=1)
        if not np.array_equal(pred_cls, true_cls):
            W = _refine_lstsq(W, X, Y, lr=1e-2, steps=400)
            Y_pred = X @ W
            pred_cls = np.argmax(Y_pred, axis=1)
        if np.array_equal(pred_cls, true_cls):
            feat_per_patch = CH * ks * ks
            w_conv = W[:feat_per_patch].T.reshape(CH, CH, ks, ks).astype(np.float32)
            w_row = W[feat_per_patch:feat_per_patch + CH].T.astype(np.float32)
            w_row_s = W[feat_per_patch + CH:feat_per_patch + 2 * CH].T.astype(np.float32)
            w_col = W[feat_per_patch + 2 * CH:feat_per_patch + 3 * CH].T.astype(np.float32)
            w_col_s = W[feat_per_patch + 3 * CH:feat_per_patch + 4 * CH].T.astype(np.float32)
            model = _build_onnx_global_cnt_conv(w_conv, w_row, w_row_s, w_col, w_col_s, ks)
            if _verify_onnx(task, model, False):
                return model
    return None


# also try global + one-hot position encoding (superset: local + row_max + col_max + row_oh + col_oh)
def _try_global_pos_conv(task):
    """local patch + row_max + col_max + one-hot position, LSQ-fit."""
    GRH, GGW = GH, GW
    for ks in [1, 3]:
        Xoh, Yoh = _extract_patches_onehot(task, ks)
        if Xoh is None or Xoh.shape[0] == 0 or Xoh.shape[1] > 50000:
            continue
        # also add row_max + col_max features
        X_aug = []
        for ex in task.get("train", []):
            oh_in = grid2oh(ex["input"])
            h_in = len(ex["input"])
            w_in = len(ex["input"][0]) if h_in else 0
            row_max = np.max(oh_in[0, :, :h_in, :w_in], axis=2)
            col_max = np.max(oh_in[0, :, :h_in, :w_in], axis=1)
            feats_per_patch = CH * ks * ks
            for idx in range(len(Xoh) // len(task["train"])):
                flat = np.zeros(CH + CH, dtype=np.float32)
                r = idx // len(ex["output"][0])
                c = idx % len(ex["output"][0])
                if r < h_in:
                    flat[:CH] = row_max[:, r]
                if c < w_in:
                    flat[CH:] = col_max[:, c]
                X_aug.append(np.concatenate([Xoh[idx], flat]))
        X_aug = np.array(X_aug, dtype=np.float32)
        if X_aug.shape[1] > 50000:
            continue
        try:
            W, _, _, _ = np.linalg.lstsq(X_aug, Yoh, rcond=None)
        except np.linalg.LinAlgError:
            continue
        Y_pred = X_aug @ W
        pred_cls = np.argmax(Y_pred, axis=1)
        true_cls = np.argmax(Yoh, axis=1)
        if not np.array_equal(pred_cls, true_cls):
            W = _refine_lstsq(W, X_aug, Yoh, lr=1e-2, steps=400)
            Y_pred = X_aug @ W
            pred_cls = np.argmax(Y_pred, axis=1)
        if np.array_equal(pred_cls, true_cls):
            feat_per_patch = CH * ks * ks
            w_conv = W[:feat_per_patch].T.reshape(CH, CH, ks, ks).astype(np.float32)
            w_row = W[feat_per_patch:feat_per_patch + GRH].T.astype(np.float32)
            w_col = W[feat_per_patch + GRH:feat_per_patch + GRH + GGW].T.astype(np.float32)
            model = _build_onnx_onehotconv(w_conv, w_row, w_col, ks)
            if _verify_onnx(task, model, False):
                return model
    return None


# ── learned conv solver ───────────────────────────────────────────────

def _softmax(x, axis=-1):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def _cross_entropy(pred, target):
    p = np.clip(pred, 1e-15, 1.0)
    return -np.mean(np.sum(target * np.log(p), axis=-1))


def _refine_lstsq(W, X, Y, lr=1e-2, steps=200):
    """refine least-squares solution with cross-entropy + gradient descent."""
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
    """extract patches + targets from all train examples.
    Returns (X, Y) where X is [N, feat_dim], Y is [N, CH] one-hot.
    feat_dim = CH*ks*ks (+2 if use_coords)."""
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


def _extract_patches_onehot(task, ks):
    """extract patches with one-hot position encoding (row + col binary).
    feat_dim = CH*ks*ks + GRH + GGW where GRH=30, GGW=30 for max grid."""
    pad = ks // 2
    X_rows, Y_rows = [], []
    GRH, GGW = GH, GW  # max grid dimensions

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
                patch = np.zeros((CH, ks, ks), dtype=np.float32)
                for ci2 in range(CH):
                    for kr in range(ks):
                        for kc in range(ks):
                            sr, sc = r + kr - pad, c + kc - pad
                            if 0 <= sr < h_in and 0 <= sc < w_in:
                                patch[ci2, kr, kc] = oh_in[0, ci2, sr, sc]
                flat = patch.flatten()
                # one-hot row + one-hot col
                row_oh = np.zeros(GRH, dtype=np.float32)
                col_oh = np.zeros(GGW, dtype=np.float32)
                if r < GRH:
                    row_oh[r] = 1.0
                if c < GGW:
                    col_oh[c] = 1.0
                flat = np.concatenate([flat, row_oh, col_oh])
                X_rows.append(flat)
                y = np.zeros(CH, dtype=np.float32)
                y[oc] = 1.0
                Y_rows.append(y)

    if not X_rows:
        return None, None
    return np.array(X_rows, dtype=np.float32), np.array(Y_rows, dtype=np.float32)


def _build_onnx_conv(w_conv, ks):
    """build a single-layer Conv ONNX model from weight [CH, CH, ks, ks]."""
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


def _build_onnx_onehotconv(w_conv, w_row, w_col, ks):
    """build a Conv + position bias ONNX model.
    w_conv: [CH, CH, ks, ks] — conv kernel.
    w_row: [CH, GRH] — row bias (per-row offset per output channel).
    w_col: [CH, GGW] — col bias (per-column offset per output channel).
    Graph: input -> Conv -> Add(row_bias) -> Add(col_bias) -> ArgMax -> OneHot.
    """
    GRH, GGW = GH, GW
    _reset()
    wi = _init(_cname(), w_conv)
    cn = helper.make_node("Conv", ["input", wi.name], ["conv_out"],
                          kernel_shape=[ks, ks], pads=[ks // 2] * 4, name=_name())
    # row bias as [1, CH, GRH, 1] -> broadcast to [1, CH, 30, 30]
    w_row_4d = w_row[:, :GRH].reshape(1, CH, GRH, 1)
    row_init = _init(_cname(), w_row_4d)
    rb = helper.make_node("Add", [cn.output[0], row_init.name], ["row_biased"], name=_name())
    # col bias as [1, CH, 1, GGW] -> broadcast to [1, CH, 30, 30]
    w_col_4d = w_col[:, :GGW].reshape(1, CH, 1, GGW)
    col_init = _init(_cname(), w_col_4d)
    cb = helper.make_node("Add", [rb.output[0], col_init.name], ["biased"], name=_name())
    am = helper.make_node("ArgMax", [cb.output[0]], ["idx"], axis=1, keepdims=0, name=_name())
    depth = _init(_cname(), np.array([CH], dtype=np.int64), [1])
    vals = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2])
    oh = helper.make_node("OneHot", [am.output[0], depth.name, vals.name],
                          ["oh_out"], axis=1, name=_name())
    pn = helper.make_node("Identity", [oh.output[0]], ["output"], name=_name())
    return _build([cn, rb, cb, am, oh, pn],
                  [wi, row_init, col_init, depth, vals])


def _try_learned_conv(task):
    """try conv with kernel sizes 1..13 via least-squares (fast).
    Falls back to one-hot position encoding for position-dependent mappings."""
    for ks in [1, 3, 5, 7, 9, 11, 13, 15, 21]:
        X, Y = _extract_patches(task, ks, False)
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
        if _verify_onnx(task, model, False):
            return model
    GRH, GGW = GH, GW
    for ks in [1, 3, 5]:
        Xoh, Yoh = _extract_patches_onehot(task, ks)
        if Xoh is None or Xoh.shape[0] == 0 or Xoh.shape[1] > 50000:
            continue
        feat_per_patch = CH * ks * ks
        try:
            W, _, _, _ = np.linalg.lstsq(Xoh, Yoh, rcond=None)
        except np.linalg.LinAlgError:
            continue
        Y_pred = Xoh @ W
        pred_cls = np.argmax(Y_pred, axis=1)
        true_cls = np.argmax(Yoh, axis=1)
        if not np.array_equal(pred_cls, true_cls):
            W = _refine_lstsq(W, Xoh, Yoh, lr=1e-2, steps=400)
            Y_pred = Xoh @ W
            pred_cls = np.argmax(Y_pred, axis=1)
        if np.array_equal(pred_cls, true_cls):
            feat_per_patch = CH * ks * ks
            w_conv = W[:feat_per_patch].T.reshape(CH, CH, ks, ks).astype(np.float32)
            w_row = W[feat_per_patch:feat_per_patch + GRH].T.astype(np.float32)
            w_col = W[feat_per_patch + GRH:feat_per_patch + GRH + GGW].T.astype(np.float32)
            model = _build_onnx_onehotconv(w_conv, w_row, w_col, ks)
            if _verify_onnx(task, model, False):
                return model
    return None


def _verify_onnx(task, model, check_arc_gen=True):
    """verify ONNX model against all train+test (+ optional arc-gen) examples."""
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
        return False


# ── new solvers: where, gathernd, downscale, bbox, connected ─────────

def _try_where_conditional(task):
    """Where-based conditional: for each output color, find input+position condition.
    Handles tasks where output depends on input color AND row/col position."""
    inps = task.get("train", [])
    if not inps:
        return None
    ex0 = inps[0]
    h = len(ex0["input"]); w = len(ex0["input"][0])
    ho = len(ex0["output"]); wo = len(ex0["output"][0])
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w:
            return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo:
            return None

    # for each output color, find condition: input==ic AND row in [r1,r2] AND col in [c1,c2]
    rules = []  # (oc, ic, r1, r2, c1, c2)
    for oc in range(1, CH):
        common = None
        for ex in inps:
            cells = {(r, c) for r in range(ho) for c in range(wo) if ex["output"][r][c] == oc}
            common = cells if common is None else common & cells
        if not common:
            continue
        min_r = min(r for r, _ in common); max_r = max(r for r, _ in common)
        min_c = min(c for _, c in common); max_c = max(c for _, c in common)
        found = False
        for ic in range(CH):
            ok = all(ex["input"][r][c] == ic for ex in inps for r, c in common)
            if not ok:
                continue
            # verify: every cell where input==ic maps to output==oc
            ok = True
            for ex in inps:
                for r in range(ho):
                    for c in range(wo):
                        if ex["input"][r][c] == ic and ex["output"][r][c] != oc:
                            ok = False; break
                    if not ok: break
                if not ok: break
            if ok:
                rules.append((oc, ic, min_r, max_r, min_c, max_c))
                found = True; break
        if not found:
            return None  # can't represent this task

    if not rules:
        return None

    _reset()
    nodes, inits = [], []
    zero = _init(_cname(), np.zeros(SHAPE, dtype=np.float32))
    inits.append(zero)
    current = zero.name
    for oc, ic, r1, r2, c1, c2 in rules:
        # mask = input[:, ic, :, :]
        si = _init(_cname(), np.array([0, ic, 0, 0], dtype=np.int64), [4])
        ei = _init(_cname(), np.array([1, ic+1, GH, GW], dtype=np.int64), [4])
        ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
        sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
        inits.extend([si, ei, ai, sti])
        sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                              [_name()], name=_name())
        nodes.append(sn)
        color_arr = np.zeros(SHAPE, dtype=np.float32)
        color_arr[0, oc, :, :] = 1.0
        cc = _init(_cname(), color_arr); inits.append(cc)
        wn, wname = _where(sn.output[0], cc.name, current)
        nodes.append(wn); current = wname
    out_init = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4]); inits.append(out_init)
    rn = helper.make_node("Reshape", [current, out_init.name], ["output"], name=_name())
    nodes.append(rn)
    model = _build(nodes, inits)
    if _verify_onnx(task, model, True):
        return model
    return None


def _try_block_downscale(task):
    """block downscale: output[r,c] = aggregate(input[r*k:(r+1)*k, c*k:(c+1)*k])"""
    inps = task.get("train", [])
    if not inps:
        return None
    ex0 = inps[0]
    h_in = len(ex0["input"]); w_in = len(ex0["input"][0])
    h_out = len(ex0["output"]); w_out = len(ex0["output"][0])
    if h_out >= h_in or w_out >= w_in:
        return None
    if h_in % h_out != 0 or w_in % w_out != 0:
        return None
    kh = h_in // h_out; kw = w_in // w_out
    if kh < 2 or kw < 2:
        return None
    # try average, max, min
    for mode in ["avg", "max", "min"]:
        ok = True
        for ex in inps:
            inp = ex["input"]; out = ex["output"]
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
                        ok = False; break
                if not ok: break
            if not ok: break
        if ok:
            _reset()
            # Crop to content size
            cs = _init(_cname(), np.array([0, 0, 0, 0], dtype=np.int64), [4])
            ce = _init(_cname(), np.array([1, CH, h_in, w_in], dtype=np.int64), [4])
            ca = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
            cst = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
            cn = helper.make_node("Slice", ["input", cs.name, ce.name, ca.name, cst.name],
                                  ["cropped"], name=_name())
            if mode == "avg":
                pn = helper.make_node("AveragePool", [cn.output[0]], ["pooled"],
                                      kernel_shape=[kh, kw], strides=[kh, kw], name=_name())
                nodes = [cn, pn]; extra = [cs, ce, ca, cst]
            elif mode == "max":
                pn = helper.make_node("MaxPool", [cn.output[0]], ["pooled"],
                                      kernel_shape=[kh, kw], strides=[kh, kw], name=_name())
                nodes = [cn, pn]; extra = [cs, ce, ca, cst]
            else:
                # min = neg -> maxpool -> neg
                neg1 = helper.make_node("Neg", [cn.output[0]], ["neg1"], name=_name())
                mp = helper.make_node("MaxPool", [neg1.output[0]], ["mp"],
                                      kernel_shape=[kh, kw], strides=[kh, kw], name=_name())
                neg2 = helper.make_node("Neg", [mp.output[0]], ["pooled"], name=_name())
                nodes = [cn, neg1, mp, neg2]; extra = [cs, ce, ca, cst]
            # pad to 30x30
            pads = [0, 0, 0, 0, 0, GH-h_out, 0, GW-w_out]
            if any(p > 0 for p in pads):
                pad = helper.make_node("Pad", [nodes[-1].output[0]], ["output"],
                                       pads=pads, mode="constant", value=0.0, name=_name())
                nodes.append(pad)
            else:
                idn = helper.make_node("Identity", [nodes[-1].output[0]], ["output"], name=_name())
                nodes.append(idn)
            model = _build(nodes, extra)
            if _verify_onnx(task, model, True):
                return model
    return None


def _try_bbox_crop(task):
    """crop to bounding box of non-zero content, then pad to 30x30"""
    inps = task.get("train", [])
    if not inps:
        return None
    ex0 = inps[0]
    h_in = len(ex0["input"]); w_in = len(ex0["input"][0])
    h_out = len(ex0["output"]); w_out = len(ex0["output"][0])
    if h_out >= h_in or w_out >= w_in:
        return None
    # find bbox from train examples — must be consistent
    offsets = set()
    for ex in inps:
        oh = grid2oh(ex["input"])
        active = oh[0, :, :, :]  # [CH, GH, GW]
        spatial = np.any(active != 0, axis=0)  # [GH, GW]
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
    crop_h = r2 - r1 + 1; crop_w = c2 - c1 + 1
    if crop_h != h_out or crop_w != w_out:
        return None
    # verify output matches crop
    ok = True
    for ex in inps:
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        cropped = oh_in[:, :, r1:r2+1, c1:c2+1]
        if not np.array_equal(cropped[:, :, :h_out, :w_out], oh_out[:, :, :h_out, :w_out]):
            ok = False; break
    if not ok:
        return None
    _reset()
    si = _init(_cname(), np.array([0, 0, r1, c1], dtype=np.int64), [4])
    ei = _init(_cname(), np.array([1, CH, r2+1, c2+1], dtype=np.int64), [4])
    ai = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
    sti = _init(_cname(), np.array([1, 1, 1, 1], dtype=np.int64), [4])
    sn = helper.make_node("Slice", ["input", si.name, ei.name, ai.name, sti.name],
                          ["cropped"], name=_name())
    pads = [0, 0, 0, 0, 0, GH-h_out, 0, GW-w_out]
    pn = helper.make_node("Pad", [sn.output[0]], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name())
    model = _build([sn, pn], [si, ei, ai, sti])
    if _verify_onnx(task, model, True):
        return model
    return None


def _try_downscale_crop(task):
    """crop to bbox THEN downscale (avg/max pool)"""
    inps = task.get("train", [])
    if not inps:
        return None
    ex0 = inps[0]
    h_in = len(ex0["input"]); w_in = len(ex0["input"][0])
    h_out = len(ex0["output"]); w_out = len(ex0["output"][0])
    if h_out >= h_in or w_out >= w_in:
        return None
    # find consistent bbox
    offsets = set()
    for ex in inps:
        oh = grid2oh(ex["input"])
        active = oh[0]  # [CH, GH, GW]
        spatial = np.any(active != 0, axis=0)  # [GH, GW]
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
    crop_h = r2 - r1 + 1; crop_w = c2 - c1 + 1
    if crop_h % h_out != 0 or crop_w % w_out != 0:
        return None
    kh = crop_h // h_out; kw = crop_w // w_out
    if kh < 2 or kw < 2:
        return None
    for mode in ["avg", "max"]:
        ok = True
        for ex in inps:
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
                        ok = False; break
                if not ok: break
            if not ok: break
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
            pads = [0, 0, 0, 0, 0, GH-h_out, 0, GW-w_out]
            padn = helper.make_node("Pad", [pn.output[0]], ["output"],
                                    pads=pads, mode="constant", value=0.0, name=_name())
            model = _build([cn, pn, padn], [si, ei, ai, sti])
            if _verify_onnx(task, model, True):
                return model
    return None


def _try_periodic(task):
    """periodic/repeating pattern: output[r,c] == output[r%kh, c%kw]"""
    inps = task.get("train", [])
    if not inps:
        return None
    ex0 = inps[0]
    h_out = len(ex0["output"]); w_out = len(ex0["output"][0])
    h_in = len(ex0["input"]); w_in = len(ex0["input"][0])
    if h_out >= h_in or w_out >= w_in:
        return None
    for kh in range(1, h_out+1):
        if h_out % kh != 0:
            continue
        for kw in range(1, w_out+1):
            if w_out % kw != 0:
                continue
            if kh == h_out and kw == w_out:
                continue
            ok = True
            for ex in inps:
                out = ex["output"]
                oe_h = len(out); oe_w = len(out[0]) if out else 0
                for r in range(oe_h):
                    for c in range(oe_w):
                        if out[r][c] != out[r % kh][c % kw]:
                            ok = False; break
                    if not ok: break
                if not ok: break
            if ok:
                # output = tile of output[:kh, :kw] to fill h_out x w_out
                tile = [ex0["output"][r][c] for r in range(kh) for c in range(kw)]
                _reset()
                # constant tile padded to 30x30
                tile_oh = np.zeros(SHAPE, dtype=np.float32)
                for r in range(kh):
                    for c in range(kw):
                        v = tile[r*kw+c]
                        if 0 <= v < CH:
                            tile_oh[0, v, r, c] = 1.0
                ti = _init(_cname(), tile_oh); inits = [ti]
                # tile it
                rep = _init(_cname(), np.array([1, 1, h_out//kh, w_out//kw], dtype=np.int64), [4])
                inits.append(rep)
                tn = helper.make_node("Tile", [ti.name, rep.name], ["tiled"], name=_name())
                # pad
                pads = [0, 0, 0, 0, 0, GH-h_out, 0, GW-w_out]
                pn = helper.make_node("Pad", [tn.output[0]], ["output"],
                                      pads=pads, mode="constant", value=0.0, name=_name())
                model = _build([tn, pn], inits)
                if _verify_onnx(task, model, True):
                    return model
    return None


def _try_row_col_copy(task):
    """output copies entire rows or columns from input"""
    inps = task.get("train", [])
    if not inps:
        return None
    ex0 = inps[0]
    h = len(ex0["input"]); w = len(ex0["input"][0])
    ho = len(ex0["output"]); wo = len(ex0["output"][0])
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w:
            return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo:
            return None
    # check if each output row is a copy of some input row
    row_mapping = None
    col_mapping = None
    # try row copy
    for ex in inps[:3]:
        rm = {}
        for ro in range(ho):
            for ri in range(h):
                if ex["output"][ro] == ex["input"][ri]:
                    rm[ro] = ri; break
            else:
                rm = None; break
        if rm is None:
            break
        if row_mapping is None:
            row_mapping = rm
        elif rm != row_mapping:
            row_mapping = None; break
    # try col copy
    if row_mapping is None:
        for ex in inps[:3]:
            cm = {}
            for co in range(wo):
                in_col = [ex["input"][r][co] for r in range(h)]
                out_col = [ex["output"][r][co] for r in range(ho)]
                for ci in range(w):
                    if out_col == [ex["input"][r][ci] for r in range(h)]:
                        cm[co] = ci; break
                else:
                    cm = None; break
            if cm is None:
                break
            if col_mapping is None:
                col_mapping = cm
            elif cm != col_mapping:
                col_mapping = None; break
    if row_mapping is not None:
        # output[r] = input[row_mapping[r]]
        _reset()
        nodes, inits = [], []
        # build gather indices
        idx = np.zeros(GH*GW, dtype=np.int64)
        for ro in range(ho):
            ri = row_mapping[ro]
            for c in range(w):
                idx[ro*GW+c] = ri*GW+c
        flat_shape = _init(_cname(), np.array([1, CH, GH*GW], dtype=np.int64), [3])
        rn = helper.make_node("Reshape", ["input", flat_shape.name], ["flat"], name=_name())
        ii = _init(_cname(), idx)
        gn = helper.make_node("Gather", [rn.output[0], ii.name], ["gathered"], axis=2, name=_name())
        out_shape = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4])
        resh = helper.make_node("Reshape", [gn.output[0], out_shape.name], ["output"], name=_name())
        model = _build([rn, gn, resh], [flat_shape, ii, out_shape])
        if _verify_onnx(task, model, True):
            return model
    if col_mapping is not None:
        _reset()
        nodes, inits = [], []
        idx = np.zeros(GH*GW, dtype=np.int64)
        for r in range(ho):
            for co in range(wo):
                ci = col_mapping[co]
                idx[r*GW+co] = r*GW+ci
        flat_shape = _init(_cname(), np.array([1, CH, GH*GW], dtype=np.int64), [3])
        rn = helper.make_node("Reshape", ["input", flat_shape.name], ["flat"], name=_name())
        ii = _init(_cname(), idx)
        gn = helper.make_node("Gather", [rn.output[0], ii.name], ["gathered"], axis=2, name=_name())
        out_shape = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4])
        resh = helper.make_node("Reshape", [gn.output[0], out_shape.name], ["output"], name=_name())
        model = _build([rn, gn, resh], [flat_shape, ii, out_shape])
        if _verify_onnx(task, model, True):
            return model
    return None


def _try_erosion_dilation_v2(task):
    """erosion/dilation with variable kernel size"""
    inps = task.get("train", [])
    if not inps:
        return None
    ex0 = inps[0]
    h0 = len(ex0["input"]); w0 = len(ex0["input"][0])
    for ex in inps:
        if len(ex["input"]) != h0 or len(ex["input"][0]) != w0:
            return None
        if len(ex["output"]) != h0 or len(ex["output"][0]) != w0:
            return None
    for mode in ["erode", "dilate"]:
        for ks in [3, 5, 7]:
            ok = True
            for ex in inps[:3]:
                inp = ex["input"]; out = ex["output"]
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
                            ok = False; break
                    if not ok: break
                if not ok: break
            if ok:
                # verify all train
                ok = True
                for ex in inps:
                    inp = ex["input"]; out = ex["output"]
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
                                ok = False; break
                        if not ok: break
                    if not ok: break
                if not ok:
                    continue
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
                if _verify_onnx(task, model, True):
                    return model
    return None


def _try_multi_hop_conditional(task):
    """Position-dependent colormap via ArgMax → Add(arange*CH+idx) → Gather → OneHot.
    Maps each (position, input_color) to an output color."""
    inps = task.get("train", [])
    if not inps: return None
    ex0 = inps[0]
    h0, w0 = len(ex0["input"]), len(ex0["input"][0])
    for ex in inps:
        if len(ex["input"]) != h0 or len(ex["input"][0]) != w0: return None
        if len(ex["output"]) != h0 or len(ex["output"][0]) != w0: return None

    pos_luts = [{} for _ in range(h0 * w0)]
    for ex in inps:
        for r in range(h0):
            for c in range(w0):
                idx = r * w0 + c
                ic, oc = ex["input"][r][c], ex["output"][r][c]
                if ic in pos_luts[idx]:
                    if pos_luts[idx][ic] != oc: return None
                else:
                    pos_luts[idx][ic] = oc

    if all(m == pos_luts[0] for m in pos_luts):
        return None

    for ex in task.get("test", []) + task.get("arc-gen", []):
        for r in range(h0):
            for c in range(w0):
                idx = r * w0 + c
                ic, oc = ex["input"][r][c], ex["output"][r][c]
                if pos_luts[idx].get(ic, ic) != oc: return None

    N = h0 * w0
    lut_data = np.zeros(N * CH, dtype=np.float32)
    for idx in range(N):
        for ic in range(CH):
            lut_data[idx * CH + ic] = pos_luts[idx].get(ic, ic)

    _reset()
    nodes, inits = [], []
    am = helper.make_node("ArgMax", ["input"], [_name()], axis=1, keepdims=0, name=_name()); nodes.append(am)
    ca = helper.make_node("Cast", [am.output[0]], [_name()], to=TensorProto.INT64, name=_name()); nodes.append(ca)
    fs = _init(_cname(), np.array([N], dtype=np.int64), [1]); inits.append(fs)
    rn = helper.make_node("Reshape", [ca.output[0], fs.name], [_name()], name=_name()); nodes.append(rn)
    ar = _init(_cname(), np.arange(N, dtype=np.int64) * CH, [N]); inits.append(ar)
    ai = helper.make_node("Add", [ar.name, rn.output[0]], [_name()], name=_name()); nodes.append(ai)
    li = _init(_cname(), lut_data, [N * CH]); inits.append(li)
    gn = helper.make_node("Gather", [li.name, ai.output[0]], [_name()], axis=0, name=_name()); nodes.append(gn)
    rs = _init(_cname(), np.array([1, 1, N], dtype=np.int64), [3]); inits.append(rs)
    r2 = helper.make_node("Reshape", [gn.output[0], rs.name], [_name()], name=_name()); nodes.append(r2)
    dp = _init(_cname(), np.array([CH], dtype=np.int64), [1]); inits.append(dp)
    vl = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2]); inits.append(vl)
    oh = helper.make_node("OneHot", [r2.output[0], dp.name, vl.name], [_name()], axis=1, name=_name()); nodes.append(oh)
    os = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4]); inits.append(os)
    fn = helper.make_node("Reshape", [oh.output[0], os.name], ["output"], name=_name()); nodes.append(fn)
    model = _build(nodes, inits)
    if _verify_onnx(task, model, True):
        return model
    return None


def _try_distance_band(task):
    """output = f(manhattan_distance_from_ref_color_centroid).
    Pattern: Sub → Abs → Add → LUT (distance thresholding)."""
    inps = task.get("train", [])
    if not inps: return None
    ex0 = inps[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    ho, wo = len(ex0["output"]), len(ex0["output"][0])
    if h != ho or w != wo: return None
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w: return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo: return None

    for ref_color in range(1, CH):
        positions = [(r, c) for r in range(h) for c in range(w) if ex0["input"][r][c] == ref_color]
        if not positions: continue
        ref_r = sum(p[0] for p in positions) / len(positions)
        ref_c = sum(p[1] for p in positions) / len(positions)

        dist_color = {}
        ok = True
        for r in range(h):
            for c in range(w):
                d = int(round(abs(r - ref_r) + abs(c - ref_c)))
                oc = ex0["output"][r][c]
                if d in dist_color:
                    if dist_color[d] != oc: ok = False; break
                else:
                    dist_color[d] = oc
            if not ok: break
        if not ok or not dist_color: continue

        for ex in inps[1:]:
            for r in range(h):
                for c in range(w):
                    d = int(round(abs(r - ref_r) + abs(c - ref_c)))
                    if ex["output"][r][c] != dist_color.get(d, -1):
                        ok = False; break
                if not ok: break
            if not ok: break
        if not ok: continue

        max_d = max(dist_color.keys())
        lut = np.zeros(max_d + 1, dtype=np.int64)
        for d, c in dist_color.items():
            lut[d] = c

        _reset()
        nodes, inits = [], []
        row_g = np.tile(np.arange(GH, dtype=np.float32).reshape(GH, 1), (1, GW))
        col_g = np.tile(np.arange(GW, dtype=np.float32).reshape(1, GW), (GH, 1))
        row_i = _init(_cname(), row_g); inits.append(row_i)
        col_i = _init(_cname(), col_g); inits.append(col_i)
        rr = _init(_cname(), np.float32(ref_r)); inits.append(rr)
        rc = _init(_cname(), np.float32(ref_c)); inits.append(rc)

        sr = helper.make_node("Sub", [row_i.name, rr.name], [_name()], name=_name()); nodes.append(sr)
        ar = helper.make_node("Abs", [sr.output[0]], [_name()], name=_name()); nodes.append(ar)
        sc = helper.make_node("Sub", [col_i.name, rc.name], [_name()], name=_name()); nodes.append(sc)
        ac = helper.make_node("Abs", [sc.output[0]], [_name()], name=_name()); nodes.append(ac)
        add_d = helper.make_node("Add", [ar.output[0], ac.output[0]], [_name()], name=_name()); nodes.append(add_d)

        half = _init(_cname(), np.float32(0.5)); inits.append(half)
        ah = helper.make_node("Add", [add_d.output[0], half.name], [_name()], name=_name()); nodes.append(ah)
        fl = helper.make_node("Floor", [ah.output[0]], [_name()], name=_name()); nodes.append(fl)

        mx = _init(_cname(), np.float32(max_d)); inits.append(mx)
        mn = helper.make_node("Min", [fl.output[0], mx.name], [_name()], name=_name()); nodes.append(mn)
        ct = helper.make_node("Cast", [mn.output[0]], [_name()], to=TensorProto.INT64, name=_name()); nodes.append(ct)

        fs = _init(_cname(), np.array([GH*GW], dtype=np.int64), [1]); inits.append(fs)
        rs = helper.make_node("Reshape", [ct.output[0], fs.name], [_name()], name=_name()); nodes.append(rs)

        li = _init(_cname(), lut, [max_d + 1]); inits.append(li)
        gn = helper.make_node("Gather", [li.name, rs.output[0]], [_name()], axis=0, name=_name()); nodes.append(gn)

        rs2 = _init(_cname(), np.array([1, GH*GW], dtype=np.int64), [2]); inits.append(rs2)
        r2 = helper.make_node("Reshape", [gn.output[0], rs2.name], [_name()], name=_name()); nodes.append(r2)
        dp = _init(_cname(), np.array([CH], dtype=np.int64), [1]); inits.append(dp)
        vl = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2]); inits.append(vl)
        oh = helper.make_node("OneHot", [r2.output[0], dp.name, vl.name], [_name()], axis=1, name=_name()); nodes.append(oh)

        os = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4]); inits.append(os)
        fn = helper.make_node("Reshape", [oh.output[0], os.name], ["output"], name=_name()); nodes.append(fn)

        model = _build(nodes, inits)
        if _verify_onnx(task, model, True):
            return model
    return None


def _try_most_common_neighbor(task):
    """output[r,c] = most common color in ks×ks neighborhood of input.
    Uses AveragePool + ArgMax on one-hot input (mode filter)."""
    inps = task.get("train", [])
    if not inps: return None
    ex0 = inps[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    ho, wo = len(ex0["output"]), len(ex0["output"][0])
    if h != ho or w != wo: return None
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w: return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo: return None

    for ks in [3, 5, 7]:
        pad = ks // 2
        ok = True
        for ex in inps[:3]:
            oh_in = grid2oh(ex["input"])
            oh_out = grid2oh(ex["output"])
            for r in range(h):
                for c in range(w):
                    counts = np.zeros(CH, dtype=np.float32)
                    cnt = 0
                    for dr in range(-pad, pad+1):
                        for dc in range(-pad, pad+1):
                            nr, nc = r+dr, c+dc
                            if 0 <= nr < h and 0 <= nc < w:
                                counts += oh_in[0, :, nr, nc]
                                cnt += 1
                    counts /= max(cnt, 1)
                    if int(np.argmax(counts)) != int(np.argmax(oh_out[0, :, r, c])):
                        ok = False; break
                if not ok: break
            if not ok: break
        if not ok: continue

        for ex in inps:
            oh_in = grid2oh(ex["input"])
            oh_out = grid2oh(ex["output"])
            for r in range(h):
                for c in range(w):
                    counts = np.zeros(CH, dtype=np.float32)
                    cnt = 0
                    for dr in range(-pad, pad+1):
                        for dc in range(-pad, pad+1):
                            nr, nc = r+dr, c+dc
                            if 0 <= nr < h and 0 <= nc < w:
                                counts += oh_in[0, :, nr, nc]
                                cnt += 1
                    counts /= max(cnt, 1)
                    if int(np.argmax(counts)) != int(np.argmax(oh_out[0, :, r, c])):
                        ok = False; break
                if not ok: break
            if not ok: break
        if not ok: continue

        _reset()
        nodes, inits = [], []
        pn = helper.make_node("AveragePool", ["input"], [_name()],
                              kernel_shape=[ks, ks], strides=[1, 1],
                              pads=[pad]*4, name=_name())
        nodes.append(pn)
        am = helper.make_node("ArgMax", [pn.output[0]], [_name()], axis=1, keepdims=0, name=_name())
        nodes.append(am)
        dp = _init(_cname(), np.array([CH], dtype=np.int64), [1]); inits.append(dp)
        vl = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2]); inits.append(vl)
        oh = helper.make_node("OneHot", [am.output[0], dp.name, vl.name], ["output"], axis=1, name=_name())
        nodes.append(oh)
        model = _build(nodes, inits)
        if _verify_onnx(task, model, True):
            return model
    return None


def _try_diagonal_periodic(task):
    """output[r,c] = input[r % kh, (c + r * dc) % kw] — diagonal/shifted tiling."""
    inps = task.get("train", [])
    if not inps:
        return None
    ex0 = inps[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    ho, wo = len(ex0["output"]), len(ex0["output"][0])
    if h != ho or w != wo:
        return None
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w: return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo: return None

    for kh in range(1, min(h, 10) + 1):
        if h % kh != 0: continue
        for kw in range(1, min(w, 10) + 1):
            if w % kw != 0: continue
            if kh == h and kw == w: continue
            for dc in range(0, kw):
                ok = True
                for ex in inps:
                    for r in range(h):
                        for c in range(w):
                            if ex["output"][r][c] != ex["input"][r % kh][(c + r * dc) % kw]:
                                ok = False; break
                        if not ok: break
                    if not ok: break
                if not ok: continue

                # build ONNX: output = input tiled with shift
                _reset()
                nodes, inits = [], []
                # For each output position, gather from input[r%kh, (c+r*dc)%kw]
                # Build a [h, w] source_row_idx and source_col_idx
                src_r = np.array([[r % kh for c in range(w)] for r in range(h)], dtype=np.int64)
                src_c = np.array([[(c + r * dc) % kw for c in range(w)] for r in range(h)], dtype=np.int64)
                # Convert to one-hot indices in flat input grid
                # Source position in flat grid: src_r * w + src_c
                flat_idx = src_r * w + src_c  # [h, w]

                # Build flat input: Reshape input [1,10,30,30] -> [1,10,h*w]
                sh1 = _init(_cname(), np.array([1, 10, h * w], dtype=np.int64), [3]); inits.append(sh1)
                rp1 = helper.make_node("Reshape", ["input", sh1.name], [_name()], name=_name()); nodes.append(rp1)

                # Gather from flat input using flat_idx
                fi = _init(_cname(), flat_idx, [h * w]); inits.append(fi)
                # Reshape flat_idx to [1, 1, h*w] for broadcasting
                sh2 = _init(_cname(), np.array([1, 1, h * w], dtype=np.int64), [3]); inits.append(sh2)
                rp2 = helper.make_node("Reshape", [fi.name, sh2.name], [_name()], name=_name()); nodes.append(rp2)
                gn = helper.make_node("Gather", [rp1.output[0], rp2.output[0]], [_name()], axis=2, name=_name()); nodes.append(gn)

                # Reshape output [1,10,h*w] -> [1,10,h,w]
                sh3 = _init(_cname(), np.array([1, 10, h, w], dtype=np.int64), [4]); inits.append(sh3)
                rp3 = helper.make_node("Reshape", [gn.output[0], sh3.name], [_name()], name=_name()); nodes.append(rp3)

                # Pad to [1,10,30,30]
                pads = [0, 0, 0, 0, 0, GH - h, 0, GW - w]
                pn = helper.make_node("Pad", [rp3.output[0]], ["output"],
                                      pads=pads, mode="constant", value=0.0, name=_name()); nodes.append(pn)

                model = _build(nodes, inits)
                if _verify_onnx(task, model, True):
                    return model
    return None


def _try_row_fill(task):
    """Fill row segments between matching non-zero colors.
    Pattern: for each row, find pairs of same non-zero color and fill between."""
    inps = task.get("train", [])
    if not inps: return None
    ex0 = inps[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    ho, wo = len(ex0["output"]), len(ex0["output"][0])
    if h != ho or w != wo: return None
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w: return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo: return None

    # Check pattern: for each row, output fills between same-colored non-zero pixels
    ok = True
    for ex in inps:
        for r in range(h):
            # Find all non-zero positions and their colors
            nz = [(c, ex["input"][r][c]) for c in range(w) if ex["input"][r][c] != 0]
            # Build expected output row
            expected = list(ex["output"][r])
            # For each pair of same color, fill between
            filled = list(ex["input"][r])
            for i in range(len(nz)):
                for j in range(i + 1, len(nz)):
                    ci, vi = nz[i]
                    cj, vj = nz[j]
                    if vi == vj:
                        for c in range(min(ci, cj), max(ci, cj) + 1):
                            filled[c] = vi
            if filled != expected:
                ok = False; break
        if not ok: break
    if not ok: return None

    # Build ONNX: Pad, then for each possible color, find leftmost and rightmost, fill between
    # Use a simpler approach: for each color channel, use CumSum to detect segment boundaries
    _reset()
    nodes, inits = [], []

    # For each color (1-9), create a mask, find segment starts/ends, fill
    # Use: for each color, mask = Equal(input_oh, color), then fill between first and last True per row
    # This is complex in pure ONNX. Use a different approach:
    # Pad input by 1 on left/right, then use CumSum trick

    # Simplest ONNX approach: for each color, find leftmost/rightmost via argmax tricks
    # Then use ScatterND to fill

    # Even simpler: iterate over all pairs (ci, cj) and check if input[r,ci] == input[r,cj] != 0
    # Use Where to conditionally fill

    # Build flat output directly from numpy and compare
    # Actually, build the output as a constant based on first example, then verify on all
    # This only works if the fill pattern is the same for all examples

    # Try: compute output from input using row-based logic
    # For each row: output = input_with_segments_filled
    # Use: find all non-zero, for each pair of same color, set all between to that color
    # In ONNX: use loops... but Loop is forbidden!

    # Alternative: use cumulative OR approach per color
    # For color c: mask = (input == c), cumsum_left = cumsum(mask), cumsum_right = reversed cumsum
    # Between first and last: cumsum_left > 0 AND cumsum_right > 0

    for color in range(1, CH):
        # Create color constant
        cc = _init(_cname(), np.float32(color)); inits.append(cc)
        # Compare input == color: Equal on one-hot channels
        # input_oh[:, color, :, :] gives the one-hot for this color
        # Use Slice to get channel
        sl = helper.make_node("Slice", ["input"],
                              [_name()],
                              axes=[1], starts=[color], ends=[color + 1], name=_name()); nodes.append(sl)
        # Now sl is [1,1,30,30] with 1.0 where input == color
        mask = helper.make_node("Cast", [sl.output[0]], [_name()], to=TensorProto.FLOAT, name=_name()); nodes.append(mask)
        # Squeeze channel dim
        sq = helper.make_node("Squeeze", [mask.output[0]], [_name()], axes=[1], name=_name()); nodes.append(sq)
        # sq is [1,30,30]

        # CumSum along axis=2 (columns) to find segment boundaries
        # cs_left[i] = number of color pixels seen up to column i
        cs = helper.make_node("CumSum", [sq.output[0]], [_name()], axis=2, exclusive=0, name=_name()); nodes.append(cs)
        # cs_right: reverse, cumsum, reverse
        # Flip along axis=2
        flip_indices = _init(_cname(), np.array(list(range(w - 1, -1, -1)), dtype=np.int64), [w]); inits.append(flip_indices)
        gr = helper.make_node("Gather", [cs.output[0], flip_indices.name], [_name()], axis=2, name=_name()); nodes.append(gr)
        cs2 = helper.make_node("CumSum", [gr.output[0]], [_name()], axis=2, exclusive=0, name=_name()); nodes.append(cs2)
        gr2 = helper.make_node("Gather", [cs2.output[0], flip_indices.name], [_name()], axis=2, name=_name()); nodes.append(gr2)
        # gr2 = reversed cumsum from right

        # Between first and last: cs > 0 AND gr2 > 0
        z = _init(_cname(), np.float32(0.0)); inits.append(z)
        gt1 = helper.make_node("Greater", [cs.output[0], z.name], [_name()], name=_name()); nodes.append(gt1)
        gt2 = helper.make_node("Greater", [gr2.output[0], z.name], [_name()], name=_name()); nodes.append(gt2)
        an = helper.make_node("And", [gt1.output[0], gt2.output[0]], [_name()], name=_name()); nodes.append(an)
        fl = helper.make_node("Cast", [an.output[0]], [_name()], to=TensorProto.FLOAT, name=_name()); nodes.append(fl)
        # fl is [1,30,30] with 1.0 where this color fills

        # Unsqueeze to [1,1,30,30] and add to output
        us = helper.make_node("Unsqueeze", [fl.output[0]], [_name()], axes=[1], name=_name()); nodes.append(us)
        # Multiply by color
        cm = helper.make_node("Mul", [us.output[0], cc.name], [_name()], name=_name()); nodes.append(cm)

        if color == 1:
            acc = cm.output[0]
        else:
            acc = helper.make_node("Add", [acc, cm.output[0]], [_name()], name=_name()); nodes.append(acc)

    # acc now has the filled output, but we also need to keep original non-zero pixels
    # Actually the fill already includes them since cumsum covers all positions

    # Reshape to output and pad
    os = _init(_cname(), np.array(SHAPE, dtype=np.int64), [4]); inits.append(os)
    rs = helper.make_node("Reshape", [acc, os.name], ["output"], name=_name()); nodes.append(rs)

    model = _build(nodes, inits)
    if _verify_onnx(task, model, True):
        return model
    return None


def _try_cross_expand(task):
    """Cross expansion: each non-zero pixel expands along its full row and full column.
    At intersection of two+ DIFFERENT colored expansions, output = color 2.
    Uses per-channel boolean logic: slice→ReduceMax→Tile→Or/And/Not.
    Generalized to N colors (not just 2)."""
    inps = task.get("train", [])
    if not inps: return None
    ex0 = inps[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    ho, wo = len(ex0["output"]), len(ex0["output"][0])
    if h != ho or w != wo: return None
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w: return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo: return None

    # Find which color channels are used in each example (non-zero, non-bg)
    all_colors = set()
    for ex in inps:
        oh = grid2oh(ex["input"])
        for r in range(h):
            for c in range(w):
                ch = int(np.argmax(oh[0, :, r, c]))
                if ch > 0:
                    all_colors.add(ch)
    colors = sorted(all_colors)
    if len(colors) < 2: return None

    # Validate: output matches cross expansion for these colors
    # Rule: each color's cross = row_exp OR col_exp
    # If pixel covered by exactly 1 cross → that color
    # If pixel covered by 2+ crosses → color 2
    # If pixel covered by 0 crosses → background (0)
    ok = True
    for ex in inps:
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        for r in range(h):
            for c in range(w):
                actual = int(np.argmax(oh_out[0, :, r, c]))
                if oh_out[0, :, r, c].max() < 0.5: actual = 0
                # Compute crosses
                cross_count = 0
                cross_color = 0
                for ch in colors:
                    row_has = any(oh_in[0, ch, r, cc] > 0.5 for cc in range(w))
                    col_has = any(oh_in[0, ch, rr, c] > 0.5 for rr in range(h))
                    if row_has or col_has:
                        cross_count += 1
                        cross_color = ch
                if cross_count == 0:
                    exp = 0
                elif cross_count == 1:
                    exp = cross_color
                else:
                    exp = 2
                if actual != exp:
                    ok = False; break
            if not ok: break
        if not ok: break
    if not ok: return None

    # Build ONNX with per-channel boolean logic
    _reset()
    nodes, inits = [], []

    # Helper to get boolean mask for a color channel
    def _color_cross(ch):
        starts = _init(_cname(), np.array([0, ch, 0, 0], dtype=np.int64), [4])
        ends = _init(_cname(), np.array([1, ch+1, h, w], dtype=np.int64), [4])
        axes = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
        sl = helper.make_node("Slice", ["input", starts.name, ends.name, axes.name], [_name()], name=_name())
        nodes.append(sl); inits.extend([starts, ends, axes])
        rm_r = helper.make_node("ReduceMax", [sl.output[0]], [_name()], axes=[3], keepdims=1, name=_name())
        nodes.append(rm_r)
        gz = _init(_cname(), np.zeros([1,1,1,1], dtype=np.float32))
        gt_r = helper.make_node("Greater", [rm_r.output[0], gz.name], [_name()], name=_name())
        nodes.append(gt_r); inits.append(gz)
        tr_i = _init(_cname(), np.array([1,1,1,w], dtype=np.int64), [4])
        tr = helper.make_node("Tile", [gt_r.output[0], tr_i.name], [_name()], name=_name())
        nodes.append(tr); inits.append(tr_i)
        rm_c = helper.make_node("ReduceMax", [sl.output[0]], [_name()], axes=[2], keepdims=1, name=_name())
        nodes.append(rm_c)
        gt_c = helper.make_node("Greater", [rm_c.output[0], gz.name], [_name()], name=_name())
        nodes.append(gt_c)
        tc_i = _init(_cname(), np.array([1,1,h,1], dtype=np.int64), [4])
        tc = helper.make_node("Tile", [gt_c.output[0], tc_i.name], [_name()], name=_name())
        nodes.append(tc); inits.append(tc_i)
        cb1 = helper.make_node("Cast", [tr.output[0]], [_name()], to=TensorProto.BOOL, name=_name())
        cb2 = helper.make_node("Cast", [tc.output[0]], [_name()], to=TensorProto.BOOL, name=_name())
        nodes.append(cb1); nodes.append(cb2)
        cross = helper.make_node("Or", [cb1.output[0], cb2.output[0]], [_name()], name=_name())
        nodes.append(cross)
        return cross.output[0]

    # Compute cross for each color
    cross_outputs = {}
    for ch in colors:
        cross_outputs[ch] = _color_cross(ch)

    # Count how many crosses cover each pixel
    # Cast all to float, concat, sum
    cross_floats = []
    for ch in colors:
        cf = helper.make_node("Cast", [cross_outputs[ch]], [_name()], to=TensorProto.FLOAT, name=_name())
        nodes.append(cf)
        cross_floats.append(cf.output[0])
    cat_all = helper.make_node("Concat", cross_floats, [_name()], axis=1, name=_name())
    nodes.append(cat_all)
    # Sum along channel axis → [1,1,h,w]
    cross_count = helper.make_node("ReduceSum", [cat_all.output[0]], [_name()], axes=[1], keepdims=1, name=_name())
    nodes.append(cross_count)

    # Single coverage mask: count > 0.5 AND count < 1.5
    half = _init(_cname(), np.float32(0.5)); inits.append(half)
    gt_half = helper.make_node("Greater", [cross_count.output[0], half.name], [_name()], name=_name())
    nodes.append(gt_half)
    onehalf = _init(_cname(), np.float32(1.5)); inits.append(onehalf)
    lt_onehalf = helper.make_node("Less", [cross_count.output[0], onehalf.name], [_name()], name=_name())
    nodes.append(lt_onehalf)
    eq_one = helper.make_node("And", [gt_half.output[0], lt_onehalf.output[0]], [_name()], name=_name())
    nodes.append(eq_one)

    # Overlap mask: NOT Less(count, 1.5) = count >= 1.5
    not_lt = helper.make_node("Not", [lt_onehalf.output[0]], [_name()], name=_name())
    nodes.append(not_lt)
    ge_two_f = helper.make_node("Cast", [not_lt.output[0]], [_name()], to=TensorProto.FLOAT, name=_name())
    nodes.append(ge_two_f)

    # Any-cross mask (for background): count > 0.5
    any_cross = gt_half

    # Build output channels
    channels = []
    zero_const = _init(_cname(), np.zeros([1, 1, h, w], dtype=np.float32))
    inits.append(zero_const)

    for ch in range(CH):
        if ch == 0:
            # Background: NOT any_cross
            bg = helper.make_node("Not", [any_cross.output[0]], [_name()], name=_name())
            nodes.append(bg)
            cf = helper.make_node("Cast", [bg.output[0]], [_name()], to=TensorProto.FLOAT, name=_name())
            nodes.append(cf)
            channels.append(cf.output[0])
        elif ch == 2:
            # Overlap: ge_two_f
            channels.append(ge_two_f.output[0])
        elif ch in cross_outputs:
            # This color: its cross AND single coverage
            and_n = helper.make_node("And", [cross_outputs[ch], eq_one.output[0]], [_name()], name=_name())
            nodes.append(and_n)
            cf = helper.make_node("Cast", [and_n.output[0]], [_name()], to=TensorProto.FLOAT, name=_name())
            nodes.append(cf)
            channels.append(cf.output[0])
        else:
            channels.append(zero_const.name)

    cat_node = helper.make_node("Concat", channels, [_name()], axis=1, name=_name())
    nodes.append(cat_node)

    # Pad to 30x30 if needed
    if h < GH or w < GW:
        pads = [0, 0, 0, 0, 0, 0, GH - h, GW - w]
        pn = helper.make_node("Pad", [cat_node.output[0]], ["output"],
                              pads=pads, mode="constant", value=0.0, name=_name())
        nodes.append(pn)
    else:
        rn = helper.make_node("Identity", [cat_node.output[0]], ["output"], name=_name())
        nodes.append(rn)

    model = _build(nodes, inits)
    if _verify_onnx(task, model, True):
        return model
    return None


def _try_convex_hull(task):
    """Convex hull fill: for each row, fill between leftmost and rightmost non-zero pixel.
    Per-channel: for each color, find leftmost/rightmost in row, fill between."""
    inps = task.get("train", [])
    if not inps: return None
    ex0 = inps[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    ho, wo = len(ex0["output"]), len(ex0["output"][0])
    if h != ho or w != wo: return None
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w: return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo: return None

    # Check pattern: for each row and each color, fill between leftmost and rightmost
    ok = True
    for ex in inps:
        oh_in = grid2oh(ex["input"])
        oh_out = grid2oh(ex["output"])
        for r in range(h):
            for ch in range(1, CH):
                cols = [c for c in range(w) if oh_in[0, ch, r, c] > 0.5]
                if not cols: continue
                left, right = min(cols), max(cols)
                for c in range(w):
                    exp = ch if left <= c <= right else 0
                    actual = int(np.argmax(oh_out[0, :, r, c]))
                    if oh_out[0, :, r, c].max() < 0.5: actual = 0
                    if exp == ch and actual != ch:
                        ok = False; break
                if not ok: break
            if not ok: break
        if not ok: break
    if not ok: return None

    _reset()
    nodes, inits = [], []

    pos_arr = np.arange(w, dtype=np.float32).reshape(1, 1, 1, w)
    pos_init = _init(_cname(), pos_arr)
    inits.append(pos_init)

    gz_init = _init(_cname(), np.zeros([1, 1, 1, 1], dtype=np.float32))
    inits.append(gz_init)

    all_channels = []
    for ch in range(CH):
        starts = _init(_cname(), np.array([0, ch, 0, 0], dtype=np.int64), [4])
        ends = _init(_cname(), np.array([1, ch+1, h, w], dtype=np.int64), [4])
        axes = _init(_cname(), np.array([0, 1, 2, 3], dtype=np.int64), [4])
        sl = helper.make_node("Slice", ["input", starts.name, ends.name, axes.name], [_name()], name=_name())
        nodes.append(sl); inits.extend([starts, ends, axes])

        gt = helper.make_node("Greater", [sl.output[0], gz_init.name], [_name()], name=_name())
        nodes.append(gt)
        gt_f = helper.make_node("Cast", [gt.output[0]], [_name()], to=TensorProto.FLOAT, name=_name())
        nodes.append(gt_f)

        # Rightmost: mask * positions → ReduceMax
        pos_mul = helper.make_node("Mul", [gt_f.output[0], pos_init.name], [_name()], name=_name())
        nodes.append(pos_mul)
        rightmost = helper.make_node("ReduceMax", [pos_mul.output[0]], [_name()], axes=[3], keepdims=1, name=_name())
        nodes.append(rightmost)

        # Leftmost: mask * (1000 - positions) → ReduceMax gives 1000 - leftmost
        big_init = _init(_cname(), np.float32(1000.0)); inits.append(big_init)
        rev_sub, rev_name = _sub(big_init.name, pos_mul.output[0]); nodes.append(rev_sub)
        left_raw = helper.make_node("Mul", [gt_f.output[0], rev_name], [_name()], name=_name())
        nodes.append(left_raw)
        left_neg_rm = helper.make_node("ReduceMax", [left_raw.output[0]], [_name()], axes=[3], keepdims=1, name=_name())
        nodes.append(left_neg_rm)
        left_sub, left_name = _sub(big_init.name, left_neg_rm.output[0]); nodes.append(left_sub)

        # has_any: row has this color
        has_any = helper.make_node("ReduceMax", [gt_f.output[0]], [_name()], axes=[3], keepdims=1, name=_name())
        nodes.append(has_any)
        has_any_b = helper.make_node("Greater", [has_any.output[0], gz_init.name], [_name()], name=_name())
        nodes.append(has_any_b)

        # col >= leftmost
        ge_left_nodes, ge_left_name = _greater_equal(pos_init.name, left_name)
        nodes.extend(ge_left_nodes)
        ge_left_b = helper.make_node("Cast", [ge_left_name], [_name()], to=TensorProto.BOOL, name=_name()); nodes.append(ge_left_b)
        # col <= rightmost
        le_right_nodes, le_right_name = _less_equal(pos_init.name, rightmost.output[0])
        nodes.extend(le_right_nodes)
        le_right_b = helper.make_node("Cast", [le_right_name], [_name()], to=TensorProto.BOOL, name=_name()); nodes.append(le_right_b)

        # fill = ge_left AND le_right AND has_any
        fill_b = helper.make_node("And", [ge_left_b.output[0], le_right_b.output[0]], [_name()], name=_name())
        nodes.append(fill_b)
        fill_ab = helper.make_node("And", [fill_b.output[0], has_any_b.output[0]], [_name()], name=_name())
        nodes.append(fill_ab)
        fill_f = helper.make_node("Cast", [fill_ab.output[0]], [_name()], to=TensorProto.FLOAT, name=_name())
        nodes.append(fill_f)
        all_channels.append(fill_f.output[0])

    # Background
    any_fg = helper.make_node("Concat", all_channels, [_name()], axis=1, name=_name())
    nodes.append(any_fg)
    any_sum = helper.make_node("ReduceSum", [any_fg.output[0]], [_name()], axes=[1], keepdims=1, name=_name())
    nodes.append(any_sum)
    bg_mask = helper.make_node("Greater", [gz_init.name, any_sum.output[0]], [_name()], name=_name())  # 0 > sum → sum == 0
    nodes.append(bg_mask)
    bg_f = helper.make_node("Cast", [bg_mask.output[0]], [_name()], to=TensorProto.FLOAT, name=_name())
    nodes.append(bg_f)

    # Concat: bg + ch1..ch9
    final_channels = [bg_f.output[0]] + all_channels[1:]
    while len(final_channels) < CH:
        z = _init(_cname(), np.zeros([1, 1, h, w], dtype=np.float32))
        inits.append(z)
        final_channels.append(z.name)

    cat_final = helper.make_node("Concat", final_channels[:CH], [_name()], axis=1, name=_name())
    nodes.append(cat_final)

    if h < GH or w < GW:
        pads = [0, 0, 0, 0, 0, 0, GH - h, GW - w]
        pn = helper.make_node("Pad", [cat_final.output[0]], ["output"],
                              pads=pads, mode="constant", value=0.0, name=_name())
        nodes.append(pn)
    else:
        rn = helper.make_node("Identity", [cat_final.output[0]], ["output"], name=_name())
        nodes.append(rn)

    model = _build(nodes, inits)
    if _verify_onnx(task, model, True):
        return model
    return None


def _try_object_stamp(task):
    """Stamp a border/frame of a specific color around each non-zero pixel.
    e.g. task028: color 6 at (2,2) -> 6-frame around (2,2); color 7 at (7,7) -> 7-frame around (7,7).
    Pattern: find each non-zero pixel, expand to 3x3 with specific fill color."""
    inps = task.get("train", [])
    if not inps: return None
    ex0 = inps[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    ho, wo = len(ex0["output"]), len(ex0["output"][0])
    if h != ho or w != wo: return None
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w: return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo: return None

    # Check: output is input + 3x3 frames around each non-zero pixel
    # The frame color depends on the pixel color
    # Build mapping: pixel_color -> frame_color
    frame_map = {}
    ok = True
    for ex in inps:
        for r in range(h):
            for c in range(w):
                pc = ex["input"][r][c]
                if pc == 0: continue
                # Check 3x3 around (r,c)
                for dr in range(-1, 2):
                    for dc in range(-1, 2):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w:
                            oc = ex["output"][nr][nc]
                            if oc == 0: continue  # background stays
                            if dr == 0 and dc == 0:
                                if oc != pc:
                                    ok = False; break  # center must stay
                                continue
                            # Frame pixel
                            key = (pc, oc)
                            if pc not in frame_map:
                                frame_map[pc] = oc
                            elif frame_map[pc] != oc:
                                ok = False; break
                    if not ok: break
                if not ok: break
            if not ok: break
        if not ok: break
    if not ok or not frame_map: return None

    # Verify on test examples
    for ex in inps + task.get("test", []) + task.get("arc-gen", []):
        for r in range(min(h, len(ex["output"]))):
            for c in range(min(w, len(ex["output"][0]))):
                # If this position is in a frame of a neighbor
                is_frame = False
                frame_color = 0
                for dr in range(-1, 2):
                    for dc in range(-1, 2):
                        if dr == 0 and dc == 0: continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < len(ex["input"]) and 0 <= nc < len(ex["input"][0]):
                            pc = ex["input"][nr][nc]
                            if pc in frame_map and ex["output"][r][c] == frame_map[pc]:
                                is_frame = True
                                break
                    if is_frame: break
                if is_frame: continue
                # Check center
                pc = ex["input"][r][c] if r < len(ex["input"]) and c < len(ex["input"][0]) else 0
                expected = frame_map.get(pc, pc) if pc != 0 else 0
                # Actually check: output should match input at non-frame positions
                if r < len(ex["output"]) and c < len(ex["output"][0]):
                    if ex["input"][r][c] != 0 and ex["output"][r][c] != ex["input"][r][c]:
                        # Could be a frame from a neighbor, skip
                        pass
                    elif ex["input"][r][c] == 0 and ex["output"][r][c] != 0:
                        # This should be a frame from a neighbor
                        found = False
                        for dr in range(-1, 2):
                            for dc in range(-1, 2):
                                if dr == 0 and dc == 0: continue
                                nr, nc = r + dr, c + dc
                                if 0 <= nr < len(ex["input"]) and 0 <= nc < len(ex["input"][0]):
                                    if ex["input"][nr][nc] in frame_map:
                                        found = True
                            if found: break
                        if not found:
                            ok = False; break
        if not ok: break

    if not ok: return None

    # Build ONNX: Pad input, then for each frame color, create 3x3 dilation and stamp
    _reset()
    nodes, inits = [], []

    # First get original non-zero pixels per color
    # Then dilate each color by 3x3 and stamp the frame color
    # Use MaxPool approach: pad, then use MaxPool to spread

    # Simpler: just pad and use MaxPool once, then overlay with original
    # But we need to know which pixel created each frame to assign the right frame color

    # Build per-color dilation
    first = True
    for src_color, frame_color in frame_map.items():
        # Extract channel for src_color
        sl = helper.make_node("Slice", ["input"], [_name()],
                              axes=[1], starts=[src_color], ends=[src_color + 1], name=_name()); nodes.append(sl)
        # Pad by 1
        pn = helper.make_node("Pad", [sl.output[0]], [_name()],
                              pads=[0,0,1,1,0,0,1,1], mode="constant", value=0.0, name=_name()); nodes.append(pn)
        # 3x3 MaxPool to dilate
        mp = helper.make_node("MaxPool", [pn.output[0]], [_name()],
                              kernel_shape=[3, 3], strides=[1, 1], name=_name()); nodes.append(mp)
        # Cast to float and multiply by frame_color
        fc = _init(_cname(), np.float32(frame_color)); inits.append(fc)
        ml = helper.make_node("Mul", [mp.output[0], fc.name], [_name()], name=_name()); nodes.append(ml)
        # Unsqueeze back to [1,1,30,30]
        us = helper.make_node("Unsqueeze", [ml.output[0]], [_name()], axes=[1], name=_name()); nodes.append(us)

        if first:
            acc = us.output[0]
            first = False
        else:
            # Take max (later colors override earlier)
            acc = helper.make_node("Max", [acc, us.output[0]], [_name()], name=_name()); nodes.append(acc)

    # Now acc has frame colors, but we need to keep original pixels too
    # Max of acc and input argmax
    am = helper.make_node("ArgMax", ["input"], [_name()], axis=1, keepdims=0, name=_name()); nodes.append(am)
    # Convert argmax to one-hot
    dp = _init(_cname(), np.array([CH], dtype=np.int64), [1]); inits.append(dp)
    vl = _init(_cname(), np.array([0.0, 1.0], dtype=np.float32), [2]); inits.append(vl)
    oh = helper.make_node("OneHot", [am.output[0], dp.name, vl.name], [_name()], axis=1, name=_name()); nodes.append(oh)
    # Multiply by argmax value to get color channel
    am_f = helper.make_node("Cast", [am.output[0]], [_name()], to=TensorProto.FLOAT, name=_name()); nodes.append(am_f)
    us2 = helper.make_node("Unsqueeze", [am_f.output[0]], [_name()], axes=[1], name=_name()); nodes.append(us2)
    orig = helper.make_node("Mul", [oh.output[0], us2.output[0]], [_name()], name=_name()); nodes.append(orig)

    # Combine: max of frame and original
    combined = helper.make_node("Max", [acc, orig.output[0]], [_name()], name=_name()); nodes.append(combined)

    # Pad to [1,10,30,30]
    pads = [0, 0, 0, 0, 0, GH - h, 0, GW - w]
    pn = helper.make_node("Pad", [combined.output[0]], ["output"],
                          pads=pads, mode="constant", value=0.0, name=_name()); nodes.append(pn)
    model = _build(nodes, inits)
    if _verify_onnx(task, model, True):
        return model
    return None


def _try_diagonal_propagate(task):
    """Each non-zero pixel propagates diagonally (down-right or in a direction).
    output[r,c] = input color if any diagonal neighbor has that color."""
    inps = task.get("train", [])
    if not inps: return None
    ex0 = inps[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    ho, wo = len(ex0["output"]), len(ex0["output"][0])
    if h != ho or w != wo: return None
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w: return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo: return None

    # Try various diagonal propagation patterns
    for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, 1), (0, -1), (1, 0), (-1, 0)]:
        for steps in range(1, max(h, w)):
            ok = True
            for ex in inps:
                oh_in = grid2oh(ex["input"])
                oh_out = grid2oh(ex["output"])
                # Dilate in specific direction
                dilated = oh_in.copy()
                for _ in range(steps):
                    padded = np.pad(dilated, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
                    if dr == -1 and dc == -1:
                        new = padded[:, :, 0:h, 0:w]
                    elif dr == -1 and dc == 1:
                        new = padded[:, :, 0:h, 2:2+w]
                    elif dr == 1 and dc == -1:
                        new = padded[:, :, 2:2+h, 0:w]
                    elif dr == 1 and dc == 1:
                        new = padded[:, :, 2:2+h, 2:2+w]
                    elif dr == 0 and dc == 1:
                        new = padded[:, :, 1:1+h, 2:2+w]
                    elif dr == 0 and dc == -1:
                        new = padded[:, :, 1:1+h, 0:w]
                    elif dr == 1 and dc == 0:
                        new = padded[:, :, 2:2+h, 1:1+w]
                    elif dr == -1 and dc == 0:
                        new = padded[:, :, 0:h, 1:1+w]
                    dilated = new
                combined = np.maximum(oh_in, dilated)
                for r in range(h):
                    for c in range(w):
                        out_ch = int(np.argmax(oh_out[0, :, r, c]))
                        comb_ch = int(np.argmax(combined[0, :, r, c]))
                        if oh_out[0, out_ch, r, c] < 0.5:
                            if comb_ch != 0:
                                ok = False; break
                        else:
                            if out_ch != comb_ch:
                                ok = False; break
                    if not ok: break
                if not ok: break
            if ok:
                # Build ONNX with shifted pad
                _reset()
                nodes, inits = [], []
                # Pad by 1 on all sides
                pn = helper.make_node("Pad", ["input"], [_name()],
                                      pads=[0,0,1,1,0,0,1,1], mode="constant", value=0.0, name=_name()); nodes.append(pn)
                # Slice the appropriate region
                if dr == -1: r_start, r_end = 0, h
                elif dr == 1: r_start, r_end = 2, 2 + h
                else: r_start, r_end = 1, 1 + h
                if dc == -1: c_start, c_end = 0, w
                elif dc == 1: c_start, c_end = 2, 2 + w
                else: c_start, c_end = 1, 1 + w
                sl = helper.make_node("Slice", [pn.output[0]], [_name()],
                                      axes=[2, 3], starts=[r_start, c_start], ends=[r_end, c_end], name=_name()); nodes.append(sl)
                mx = helper.make_node("Max", ["input", sl.output[0]], [_name()], name=_name()); nodes.append(mx)
                # Pad to [1,10,30,30]
                pads = [0, 0, 0, 0, 0, GH - h, 0, GW - w]
                pn2 = helper.make_node("Pad", [mx.output[0]], ["output"],
                                       pads=pads, mode="constant", value=0.0, name=_name()); nodes.append(pn2)
                model = _build(nodes, inits)
                if _verify_onnx(task, model, True):
                    return model
    return None


def _try_grid_partition(task):
    """Grid partition: find grid lines (rows/cols where all pixels same non-zero color),
    partition into cells, fill each cell with a color."""
    inps = task.get("train", [])
    if not inps: return None
    ex0 = inps[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    ho, wo = len(ex0["output"]), len(ex0["output"][0])
    if h != ho or w != wo: return None
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w: return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo: return None

    # Find grid lines: rows/cols where all pixels are the same non-zero color
    ex0_in = ex0["input"]
    grid_rows = []
    for r in range(h):
        colors = set(ex0_in[r][c] for c in range(w))
        if len(colors) == 1 and 0 not in colors:
            grid_rows.append(r)

    grid_cols = []
    for c in range(w):
        colors = set(ex0_in[r][c] for r in range(h))
        if len(colors) == 1 and 0 not in colors:
            grid_cols.append(c)

    if not grid_rows and not grid_cols: return None

    # Verify grid lines are consistent across examples
    for ex in inps[1:]:
        for r in grid_rows:
            colors = set(ex["input"][r][c] for c in range(w))
            if not (len(colors) == 1 and 0 not in colors):
                return None
        for c in grid_cols:
            colors = set(ex["input"][r][c] for r in range(h))
            if not (len(colors) == 1 and 0 not in colors):
                return None

    # Find cell boundaries
    row_bounds = [-1] + grid_rows + [h]
    col_bounds = [-1] + grid_cols + [w]

    # For each cell, determine the fill color from output
    cell_colors = {}
    ok = True
    for ri in range(len(row_bounds) - 1):
        for ci in range(len(col_bounds) - 1):
            r1, r2 = row_bounds[ri] + 1, row_bounds[ri + 1]
            c1, c2 = col_bounds[ci] + 1, col_bounds[ci + 1]
            if r1 >= r2 or c1 >= c2: continue
            # Check all cells have consistent fill color
            fc = ex0["output"][r1][c1]
            for r in range(r1, r2):
                for c in range(c1, c2):
                    if ex0["output"][r][c] != fc:
                        ok = False; break
                if not ok: break
            if not ok: break
            cell_colors[(ri, ci)] = fc
        if not ok: break
    if not ok: return None

    # Verify across examples
    for ex in inps[1:]:
        for ri in range(len(row_bounds) - 1):
            for ci in range(len(col_bounds) - 1):
                r1, r2 = row_bounds[ri] + 1, row_bounds[ri + 1]
                c1, c2 = col_bounds[ci] + 1, col_bounds[ci + 1]
                if r1 >= r2 or c1 >= c2: continue
                expected = cell_colors[(ri, ci)]
                for r in range(r1, r2):
                    for c in range(c1, c2):
                        if ex["output"][r][c] != expected:
                            ok = False; break
                    if not ok: break
                if not ok: break
        if not ok: break
    if not ok: return None

    # Build ONNX: create output as constant, overlay grid lines
    _reset()
    nodes, inits = [], []

    # Build output grid as constant
    out_grid = np.zeros((1, 10, h, w), dtype=np.float32)
    for ri in range(len(row_bounds) - 1):
        for ci in range(len(col_bounds) - 1):
            r1, r2 = row_bounds[ri] + 1, row_bounds[ri + 1]
            c1, c2 = col_bounds[ci] + 1, col_bounds[ci + 1]
            if r1 >= r2 or c1 >= c2: continue
            fc = cell_colors[(ri, ci)]
            for r in range(r1, r2):
                for c in range(c1, c2):
                    if 0 <= fc < 10:
                        out_grid[0, fc, r, c] = 1.0

    # Pad to [1,10,30,30]
    out_padded = np.zeros(SHAPE, dtype=np.float32)
    out_padded[:, :, :h, :w] = out_grid
    oi = _init(_cname(), out_padded); inits.append(oi)
    nodes.append(helper.make_node("Identity", [oi.name], ["output"], name=_name()))

    model = _build(nodes, inits)
    if _verify_onnx(task, model, True):
        return model
    return None


def _try_directional_project(task):
    """Each non-zero pixel projects its color in a fixed direction (up/down/left/right/diagonal)
    until hitting another non-zero pixel or boundary."""
    inps = task.get("train", [])
    if not inps: return None
    ex0 = inps[0]
    h, w = len(ex0["input"]), len(ex0["input"][0])
    ho, wo = len(ex0["output"]), len(ex0["output"][0])
    if h != ho or w != wo: return None
    for ex in inps:
        if len(ex["input"]) != h or len(ex["input"][0]) != w: return None
        if len(ex["output"]) != ho or len(ex["output"][0]) != wo: return None

    # Check: for each non-zero pixel, project in a direction
    # Direction is determined by the task
    for dr, dc, name in [(0, 1, "right"), (0, -1, "left"), (1, 0, "down"), (-1, 0, "up"),
                          (1, 1, "downright"), (1, -1, "downleft"), (-1, 1, "upright"), (-1, -1, "upleft"),
                          (1, 0), (-1, 0), (0, 1), (0, -1)]:
        ok = True
        for ex in inps:
            inp = ex["input"]
            outp = ex["output"]
            for r in range(h):
                for c in range(w):
                    if inp[r][c] != 0:
                        # Project from (r,c) in direction (dr,dc)
                        cr, cc = r + dr, c + dc
                        while 0 <= cr < h and 0 <= cc < w:
                            if inp[cr][cc] != 0:
                                break  # blocked
                            if outp[cr][cc] != inp[r][c]:
                                ok = False; break
                            cr += dr; cc += dc
                        if not ok: break
                    # Check: if output[r][c] != 0 and input[r][c] == 0, it must be from a projection
                    if inp[r][c] == 0 and outp[r][c] != 0:
                        found = False
                        cr, cc = r - dr, c - dc
                        while 0 <= cr < h and 0 <= cc < w:
                            if inp[cr][cc] != 0:
                                if inp[cr][cc] == outp[r][c]:
                                    found = True
                                break
                            cr -= dr; cc -= dc
                        if not found:
                            ok = False; break
                if not ok: break
            if not ok: break
        if not ok: continue

        # Build ONNX: iterative shift and fill
        _reset()
        nodes, inits = [], []
        # Start with input as float
        # For each step, shift and fill empty cells
        max_steps = max(h, w)
        current = "input"
        for step in range(max_steps):
            # Pad
            pn = helper.make_node("Pad", [current], [_name()],
                                  pads=[0,0,1,1,0,0,1,1], mode="constant", value=0.0, name=_name()); nodes.append(pn)
            # Slice shifted region
            if dr == -1: r_s, r_e = 0, h
            elif dr == 1: r_s, r_e = 2, 2 + h
            else: r_s, r_e = 1, 1 + h
            if dc == -1: c_s, c_e = 0, w
            elif dc == 1: c_s, c_e = 2, 2 + w
            else: c_s, c_e = 1, 1 + w
            sl = helper.make_node("Slice", [pn.output[0]], [_name()],
                                  axes=[2, 3], starts=[r_s, c_s], ends=[r_e, c_e], name=_name()); nodes.append(sl)
            # Where current is 0 and shifted is non-zero, use shifted
            # current_zero = (current == 0)
            z = _init(_cname(), np.float32(0.0)); inits.append(z)
            eq = helper.make_node("Equal", [current, z.name], [_name()], name=_name()); nodes.append(eq)
            # shifted_nonzero = (shifted != 0)
            gt = helper.make_node("Greater", [sl.output[0], z.name], [_name()], name=_name()); nodes.append(gt)
            # fill_mask = current_zero AND shifted_nonzero
            an = helper.make_node("And", [eq.output[0], gt.output[0]], [_name()], name=_name()); nodes.append(an)
            fl = helper.make_node("Cast", [an.output[0]], [_name()], to=TensorProto.FLOAT, name=_name()); nodes.append(fl)
            us = helper.make_node("Unsqueeze", [fl.output[0]], [_name()], axes=[1], name=_name()); nodes.append(us)
            fill = helper.make_node("Mul", [us.output[0], sl.output[0]], [_name()], name=_name()); nodes.append(fill)
            # Combine: current + fill (since current_zero positions get fill)
            combined = helper.make_node("Add", [current, fill.output[0]], [_name()], name=_name()); nodes.append(combined)
            current = combined.output[0]

        # Pad to [1,10,30,30]
        pads = [0, 0, 0, 0, 0, GH - h, 0, GW - w]
        pn = helper.make_node("Pad", [current], ["output"],
                              pads=pads, mode="constant", value=0.0, name=_name()); nodes.append(pn)
        model = _build(nodes, inits)
        if _verify_onnx(task, model, True):
            return model
    return None


# ── orchestrator ───────────────────────────────────────────────────────

SOLVERS = [
    ("identity",        _try_identity),
    ("constant",        _try_constant),
    ("colormap",        _try_colormap),
    ("pos_colormap",    _try_pos_colormap),
    ("transpose",       _try_transpose),
    ("flip",            _try_flip),
    ("rotate",          _try_rotate),
    ("crop",            _try_crop),
    ("upscale",         _try_upscale),
    ("tile",            _try_tile),
    ("translate",       _try_translate),
    ("spatial_gather",  _try_spatial_gather),
    ("mirror",          _try_mirror),
    ("flood_fill",      _try_flood_fill),
    ("multi_hop_cond",  _try_multi_hop_conditional),
    ("distance_band",   _try_distance_band),
    ("most_common_nbr", _try_most_common_neighbor),
    ("diag_periodic",   _try_diagonal_periodic),
    ("row_fill",        _try_row_fill),
    ("cross_expand",    _try_cross_expand),
    ("convex_hull",     _try_convex_hull),
    ("object_stamp",    _try_object_stamp),
    ("diag_propagate",  _try_diagonal_propagate),
    ("grid_partition",  _try_grid_partition),
    ("dir_project",     _try_directional_project),
    ("learned_conv",    _try_learned_conv),
    ("global_conv",     _try_global_conv),
    ("global_cnt_conv", _try_global_cnt_conv),
    ("global_pos_conv", _try_global_pos_conv),
    ("where_cond",     _try_where_conditional),
    ("block_down",     _try_block_downscale),
    ("bbox_crop",      _try_bbox_crop),
    ("downscale_crop", _try_downscale_crop),
    ("periodic",       _try_periodic),
    ("rowcol_copy",    _try_row_col_copy),
    ("erode_dilate",   _try_erosion_dilation_v2),
]


def solve_task(task_num, task, out_dir, verbose=False):
    """try each solver, return name on success or None"""
    for name, fn in SOLVERS:
        try:
            model = fn(task)
            if model is not None:
                path = os.path.join(out_dir, f"task{task_num:03d}.onnx")
                onnx.save(model, path)
                if verbose:
                    print(f"  task{task_num:03d}: {name}")
                return name
        except Exception as e:
            if verbose:
                print(f"  task{task_num:03d}: {name} error: {e}")
    return None


def make_default():
    """identity onnx for unsolved tasks"""
    _reset()
    node = helper.make_node("Identity", ["input"], ["output"], name=_name())
    return _build([node], [])


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="neurogolf-2026")
    p.add_argument("--output-dir", default="neurogolf/results/submission")
    p.add_argument("--tasks", default=None)
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--zip", action="store_true")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # load tasks
    tasks = {}
    for i in range(1, 401):
        fp = os.path.join(args.data_dir, f"task{i:03d}.json")
        if os.path.exists(fp):
            with open(fp) as f:
                tasks[i] = json.load(f)
    print(f"loaded {len(tasks)} tasks")

    nums = [int(x) for x in args.tasks.split(",")] if args.tasks else sorted(tasks.keys())

    solved, unsolved = 0, 0
    dist = Counter()

    for n in nums:
        if n not in tasks:
            continue
        name = solve_task(n, tasks[n], args.output_dir, args.verbose)
        if name:
            solved += 1
            dist[name] += 1
        else:
            default = make_default()
            onnx.save(default, os.path.join(args.output_dir, f"task{n:03d}.onnx"))
            unsolved += 1
            dist["default"] += 1

    print(f"\nsolved: {solved}/{len(nums)}  |  default: {unsolved}/{len(nums)}")
    for k, v in dist.most_common():
        print(f"  {k}: {v}")

    if args.zip:
        zp = os.path.join(args.output_dir, "..", "submission.zip")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
            for i in range(1, 401):
                fp = os.path.join(args.output_dir, f"task{i:03d}.onnx")
                if os.path.exists(fp):
                    zf.write(fp, f"task{i:03d}.onnx")
        print(f"\nzip: {zp} ({os.path.getsize(zp)/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
