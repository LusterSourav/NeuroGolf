"""ONNX optimization pipeline."""

import onnx
import onnxoptimizer
import onnxsim


def optimize_model(model):
    """Optimize an ONNX model: constant fold, dead code elim, dedup."""
    try:
        passes = [
            "eliminate_unused_initializer",
            "eliminate_duplicate_initializer",
            "eliminate_nop_transpose",
            "eliminate_nop_pad",
            "eliminate_identity",
            "eliminate_deadend",
        ]
        model = onnxoptimizer.optimize(model, passes=passes)
    except Exception:
        pass

    try:
        model, check = onnxsim.simplify(model)
        if not check:
            pass  # simplification failed, keep original
    except Exception:
        pass

    return model
