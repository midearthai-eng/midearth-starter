#!/usr/bin/env python3
"""Check that a fine-tuned ONNX file has exactly the base model's architecture.

MidEarth accepts only "fine-tuned weights on the exact provided architecture".
This script compares the two graphs the way a strict validator would: inputs,
outputs, every node (type, wiring, attributes), opset, and every initializer's
name, shape and dtype. Integer initializers (shape constants, version numbers)
must keep their exact values. Only float weights may change.

    python training/check_architecture.py models/foodcollector/base.onnx models/foodcollector/tuned.onnx
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

FLOAT_TYPES = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE,
               onnx.TensorProto.BFLOAT16}


def _io(values):
    out = []
    for v in values:
        t = v.type.tensor_type
        dims = [d.dim_param or d.dim_value for d in t.shape.dim]
        out.append((v.name, t.elem_type, tuple(dims)))
    return out


def compare(base_path, tuned_path) -> list:
    base, tuned = onnx.load(str(base_path)), onnx.load(str(tuned_path))
    problems = []
    if [(o.domain, o.version) for o in base.opset_import] != [(o.domain, o.version) for o in tuned.opset_import]:
        problems.append("opset imports differ")
    if _io(base.graph.input) != _io(tuned.graph.input):
        problems.append("graph inputs differ")
    if _io(base.graph.output) != _io(tuned.graph.output):
        problems.append("graph outputs differ")

    if len(base.graph.node) != len(tuned.graph.node):
        problems.append(f"node count {len(base.graph.node)} -> {len(tuned.graph.node)}")
    for i, (a, b) in enumerate(zip(base.graph.node, tuned.graph.node)):
        if (a.op_type, list(a.input), list(a.output)) != (b.op_type, list(b.input), list(b.output)):
            problems.append(f"node {i} ({a.op_type} {a.name}) changed type or wiring")
        elif [x.SerializeToString() for x in a.attribute] != [x.SerializeToString() for x in b.attribute]:
            problems.append(f"node {i} ({a.op_type} {a.name}) changed attributes")

    bi = {t.name: t for t in base.graph.initializer}
    ti = {t.name: t for t in tuned.graph.initializer}
    if set(bi) != set(ti):
        problems.append(f"initializer names differ: missing {sorted(set(bi) - set(ti))[:5]}, "
                        f"extra {sorted(set(ti) - set(bi))[:5]}")
    for name in sorted(set(bi) & set(ti)):
        a, b = bi[name], ti[name]
        if a.data_type != b.data_type or list(a.dims) != list(b.dims):
            problems.append(f"initializer {name}: dtype or shape changed")
        elif a.data_type not in FLOAT_TYPES and not np.array_equal(
                numpy_helper.to_array(a), numpy_helper.to_array(b)):
            problems.append(f"initializer {name}: integer constant changed (must stay identical)")
        elif a.data_type in FLOAT_TYPES and not np.all(np.isfinite(numpy_helper.to_array(b))):
            problems.append(f"initializer {name}: contains NaN or inf")
    return problems


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    problems = compare(Path(sys.argv[1]), Path(sys.argv[2]))
    if problems:
        print("Architecture mismatch:")
        print("\n".join(f"  - {p}" for p in problems))
        return 1
    print("OK: same architecture, only float weights differ.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
