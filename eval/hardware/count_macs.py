"""
Counts the multiply-accumulate operations (MACs) per inference of the models in Table 3 from their INT8 TFLite files
(CONV_2D, DEPTHWISE_CONV_2D and FULLY_CONNECTED; pooling, reductions and softmax are not counted).
Topology D static is read from the C array that was measured (hardware/firmware/static_d/models.h).
The expected MACs of the dynamic system are front + final-exit share x back.
usage: uv run --no-project --with tflite python hardware/count_macs.py
"""
import os
import re

import tflite
from tflite.BuiltinOperator import BuiltinOperator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {v: k for k, v in BuiltinOperator.__dict__.items() if not k.startswith("_")}


def macs(buf):
    m = tflite.Model.GetRootAsModel(buf, 0)
    g = m.Subgraphs(0)
    total = 0
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        code = m.OperatorCodes(op.OpcodeIndex())
        name = NAMES.get(max(code.BuiltinCode(), code.DeprecatedBuiltinCode()))
        shape = lambda t: list(g.Tensors(t).ShapeAsNumpy())  # noqa: E731
        if name == "CONV_2D":
            o, w = shape(op.Outputs(0)), shape(op.Inputs(1))
            total += o[1] * o[2] * o[3] * w[1] * w[2] * w[3]
        elif name == "DEPTHWISE_CONV_2D":
            o, w = shape(op.Outputs(0)), shape(op.Inputs(1))
            total += o[1] * o[2] * o[3] * w[1] * w[2]
        elif name == "FULLY_CONNECTED":
            w = shape(op.Inputs(1))
            total += w[0] * w[1]
    return total


def from_header(path):
    return bytes(int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{2})", open(path).read()))


def main():
    r = os.path.join(ROOT, "results", "60-20-20")
    models = {
        "D_static": from_header(os.path.join(ROOT, "hardware", "firmware", "static_d", "models.h")),
        "D_front": open(os.path.join(r, "topologies", "D", "5", "front_model.tflite"), "rb").read(),
        "D_back": open(os.path.join(r, "topologies", "D", "5", "back_model.tflite"), "rb").read(),
        "baseline_small": open(os.path.join(r, "baselines", "small_0.tflite"), "rb").read(),
        "baseline_medium": open(os.path.join(r, "baselines", "medium_0.tflite"), "rb").read(),
    }
    out = {k: macs(v) for k, v in models.items()}
    for k, v in out.items():
        print(f"{k:16s} {v / 1e6:.3f} M")
    import json
    s = json.load(open(os.path.join(r, "analysis", "threshold_per_run_logit_ts.json")))["summary"]
    share = s["test_at_tau_star.final_share"]["mean"] / 100
    print(f"{'D_dynamic':16s} {(out['D_front'] + share * out['D_back']) / 1e6:.3f} M (expected, mean final-exit share "
          f"{share * 100:.2f}% at tau*)")


if __name__ == "__main__":
    main()
