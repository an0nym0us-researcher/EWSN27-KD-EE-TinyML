"""
MAX_POOL_2D check of Section 4.1: replace the early-exit head's REDUCE_MAX (global max pooling,
~8.9 ms on the Nano 33 BLE with the reference kernel) by an equivalent MAX_POOL_2D (1, W) in the INT8 front model of the
deployed run (Topology D, run 5), and check whether accuracy changes. No retraining: same weights, graph edit only.

The 60/20/20 converter gave the REDUCE_MAX output a different zero point than its input (2 vs 0), so the edit is not
automatically bit-identical: MAX_POOL_2D keeps the input quantization (a max is exact in it) and the next layer reads the
values with that quantization instead of the requantized ones.

Pre-registered criterion (fixed before looking at results, 2026-11-27): accuracy is "maintained" if, on the test split,
early-exit accuracy and dynamic-system accuracy (T_c and tau* re-selected on validation with the paper's rule) each
change by at most 0.1 pp, and tau* is unchanged.
usage: KDEE_DATA=<data> uv run --no-project --python 3.11 --with tensorflow==2.15.1 --with hdf5storage --with scikit-learn \
       python check_maxpool.py
"""
import json
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as S
import flatbuffers

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "analysis"))
from common.data import load_split  # noqa: E402
from common.export import front_back_probs  # noqa: E402
import per_run_threshold as prt  # noqa: E402

RUN_DIR = os.path.join(REPO, "results", "60-20-20", "topologies", "D", "5")


def patch(buf):
    m = S.ModelT.InitFromObj(S.Model.GetRootAsModel(buf, 0))
    g = m.subgraphs[0]
    code = lambda op: max(m.operatorCodes[op.opcodeIndex].builtinCode, m.operatorCodes[op.opcodeIndex].deprecatedBuiltinCode)  # noqa: E731
    pool_idx = next((i for i, c in enumerate(m.operatorCodes) if max(c.builtinCode, c.deprecatedBuiltinCode) == S.BuiltinOperator.MAX_POOL_2D), None)
    if pool_idx is None:
        oc = S.OperatorCodeT(); oc.builtinCode = S.BuiltinOperator.MAX_POOL_2D; oc.deprecatedBuiltinCode = S.BuiltinOperator.MAX_POOL_2D; oc.version = 2
        m.operatorCodes.append(oc); pool_idx = len(m.operatorCodes) - 1
    info = {}
    for op in g.operators:
        if code(op) != S.BuiltinOperator.REDUCE_MAX:
            continue
        x, y = g.tensors[op.inputs[0]], g.tensors[op.outputs[0]]
        info = {"in_shape": list(map(int, x.shape)), "out_shape": list(map(int, y.shape)),
                "in_scale": float(x.quantization.scale[0]), "in_zp": int(x.quantization.zeroPoint[0]),
                "out_scale": float(y.quantization.scale[0]), "out_zp": int(y.quantization.zeroPoint[0])}
        assert x.shape[1] == 1 and list(y.shape) == [1, x.shape[3]], (x.shape, y.shape)
        W = int(x.shape[2])
        o = S.Pool2DOptionsT(); o.padding = S.Padding.VALID; o.strideW = W; o.strideH = 1
        o.filterWidth = W; o.filterHeight = 1; o.fusedActivationFunction = S.ActivationFunctionType.NONE
        op.opcodeIndex = pool_idx; op.builtinOptionsType = S.BuiltinOptions.Pool2DOptions; op.builtinOptions = o
        op.inputs = [op.inputs[0]]
        y.shape = np.array([1, 1, 1, int(x.shape[3])], dtype=np.int32)
        if y.shapeSignature is not None and len(y.shapeSignature):
            y.shapeSignature = np.array(y.shape, dtype=np.int32)
        y.quantization.scale = np.array(x.quantization.scale); y.quantization.zeroPoint = np.array(x.quantization.zeroPoint)
    assert info, "no REDUCE_MAX found"
    b = flatbuffers.Builder(1024); b.Finish(m.Pack(b), b"TFL3")
    return bytes(b.Output()), info


def interp(buf):
    it = tf.lite.Interpreter(model_content=buf); it.allocate_tensors(); return it


def evaluate(front_buf, back_buf, Xv, yv, Xt, yt):
    fv, bv = front_back_probs(interp(front_buf), interp(back_buf), Xv)
    ft, bt = front_back_probs(interp(front_buf), interp(back_buf), Xt)
    t_c = prt.fit_temperature(fv, yv)
    cv, ct = prt.apply_temperature(fv, t_c), prt.apply_temperature(ft, t_c)
    sweep = {tau: prt.system(cv, bv, yv, tau)["acc"] for tau in prt.THRESHOLDS}
    tau = next((t for t in prt.THRESHOLDS if sweep[t] >= prt.FLOOR), prt.THRESHOLDS[-1])
    s = prt.system(ct, bt, yt, tau)
    return {"T_c": t_c, "tau_star": tau, "val_ee_acc": float(np.mean(fv.argmax(1) == yv) * 100),
            "test_ee_acc": float(np.mean(ft.argmax(1) == yt) * 100), "test_final_acc": float(np.mean(bt.argmax(1) == yt) * 100),
            "test_system_acc": s["acc"], "test_final_share": s["final_share"]}, ft, ct, tau


def main():
    _, _, Xv, Yv, Xt, Yt = load_split("60/20/20")
    yv, yt = Yv.argmax(1), Yt.argmax(1)
    front = open(os.path.join(RUN_DIR, "front_model.tflite"), "rb").read()
    back = open(os.path.join(RUN_DIR, "back_model.tflite"), "rb").read()
    patched, info = patch(front)
    open(os.path.join(RUN_DIR, "front_model_maxpool.tflite"), "wb").write(patched)
    orig, ft0, ct0, tau0 = evaluate(front, back, Xv, yv, Xt, yt)
    new, ft1, ct1, tau1 = evaluate(patched, back, Xv, yv, Xt, yt)
    pub = json.load(open(os.path.join(REPO, "results", "60-20-20", "analysis", "threshold_per_run_logit_ts.json")))["runs"]["5"]
    out = {"reduce_max_quantization": info, "original": orig, "patched": new,
           "published_run5": {"T_c": pub["temperature"], "tau_star": pub["tau_star"], "test_system_acc": pub["test_at_tau_star"]["acc"],
                              "test_final_share": pub["test_at_tau_star"]["final_share"], "test_ee_acc": pub["test_ee_only_acc"]},
           "test_early_pred_agreement_pct": float(np.mean(ft0.argmax(1) == ft1.argmax(1)) * 100),
           "test_routing_agreement_pct_at_original_tau": float(np.mean((ct0.max(1) >= tau0) == (ct1.max(1) >= tau0)) * 100),
           "test_max_abs_prob_diff": float(np.abs(ft0 - ft1).max())}
    d_ee = new["test_ee_acc"] - orig["test_ee_acc"]; d_sys = new["test_system_acc"] - orig["test_system_acc"]
    out["criterion"] = {"delta_test_ee_pp": d_ee, "delta_test_system_pp": d_sys, "tau_unchanged": tau0 == tau1,
                        "maintained": abs(d_ee) <= 0.1 and abs(d_sys) <= 0.1 and tau0 == tau1}
    json.dump(out, open(os.path.join(HERE, "accuracy_check.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
