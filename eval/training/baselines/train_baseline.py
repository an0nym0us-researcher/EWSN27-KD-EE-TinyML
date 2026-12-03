"""
Compact non-branching baselines (Table 3): one run of the small or medium single-exit CNN, QAT, no teacher.
EarlyStopping(val_accuracy, patience 30, restore_best_weights), ReduceLROnPlateau(val_loss, 0.1, 10, 1e-5, min 1e-4),
batch 256, up to 128 epochs. Validation and test accuracy on the restored weights; the INT8 TFLite size is the Flash
footprint. The run id is the seed.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common import runtime  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacity", choices=["small", "medium"], required=True)
    ap.add_argument("--run-id", type=int, required=True)
    ap.add_argument("--split", default="60/20/20")
    ap.add_argument("--max-epochs", type=int, default=128)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    gpu = runtime.setup(args.run_id, args.gpu)

    import tensorflow as tf
    import tensorflow_model_optimization as tfmot
    from common.data import IN_DIM, NUM_CLASSES, load_split
    from common.export import convert_int8_tflite
    from common.models import build_baseline_cnn
    from common.paths import results_dir

    t_start = time.time()
    X_train, X_train_label, X_val, X_val_label, X_test, X_test_label = load_split(args.split)

    model = build_baseline_cnn(args.capacity, IN_DIM, NUM_CLASSES)
    param_count = model.count_params()
    q_model = tfmot.quantization.keras.quantize_model(model)
    q_model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience, mode="max",
                                                      restore_best_weights=True)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=10, verbose=0,
                                                     min_delta=1e-5, cooldown=0, min_lr=1e-4)
    history = q_model.fit(X_train, X_train_label, batch_size=256, epochs=args.max_epochs, verbose=2,
                          validation_data=(X_val, X_val_label), callbacks=[early_stopping, reduce_lr])

    last_epoch_val_acc = float(history.history["val_accuracy"][-1])
    val_acc = runtime.argmax_acc(q_model.predict(X_val, batch_size=1024, verbose=0), X_val_label)
    test_loss, test_acc = q_model.evaluate(X_test, X_test_label, verbose=0)

    out = results_dir(args.split, "baselines")
    tflite_bytes = convert_int8_tflite(q_model, X_train, seed=args.run_id)
    with open(os.path.join(out, f"{args.capacity}_{args.run_id}.tflite"), "wb") as f:
        f.write(tflite_bytes)
    result = {
        "config": "baseline_cnn", "capacity": args.capacity, "run_id": args.run_id, "split": args.split, "gpu": gpu,
        "param_count": param_count, "qat_param_count": int(q_model.count_params()),
        "validation_acc": val_acc, "last_epoch_validation_acc": last_epoch_val_acc, "test_acc": float(test_acc),
        "tflite_bytes": len(tflite_bytes), "epochs_run": len(history.history["val_accuracy"]),
        "elapsed_seconds": time.time() - t_start,
    }
    runtime.write_json(os.path.join(out, f"{args.capacity}_{args.run_id}.json"), result)
    print(f"BASELINE {args.capacity} run {args.run_id}: params={param_count} val={val_acc*100:.2f}% "
          f"test={test_acc*100:.2f}% flash={len(tflite_bytes)/1024:.1f}KB epochs={result['epochs_run']}", flush=True)


if __name__ == "__main__":
    main()
