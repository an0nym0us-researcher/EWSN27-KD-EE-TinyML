"""
Teacher training (Section 3.2): build_teacher_model, batch 256, up to 500 epochs, EarlyStopping(val_accuracy,
patience 20, mode max), ModelCheckpoint(best val_accuracy), ReduceLROnPlateau(val_loss, factor 0.1, patience 10,
min_delta 1e-5, min_lr 1e-4). The best checkpoint is reloaded and evaluated on train, validation and test.
The teacher is trained on the same split as the students, so it never sees validation or test samples.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common import runtime  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="60/20/20")
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    gpu = runtime.setup(args.seed, args.gpu)

    import tensorflow as tf
    from common.data import CLASSES, IN_DIM, load_split
    from common.models import build_teacher_model
    from common.paths import results_dir, teacher_weights

    t0 = time.time()
    X_train, X_train_label, X_val, X_val_label, X_test, X_test_label = load_split(args.split)
    print(f"split {args.split}: train {len(X_train)} val {len(X_val)} test {len(X_test)}", flush=True)

    filepath = teacher_weights(args.split)
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', min_delta=0, patience=20, verbose=0, mode='max')
    checkpoint = tf.keras.callbacks.ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    reduce_lr_callback = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=10, verbose=1,
                                                              min_delta=0.00001, cooldown=0, min_lr=0.0001)
    model = build_teacher_model(IN_DIM, CLASSES)
    history = model.fit(X_train, X_train_label, batch_size=256, epochs=500, verbose=2,
                        validation_data=(X_val, X_val_label), callbacks=[early_stop, checkpoint, reduce_lr_callback])
    model.load_weights(filepath)
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    res = {"split": args.split, "seed": args.seed, "gpu": gpu, "params": int(model.count_params()),
           "epochs_run": len(history.history["val_accuracy"]),
           "best_epoch": int(max(range(len(history.history["val_accuracy"])), key=lambda i: history.history["val_accuracy"][i]) + 1),
           "history": {k: [float(v) for v in vs] for k, vs in history.history.items()}}
    for name, (x, y) in {"train": (X_train, X_train_label), "val": (X_val, X_val_label), "test": (X_test, X_test_label)}.items():
        loss, acc = model.evaluate(x, y, batch_size=1024, verbose=0)
        res[f"{name}_loss"], res[f"{name}_acc"] = float(loss), float(acc)
    res["elapsed_seconds"] = time.time() - t0
    runtime.write_json(os.path.join(results_dir(args.split, "teacher"), "teacher.json"), res)
    print(f"TEACHER DONE train={res['train_acc']*100:.2f}% val={res['val_acc']*100:.2f}% test={res['test_acc']*100:.2f}% "
          f"epochs={res['epochs_run']} best={res['best_epoch']} time={res['elapsed_seconds']/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
