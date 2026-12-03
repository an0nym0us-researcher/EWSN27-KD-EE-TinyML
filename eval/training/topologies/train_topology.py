"""
Topology comparison (Table 1): one run of one candidate topology (A, B, C or D).

QAT on front and back models, BranchyNetDistiller (KL of Eq. 1, alpha 0.2, T 3, per-exit weights [1.5, 1.0]) with the
full-precision teacher, batch 256, up to 128 epochs, EarlyStopping(val_front_model_accuracy, patience 30,
restore_best_weights), ReduceLROnPlateau(val_student_loss, factor 0.1, patience 10, min_delta 1e-5, min_lr 1e-4),
then accuracy of both exits on train/validation/test with the restored weights, and INT8 TFLite export of the front
and back models (used later for threshold selection, calibration, signal-power and OOD analyses).
Flash/RAM are estimated from the exported TFLite files with common.export.calculate_model_memory.
Topology selection uses the validation early-exit accuracy only (analysis/select_topology.py).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common import runtime  # noqa: E402

SEED_BASE = {"A": 1100, "B": 1200, "C": 1300, "D": 1400}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", required=True, choices=["A", "B", "C", "D"])
    ap.add_argument("--run", type=int, required=True, help="1..50; the seed is derived from it")
    ap.add_argument("--split", default="60/20/20")
    ap.add_argument("--max-epochs", type=int, default=128)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--kd", choices=["logit"], default="logit", help="KL of Eq. 1 (recorded in result.json)")
    args = ap.parse_args()
    seed = SEED_BASE[args.topology] + args.run
    gpu = runtime.setup(seed, args.gpu)

    import tensorflow as tf
    import tensorflow_model_optimization as tfmot
    from common.data import CLASSES, IN_DIM, NUM_CLASSES, load_split
    from common.export import calculate_model_memory, export_front_back
    from common.models import TOPOLOGIES, BranchyNetDistiller, build_teacher_model
    from common.paths import results_dir, teacher_weights

    t0 = time.time()
    X_train, X_train_label, X_val, X_val_label, X_test, X_test_label = load_split(args.split)
    out = results_dir(args.split, "topologies", args.topology, str(args.run))

    model = build_teacher_model(IN_DIM, CLASSES)
    model.load_weights(teacher_weights(args.split))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    m_front, m_back = TOPOLOGIES[args.topology](IN_DIM, NUM_CLASSES)
    m_front = tfmot.quantization.keras.quantize_model(m_front)
    m_back = tfmot.quantization.keras.quantize_model(m_back)
    p_input = tf.keras.Input(shape=IN_DIM)
    ee_output, features = m_front(p_input)
    final_output = m_back(features)
    parent_model = tf.keras.Model(inputs=p_input, outputs=[ee_output, final_output], name="parent_trainer")
    parent_model.compile(
        optimizer='adam',
        loss={'front_model': 'categorical_crossentropy', 'back_model': 'categorical_crossentropy'},
        loss_weights={'front_model': 1.5, 'back_model': 1.0},
        metrics=['accuracy']
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor="val_front_model_accuracy", patience=args.patience,
                                                      mode="max", restore_best_weights=True)
    reduce_lr_callback = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_student_loss', factor=0.1, patience=10,
                                                              verbose=1, min_delta=0.00001, cooldown=0, min_lr=0.0001)
    distiller = BranchyNetDistiller(student=parent_model, teacher=model)
    distiller.compile(
        optimizer='adam',
        student_loss_fn=tf.keras.losses.CategoricalCrossentropy(),
        distillation_loss_fn=tf.keras.losses.KLDivergence(),
        alpha=0.2,
        temperature=3,
    )
    history = distiller.fit(X_train, X_train_label, batch_size=256, epochs=args.max_epochs, verbose=2,
                            validation_data=(X_val, X_val_label), callbacks=[early_stopping, reduce_lr_callback])

    res = {"topology": args.topology, "run": args.run, "kd": args.kd, "seed": seed, "split": args.split, "gpu": gpu,
           "params": int(parent_model.count_params()), "epochs_run": len(history.history["val_front_model_accuracy"]),
           "history": {k: [float(v) for v in vs] for k, vs in history.history.items()}}
    for name, (x, y) in {"train": (X_train, X_train_label), "val": (X_val, X_val_label), "test": (X_test, X_test_label)}.items():
        ee_pred, final_pred = parent_model.predict(x, batch_size=1024, verbose=0)
        res[f"{name}_front_acc"] = runtime.argmax_acc(ee_pred, y)
        res[f"{name}_back_acc"] = runtime.argmax_acc(final_pred, y)

    parent_model.save(f"{out}/parent_model")
    m_front.save(f"{out}/front_model")
    m_back.save(f"{out}/back_model")
    res["tflite_bytes"] = export_front_back(m_front, m_back, X_train, out)
    res["memory"] = {k: calculate_model_memory(f"{out}/{k}.tflite") for k in ("front_model", "back_model")}
    res["elapsed_seconds"] = time.time() - t0
    runtime.write_json(f"{out}/result.json", res)
    print(f"TOPOLOGY {args.topology} run {args.run}: val front {res['val_front_acc']*100:.2f}% back "
          f"{res['val_back_acc']*100:.2f}% | test front {res['test_front_acc']*100:.2f}% back "
          f"{res['test_back_acc']*100:.2f}% | epochs {res['epochs_run']} | {res['elapsed_seconds']/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
