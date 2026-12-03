"""
Ablation (Table 2) and omega_early sweep: one run of one configuration, scored on VALIDATION only (the test split is
never touched here; it is reserved for the locked evaluation of the deployed configuration).

  config     Table 2              model / training
  q          Config 1  QAT        single-exit model, plain cross-entropy
  q_kd_logit Config 2  QAT+KD     single-exit model, DistillerLogit (KL of Eq. 1)
  q_ee       Config 3  QAT+EE     Topology D, no KD, loss weights 1.5/1.0
  kd_sym     Config 4  QAT+EE+KD  Topology D, BranchyNetDistiller, omega_early 1.0
  kd_asym    Config 5  QAT+EE+KD  Topology D, BranchyNetDistiller, omega_early 1.5 (proposed)
  float32    Config 6  EE+KD      as Config 5 without QAT
  omega      sweep                as Config 5 with --omega-early

Common hyperparameters: batch 256, up to 128 epochs, EarlyStopping patience 30 with restore_best_weights (monitoring the
early exit for the two-exit models), ReduceLROnPlateau(factor 0.1, patience 10, min_delta 1e-5, min_lr 1e-4).
Validation accuracy is measured on the restored weights (argmax of predict); the run_id is the seed (see infra/jobs/).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common import runtime  # noqa: E402

CONFIGS = ["q", "q_kd_logit", "q_ee", "kd_sym", "kd_asym", "float32", "omega"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=CONFIGS)
    ap.add_argument("--omega-early", type=float, default=1.5)
    ap.add_argument("--run-id", type=int, required=True)
    ap.add_argument("--split", default="60/20/20")
    ap.add_argument("--max-epochs", type=int, default=128)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    gpu = runtime.setup(args.run_id, args.gpu)

    import numpy as np
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot
    from common.data import CLASSES, IN_DIM, NUM_CLASSES, load_split
    from common.models import (BranchyNetDistiller, DistillerLogit, build_teacher_model,
                               build_rf_iq_baseline, build_topology_d)
    from common.paths import results_dir, teacher_weights

    t0 = time.time()
    X_train, X_train_label, X_val, X_val_label, X_test, X_test_label = load_split(args.split)
    del X_test, X_test_label
    y_true = np.argmax(X_val_label, axis=1)

    def argmax_acc(pred):
        return float(np.mean(np.argmax(pred, axis=1) == y_true))

    front_acc = None
    omega_early, use_qat = None, True
    extra = {}
    if args.config == "q":
        model = tfmot.quantization.keras.quantize_model(build_rf_iq_baseline(IN_DIM, NUM_CLASSES))
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
        monitor = "val_accuracy"
        es = tf.keras.callbacks.EarlyStopping(monitor=monitor, patience=args.patience, mode="max", restore_best_weights=True)
        rl = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=10, verbose=0,
                                                  min_delta=0.00001, cooldown=0, min_lr=0.0001)
        history = model.fit(X_train, X_train_label, batch_size=256, epochs=args.max_epochs, verbose=2,
                            validation_data=(X_val, X_val_label), callbacks=[es, rl])
        back_acc = argmax_acc(model.predict(X_val, batch_size=1024, verbose=0))

    elif args.config == "q_kd_logit":
        teacher = build_teacher_model(IN_DIM, CLASSES)
        teacher.load_weights(teacher_weights(args.split))
        model = tfmot.quantization.keras.quantize_model(build_rf_iq_baseline(IN_DIM, NUM_CLASSES))
        distiller = DistillerLogit(student=model, teacher=teacher)
        distiller.compile(optimizer="adam", student_loss_fn=tf.keras.losses.CategoricalCrossentropy(),
                          distillation_loss_fn=tf.keras.losses.KLDivergence(), metrics=["acc"],
                          alpha=0.2, temperature=3)
        monitor = "val_acc"
        es = tf.keras.callbacks.EarlyStopping(monitor=monitor, patience=args.patience, mode="max", restore_best_weights=True)
        rl = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_student_loss", factor=0.1, patience=10, verbose=0,
                                                  min_delta=0.00001, cooldown=0, min_lr=0.0001)
        history = distiller.fit(X_train, X_train_label, batch_size=256, epochs=args.max_epochs, verbose=2,
                                validation_data=(X_val, X_val_label), callbacks=[es, rl])
        back_acc = argmax_acc(model.predict(X_val, batch_size=1024, verbose=0))

    elif args.config == "q_ee":
        omega_early = 1.5
        m_front, m_back = build_topology_d(IN_DIM, NUM_CLASSES)
        m_front = tfmot.quantization.keras.quantize_model(m_front)
        m_back = tfmot.quantization.keras.quantize_model(m_back)
        p_input = tf.keras.Input(shape=IN_DIM)
        ee_output, features = m_front(p_input)
        final_output = m_back(features)
        parent_model = tf.keras.Model(inputs=p_input, outputs=[ee_output, final_output], name="parent_trainer")
        names = parent_model.output_names
        parent_model.compile(
            optimizer="adam",
            loss={names[0]: "categorical_crossentropy", names[1]: "categorical_crossentropy"},
            loss_weights={names[0]: 1.5, names[1]: 1.0},
            metrics=["accuracy"],
        )
        monitor = f"val_{names[0]}_accuracy"
        es = tf.keras.callbacks.EarlyStopping(monitor=monitor, patience=args.patience, mode="max", restore_best_weights=True)
        rl = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=10, verbose=0,
                                                  min_delta=0.00001, cooldown=0, min_lr=0.0001)
        history = parent_model.fit(X_train, X_train_label, batch_size=256, epochs=args.max_epochs, verbose=2,
                                   validation_data=(X_val, X_val_label), callbacks=[es, rl])
        ee_pred, final_pred = parent_model.predict(X_val, batch_size=1024, verbose=0)
        front_acc, back_acc = argmax_acc(ee_pred), argmax_acc(final_pred)
        model = parent_model

    else:  # kd_sym, kd_asym, float32, omega
        omega_early, use_qat = {"kd_sym": (1.0, True), "kd_asym": (1.5, True), "float32": (1.5, False),
                                "omega": (args.omega_early, True)}[args.config]
        teacher = build_teacher_model(IN_DIM, CLASSES)
        teacher.load_weights(teacher_weights(args.split))
        m_front, m_back = build_topology_d(IN_DIM, NUM_CLASSES)
        if use_qat:
            m_front = tfmot.quantization.keras.quantize_model(m_front)
            m_back = tfmot.quantization.keras.quantize_model(m_back)
        p_input = tf.keras.Input(shape=IN_DIM)
        ee_output, features = m_front(p_input)
        final_output = m_back(features)
        parent_model = tf.keras.Model(inputs=p_input, outputs=[ee_output, final_output], name="parent_trainer")
        distiller = BranchyNetDistiller(student=parent_model, teacher=teacher)
        distiller.compile(
            optimizer="adam",
            student_loss_fn=tf.keras.losses.CategoricalCrossentropy(),
            distillation_loss_fn=tf.keras.losses.KLDivergence(),
            alpha=0.2,
            temperature=3,
            loss_weights=[omega_early, 1.0],
        )
        monitor = "val_front_model_accuracy"
        es = tf.keras.callbacks.EarlyStopping(monitor=monitor, patience=args.patience, mode="max", restore_best_weights=True)
        rl = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_student_loss", factor=0.1, patience=10, verbose=0,
                                                  min_delta=1e-5, cooldown=0, min_lr=1e-4)
        history = distiller.fit(X_train, X_train_label, batch_size=256, epochs=args.max_epochs, verbose=2,
                                validation_data=(X_val, X_val_label), callbacks=[es, rl])
        ee_pred, final_pred = parent_model.predict(X_val, batch_size=1024, verbose=0)
        front_acc, back_acc = argmax_acc(ee_pred), argmax_acc(final_pred)
        extra["last_epoch_validation_front_acc"] = float(history.history["val_front_model_accuracy"][-1])
        extra["last_epoch_validation_back_acc"] = float(history.history["val_back_model_accuracy"][-1])
        model = parent_model

    hist = history.history[monitor]
    result = {
        "config": args.config, "omega_early": omega_early, "use_qat": use_qat, "run_id": args.run_id,
        "split": args.split, "gpu": gpu, "monitor": monitor,
        "validation_front_acc": front_acc, "validation_back_acc": back_acc,
        "best_history_monitored_val_acc": float(max(hist)), "last_epoch_monitored_val_acc": float(hist[-1]),
        "epochs_run": len(hist), "params": int(model.count_params()),
        "elapsed_seconds": time.time() - t0, **extra,
    }
    tag = f"{args.config}_{args.run_id}"
    runtime.write_json(os.path.join(results_dir(args.split, "ablation"), f"{tag}.json"), result)
    fa = "n/a" if front_acc is None else f"{front_acc*100:.2f}%"
    print(f"ABLATION {tag} omega={omega_early}: val_front={fa} val_back={back_acc*100:.2f}% "
          f"epochs={len(hist)} time={result['elapsed_seconds']/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
