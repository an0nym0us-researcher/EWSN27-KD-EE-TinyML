"""
INT8 TFLite export, TFLite inference and memory estimation.

  export_front_back       full-integer INT8 export of the early-exit (front) and final-exit (back) models, converted
                          separately with a representative dataset of 200 training samples (the back model's
                          representative data are obtained by running the front model)
  convert_int8_tflite     the same export for single-exit models
  predict_tflite          batched TFLite inference with uint8 input/output (de)quantisation
  calculate_model_memory  Flash = model size, RAM = largest per-op input+output tensors + 1 KB
"""
import re

import numpy as np
import tensorflow as tf


def _to_c_array(data, name):
    """C array for the Arduino firmware: const (kept in Flash), 16-byte aligned, length in <name>_len."""
    return ("alignas(16) const unsigned char " + name + "[] = {\n"
            + "\n".join("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 12]) + "," for i in range(0, len(data), 12))
            + f"\n}};\nconst unsigned int {name}_len = {len(data)};\n")


def export_front_back(m_front, m_back, X_train, out_dir):
    """Writes front_model.tflite/.h and back_model.tflite/.h into out_dir; returns their byte sizes."""
    num_rep_samples = min(len(X_train), 200)
    rep_indices = np.random.choice(len(X_train), num_rep_samples, replace=False)

    def representative_data_gen_front():
        for idx in rep_indices:
            sample = X_train[idx:idx + 1].astype(np.float32)
            yield [sample]

    def representative_data_gen_back():
        for idx in rep_indices:
            sample = X_train[idx:idx + 1].astype(np.float32)
            _, features = m_front.predict(sample, verbose=0)
            yield [features]

    converter_front = tf.lite.TFLiteConverter.from_keras_model(m_front)
    converter_front.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_front.representative_dataset = representative_data_gen_front
    converter_front.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter_front.inference_input_type = tf.uint8
    converter_front.inference_output_type = tf.uint8
    front = converter_front.convert()

    converter_back = tf.lite.TFLiteConverter.from_keras_model(m_back)
    converter_back.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_back.representative_dataset = representative_data_gen_back
    converter_back.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter_back.inference_input_type = tf.uint8
    converter_back.inference_output_type = tf.uint8
    back = converter_back.convert()

    sizes = {}
    for name, data in (("front_model", front), ("back_model", back)):
        with open(f"{out_dir}/{name}.tflite", "wb") as f:
            f.write(data)
        with open(f"{out_dir}/{name}.h", "w") as f:
            f.write(_to_c_array(data, name))
        sizes[name] = len(data)
    return sizes


def convert_int8_tflite(model, x_train, num_rep_samples=200, seed=0):
    rng = np.random.RandomState(seed)
    rep_indices = rng.choice(len(x_train), num_rep_samples, replace=False)

    def representative_data_gen():
        for idx in rep_indices:
            sample = x_train[idx:idx + 1].astype(np.float32)
            yield [sample]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    return converter.convert()


def load_interpreter(path):
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    return interp


def predict_tflite(interpreter, data, batch_size):
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()

    in_dtype = input_details["dtype"]
    is_quantized = in_dtype != np.float32
    if is_quantized:
        in_scale, in_zero_point = input_details["quantization"]

    expected_shape = list(input_details["shape"])
    outputs = [[] for _ in range(len(output_details))]

    for i in range(0, len(data), batch_size):
        batch = data[i:i + batch_size].astype(np.float32)

        target_shape = [batch.shape[0]] + expected_shape[1:]
        if batch.shape != tuple(target_shape):
            batch = batch.reshape(target_shape)

        if is_quantized:
            batch = np.round(batch / in_scale) + in_zero_point
            batch = np.clip(batch, np.iinfo(in_dtype).min, np.iinfo(in_dtype).max)
            batch = batch.astype(in_dtype)

        current_shape = interpreter.get_input_details()[0]["shape"]
        if list(current_shape) != list(batch.shape):
            interpreter.resize_tensor_input(input_details["index"], batch.shape)
            interpreter.allocate_tensors()

        interpreter.set_tensor(input_details["index"], batch)
        interpreter.invoke()

        for j, out_det in enumerate(output_details):
            out_tensor = interpreter.get_tensor(out_det["index"])
            out_dtype = out_det["dtype"]
            if out_dtype != np.float32:
                out_scale, out_zero_point = out_det["quantization"]
                out_tensor = (out_tensor.astype(np.float32) - out_zero_point) * out_scale
            outputs[j].append(out_tensor)

    return [np.concatenate(out, axis=0) for out in outputs]


def front_back_probs(front_interp, back_interp, X, batch_size=32):
    """Early-exit probabilities and final-exit probabilities for every sample (routing applied afterwards).
    Same output-order detection as ee_probs in analysis/robustness.py."""
    fo = predict_tflite(front_interp, X, batch_size)
    if fo[0].ndim == 2 and fo[0].shape[1] < 100:
        probs, feats = fo[0], fo[1]
    else:
        probs, feats = fo[1], fo[0]
    back = predict_tflite(back_interp, feats, batch_size)[0]
    return probs, back


def calculate_model_memory(model_path, batch_size=1):
    from tensorflow.lite.python.analyzer_wrapper import _pywrap_analyzer_wrapper as _analyzer_wrapper
    analyzer_output = _analyzer_wrapper.ModelAnalyzer(model_path, True, False)

    flash_size = 0
    flash_pattern = re.search(r"Model size:\s+(\d+)\s+bytes", analyzer_output)
    if flash_pattern:
        flash_size = int(flash_pattern.group(1))

    type_sizes = {'UINT8': 1, 'INT8': 1, 'FLOAT16': 2, 'INT16': 2, 'FLOAT32': 4, 'INT32': 4, 'INT64': 8, 'BOOL': 1}
    tensor_sizes = {}
    tensor_pattern = re.compile(
        r"(T#\d+)\(.*?\)\s+(?:shape_signature:|shape:)\[(.*?)\](?:,\s+type:([A-Z0-9]+))?(.*?)(?:\n|$)"
    )
    for match in tensor_pattern.finditer(analyzer_output):
        t_id = match.group(1)
        shape_str = match.group(2)
        t_type = match.group(3)
        rest = match.group(4)
        if "RO" in rest:
            continue
        dims = [d.strip() for d in shape_str.split(',') if d.strip()]
        num_elements = 1
        for d in dims:
            if d == '-1':
                num_elements *= batch_size
            elif d == '':
                continue
            else:
                num_elements *= int(d)
        byte_per_element = type_sizes.get(t_type, 4)
        tensor_sizes[t_id] = num_elements * byte_per_element

    op_pattern = re.compile(r"Op#\d+\s+\w+\((.*?)\)\s+->\s+\[(.*?)\]")
    max_op_memory = 0
    for match in op_pattern.finditer(analyzer_output):
        inputs = [t.strip().split('[')[0] for t in match.group(1).split(',')]
        outputs = [t.strip().split('[')[0] for t in match.group(2).split(',')]
        current_op_memory = 0
        for t in inputs + outputs:
            if t in tensor_sizes:
                current_op_memory += tensor_sizes[t]
        if current_op_memory > max_op_memory:
            max_op_memory = current_op_memory

    arena_overhead = 1024
    ram_size = max_op_memory + arena_overhead
    return {"flash_bytes": flash_size, "ram_bytes": ram_size}
