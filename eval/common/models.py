"""
Model builders and distillation wrappers used in every experiment of the paper.

  build_teacher_model       teacher (full precision, 557,696 parameters)
  build_topology_a..d       candidate early-exit students of Table 1 (Topology D is the selected one)
  build_rf_iq_baseline      single-exit model of ablation Configs 1-2 (Table 2)
  build_baseline_cnn        compact non-branching baselines (Table 3)
  BranchyNetDistiller       two-exit distillation with per-exit weights, KL of Eq. 1: teacher and student logits are
                            recovered as log(p + 1e-7) and divided by the temperature T before the softmax
  DistillerLogit            the same KL of Eq. 1 for a single-exit student (ablation Config 2)
"""
import tensorflow as tf

from common.data import IN_DIM, NUM_CLASSES


# ----------------------------------------------------------------------------------------------- teacher
def build_teacher_model(in_dim, classes):
    dr = 0.30
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Reshape(in_dim + [1], input_shape=in_dim))
    model.add(tf.keras.layers.ZeroPadding2D((2, 2)))
    model.add(tf.keras.layers.Conv2D(64, (1, 3), name='conv1', padding="valid", activation='relu'))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(tf.keras.layers.ZeroPadding2D((2, 2)))
    model.add(tf.keras.layers.Conv2D(32, (2, 3), name='conv2', padding="valid", activation='relu'))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(tf.keras.layers.ZeroPadding2D((2, 2)))
    model.add(tf.keras.layers.Conv2D(16, (2, 2), name='conv3', activation='relu', padding="valid"))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(100, activation='relu', kernel_initializer="he_normal"))
    model.add(tf.keras.layers.Dropout(dr))
    model.add(tf.keras.layers.Dense(50, activation='relu', kernel_initializer="he_normal"))
    model.add(tf.keras.layers.Dropout(dr))
    model.add(tf.keras.layers.Dense(len(classes), activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model


# ----------------------------------------------------------------------------------------------- topologies
def build_topology_a(in_dim=IN_DIM, num_classes=NUM_CLASSES):
    front_inputs = tf.keras.Input(shape=in_dim, name="raw_input")
    x = tf.keras.layers.Reshape(in_dim + [1])(front_inputs)
    x = tf.keras.layers.Conv2D(24, (1, 3), padding='same', activation='relu', name='conv1')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Conv2D(12, (1, 3), padding='same', activation='relu', name='conv2')(x)
    inter_features = tf.keras.layers.MaxPooling2D((1, 2), name="inter_features")(x)

    ee = tf.keras.layers.DepthwiseConv2D(kernel_size=(1, 3), padding='same', activation='relu')(inter_features)
    ee = tf.keras.layers.GlobalAveragePooling2D()(ee)
    ee = tf.keras.layers.Dense(96, activation='relu')(ee)
    ee = tf.keras.layers.Dense(64, activation='relu')(ee)
    ee_out = tf.keras.layers.Dense(num_classes, activation='softmax', name="ee_pred")(ee)
    model_front = tf.keras.Model(inputs=front_inputs, outputs=[ee_out, inter_features], name="front_model")

    back_input_shape = inter_features.shape[1:]
    back_inputs = tf.keras.Input(shape=back_input_shape, name="feature_input")
    y = tf.keras.layers.SeparableConv2D(16, (1, 3), padding='same', activation='relu', name='conv3')(back_inputs)
    y = tf.keras.layers.MaxPooling2D((1, 2))(y)
    y = tf.keras.layers.Flatten()(y)
    y = tf.keras.layers.Dense(32, activation='relu')(y)
    final_out = tf.keras.layers.Dense(num_classes, activation='softmax', name="final_pred")(y)
    model_back = tf.keras.Model(inputs=back_inputs, outputs=final_out, name="back_model")
    return model_front, model_back


def build_topology_b(in_dim=IN_DIM, num_classes=NUM_CLASSES):
    front_inputs = tf.keras.Input(shape=in_dim, name="raw_input")
    x = tf.keras.layers.Reshape(in_dim + [1])(front_inputs)
    x = tf.keras.layers.Conv2D(24, kernel_size=(2, 7), strides=(1, 2),
                               padding='valid', activation='relu', name='iq_fusion')(x)
    inter_features = tf.keras.layers.MaxPooling2D((1, 4), name="shared_features")(x)

    ee = tf.keras.layers.DepthwiseConv2D(kernel_size=(1, 5), strides=(1, 1),
                                         padding='same', activation='relu')(inter_features)
    ee = tf.keras.layers.GlobalAveragePooling2D()(ee)
    ee_out = tf.keras.layers.Dense(num_classes, activation='softmax', name="ee_pred")(ee)
    model_front = tf.keras.Model(inputs=front_inputs, outputs=[ee_out, inter_features], name="front_model")

    back_input_shape = inter_features.shape[1:]
    back_inputs = tf.keras.Input(shape=back_input_shape, name="feature_input")
    y = tf.keras.layers.SeparableConv2D(48, (1, 5), padding='same', activation='relu', name='conv2')(back_inputs)
    y = tf.keras.layers.MaxPooling2D((1, 2))(y)
    y = tf.keras.layers.SeparableConv2D(64, (1, 3), padding='same', activation='relu', name='conv3')(y)
    y = tf.keras.layers.MaxPooling2D((1, 2))(y)
    y = tf.keras.layers.Flatten()(y)
    y = tf.keras.layers.Dropout(0.3)(y)
    y = tf.keras.layers.Dense(32, activation='relu')(y)
    final_out = tf.keras.layers.Dense(num_classes, activation='softmax', name="final_pred")(y)
    model_back = tf.keras.Model(inputs=back_inputs, outputs=final_out, name="back_model")
    return model_front, model_back


def _topology_cd(in_dim, num_classes, ee_pool):
    front_inputs = tf.keras.Input(shape=in_dim, name="raw_input")
    x = tf.keras.layers.Reshape(in_dim + [1])(front_inputs)
    x = tf.keras.layers.Conv2D(24, kernel_size=(2, 7), strides=(1, 2), padding='valid', name='iq_fusion')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    inter_features = tf.keras.layers.MaxPooling2D((1, 4), name="shared_features")(x)

    ee = tf.keras.layers.DepthwiseConv2D(kernel_size=(1, 5), strides=(1, 1), padding='same')(inter_features)
    ee = tf.keras.layers.BatchNormalization()(ee)
    ee = tf.keras.layers.Activation('relu')(ee)
    ee = tf.keras.layers.Conv2D(16, (1, 1), activation='relu')(ee)
    ee = ee_pool()(ee)
    ee_out = tf.keras.layers.Dense(num_classes, activation='softmax', name="ee_pred")(ee)
    model_front = tf.keras.Model(inputs=front_inputs, outputs=[ee_out, inter_features], name="front_model")

    back_input_shape = inter_features.shape[1:]
    back_inputs = tf.keras.Input(shape=back_input_shape, name="feature_input")
    y = tf.keras.layers.SeparableConv2D(48, (1, 5), padding='same', name='conv2')(back_inputs)
    y = tf.keras.layers.BatchNormalization()(y)
    y = tf.keras.layers.Activation('relu')(y)
    y = tf.keras.layers.MaxPooling2D((1, 2))(y)
    y = tf.keras.layers.SeparableConv2D(64, (1, 3), padding='same', name='conv3')(y)
    y = tf.keras.layers.BatchNormalization()(y)
    y = tf.keras.layers.Activation('relu')(y)
    y = tf.keras.layers.MaxPooling2D((1, 2))(y)
    y = tf.keras.layers.Flatten()(y)
    y = tf.keras.layers.Dropout(0.3)(y)
    y = tf.keras.layers.Dense(32)(y)
    y = tf.keras.layers.Activation('relu')(y)
    final_out = tf.keras.layers.Dense(num_classes, activation='softmax', name="final_pred")(y)
    model_back = tf.keras.Model(inputs=back_inputs, outputs=final_out, name="back_model")
    return model_front, model_back


def build_topology_c(in_dim=IN_DIM, num_classes=NUM_CLASSES):
    return _topology_cd(in_dim, num_classes, tf.keras.layers.GlobalAveragePooling2D)


def build_topology_d(in_dim=IN_DIM, num_classes=NUM_CLASSES):
    return _topology_cd(in_dim, num_classes, tf.keras.layers.GlobalMaxPooling2D)


TOPOLOGIES = {"A": build_topology_a, "B": build_topology_b, "C": build_topology_c, "D": build_topology_d}


# ----------------------------------------------------------------------------------------------- single-exit models
def build_rf_iq_baseline(in_dim=IN_DIM, num_classes=NUM_CLASSES):
    inputs = tf.keras.Input(shape=in_dim, name="raw_input")
    x = tf.keras.layers.Reshape(in_dim + [1])(inputs)

    x = tf.keras.layers.Conv2D(24, kernel_size=(2, 7), strides=(1, 2), padding='valid', name='iq_fusion')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = tf.keras.layers.MaxPooling2D((1, 4), name="pool1")(x)

    x = tf.keras.layers.SeparableConv2D(48, (1, 5), padding='same', name='conv2')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = tf.keras.layers.MaxPooling2D((1, 2), name="pool2")(x)

    x = tf.keras.layers.SeparableConv2D(64, (1, 3), padding='same', name='conv3')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = tf.keras.layers.MaxPooling2D((1, 2), name="pool3")(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax', name="final_pred")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="baseline_rf_model")


CAPACITY_CONFIGS = {
    "small": {"channels": (24, 32, 48), "dense": 32, "extra_pool": False},
    "medium": {"channels": (48, 80, 112), "dense": 96, "extra_pool": True},
}


def build_baseline_cnn(capacity="small", in_dim=IN_DIM, num_classes=NUM_CLASSES):
    cfg = CAPACITY_CONFIGS[capacity]
    c1, c2, c3 = cfg["channels"]
    inputs = tf.keras.Input(shape=in_dim, name="raw_input")
    x = tf.keras.layers.Reshape(in_dim + [1])(inputs)
    x = tf.keras.layers.Conv2D(c1, (2, 7), strides=(1, 2), padding="valid", name="conv1")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D((1, 4))(x)
    x = tf.keras.layers.Conv2D(c2, (1, 5), padding="same", name="conv2")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D((1, 2))(x)
    x = tf.keras.layers.Conv2D(c3, (1, 3), padding="same", name="conv3")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    if cfg["extra_pool"]:
        x = tf.keras.layers.MaxPooling2D((1, 2))(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(cfg["dense"])(x)
    x = tf.keras.layers.Activation("relu")(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="pred")(x)
    return tf.keras.Model(inputs=inputs, outputs=out, name=f"baseline_cnn_{capacity}")


# ----------------------------------------------------------------------------------------------- distillers
class BranchyNetDistiller(tf.keras.Model):
    def __init__(self, student, teacher):
        super(BranchyNetDistiller, self).__init__()
        self.teacher = teacher
        self.student = student
        self.front_acc = tf.keras.metrics.CategoricalAccuracy(name='front_model_accuracy')
        self.back_acc = tf.keras.metrics.CategoricalAccuracy(name='back_model_accuracy')

    def compile(self, optimizer, student_loss_fn, distillation_loss_fn, alpha=0.1, temperature=3, loss_weights=[1.5, 1.0]):
        super(BranchyNetDistiller, self).compile(optimizer=optimizer)
        self.student_loss_fn = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn
        self.alpha = alpha
        self.temperature = temperature
        self.loss_weights = loss_weights

    @property
    def metrics(self):
        return [self.front_acc, self.back_acc]

    def train_step(self, data):
        x, y = data
        teacher_predictions = self.teacher(x, training=False)
        with tf.GradientTape() as tape:
            student_predictions = self.student(x, training=True)
            student_loss = 0
            distillation_loss = 0
            for i, pred in enumerate(student_predictions):
                s_loss = self.student_loss_fn(y, pred)
                eps = 1e-7
                teacher_logits = tf.math.log(teacher_predictions[i] + eps) if isinstance(teacher_predictions, list) else tf.math.log(teacher_predictions + eps)
                student_logits = tf.math.log(pred + eps)
                d_loss = self.distillation_loss_fn(
                    tf.nn.softmax(teacher_logits / self.temperature, axis=1),
                    tf.nn.softmax(student_logits / self.temperature, axis=1),
                )
                student_loss += self.loss_weights[i] * s_loss
                distillation_loss += self.loss_weights[i] * d_loss
            distillation_loss = distillation_loss * (self.temperature ** 2)
            loss = self.alpha * student_loss + (1 - self.alpha) * distillation_loss
        gradients = tape.gradient(loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.student.trainable_variables))
        self.front_acc.update_state(y, student_predictions[0])
        self.back_acc.update_state(y, student_predictions[1])
        return {
            "loss": loss,
            "student_loss": student_loss,
            "distillation_loss": distillation_loss,
            "front_model_accuracy": self.front_acc.result(),
            "back_model_accuracy": self.back_acc.result(),
        }

    def test_step(self, data):
        x, y = data
        student_predictions = self.student(x, training=False)
        student_loss = 0
        for i, pred in enumerate(student_predictions):
            student_loss += self.loss_weights[i] * self.student_loss_fn(y, pred)
        self.front_acc.update_state(y, student_predictions[0])
        self.back_acc.update_state(y, student_predictions[1])
        return {
            "student_loss": student_loss,
            "front_model_accuracy": self.front_acc.result(),
            "back_model_accuracy": self.back_acc.result(),
        }


class DistillerLogit(tf.keras.Model):
    """Single-exit student distilled with the KL of Eq. 1 (logits recovered as log(p + 1e-7), as in BranchyNetDistiller)."""

    def __init__(self, student, teacher):
        super(DistillerLogit, self).__init__()
        self.teacher = teacher
        self.student = student

    def compile(self, optimizer, metrics, student_loss_fn, distillation_loss_fn, alpha=0.1, temperature=3):
        super(DistillerLogit, self).compile(optimizer=optimizer, metrics=metrics)
        self.student_loss_fn = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn
        self.alpha = alpha
        self.temperature = temperature

    def train_step(self, data):
        x, y = data
        teacher_predictions = self.teacher(x, training=False)
        with tf.GradientTape() as tape:
            student_predictions = self.student(x, training=True)
            student_loss = self.student_loss_fn(y, student_predictions)
            eps = 1e-7
            teacher_logits = tf.math.log(teacher_predictions + eps)
            student_logits = tf.math.log(student_predictions + eps)
            distillation_loss = self.distillation_loss_fn(
                tf.nn.softmax(teacher_logits / self.temperature, axis=1),
                tf.nn.softmax(student_logits / self.temperature, axis=1),
            ) * (self.temperature ** 2)
            loss = self.alpha * student_loss + (1 - self.alpha) * distillation_loss
        gradients = tape.gradient(loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.student.trainable_variables))
        self.compiled_metrics.update_state(y, student_predictions)
        results = {m.name: m.result() for m in self.metrics}
        results.update({"student_loss": student_loss, "distillation_loss": distillation_loss})
        return results

    def test_step(self, data):
        x, y = data
        y_prediction = self.student(x, training=False)
        student_loss = self.student_loss_fn(y, y_prediction)
        self.compiled_metrics.update_state(y, y_prediction)
        results = {m.name: m.result() for m in self.metrics}
        results.update({"student_loss": student_loss})
        return results
