import tensorflow as tf
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import re
from tensorflow.lite.python.analyzer_wrapper import _pywrap_analyzer_wrapper as _analyzer_wrapper

def build_teacher_model(in_dim, classes):
    dr = 0.30
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Reshape(in_dim+[1], input_shape=in_dim))

    # 1st convolution layer
    model.add(tf.keras.layers.ZeroPadding2D((2, 2)))
    #model.add(tf.keras.layers.Conv2D(64, (1, 3), name='conv1', padding="valid", input_shape=(250,16,1)))#, kernel_regularizer=tf.keras.regularizers.l2(0.01)))
    model.add(tf.keras.layers.Conv2D(64, (1, 3), name='conv1', padding="valid", activation='relu'))
    #model.add(tf.keras.layers.BatchNormalization())
    #model.add(tf.keras.layers.Dropout(dr))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2,2)))

    # 2nd convolutional layer
    model.add(tf.keras.layers.ZeroPadding2D((2, 2)))
    model.add(tf.keras.layers.Conv2D(32, (2, 3), name='conv2', padding="valid", activation='relu'))
    #model.add(tf.keras.layers.BatchNormalization())
    #model.add(tf.keras.layers.Dropout(dr))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2,2)))

    # 3rd convolutional layer
    model.add(tf.keras.layers.ZeroPadding2D((2, 2)))
    model.add(tf.keras.layers.Conv2D(16, (2, 2), name='conv3', activation='relu',  padding="valid"))
    #model.add(tf.keras.layers.BatchNormalization())
    #model.add(tf.keras.layers.Dropout(dr))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2,2)))

    # 1st Fully connected layer
    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(100, activation='relu', kernel_initializer="he_normal"))
    model.add(tf.keras.layers.Dropout(dr))

    # 2nd Fully connected layer
    model.add(tf.keras.layers.Dense(50, activation='relu', kernel_initializer="he_normal"))
    model.add(tf.keras.layers.Dropout(dr))

    #Output
    model.add(tf.keras.layers.Dense(len(classes), activation='softmax'))

    #Compile
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()

    return model

def plot_confusion_matrix(model, X_data, y_data, classes, batch_size=256):
    """
    Generate and display confusion matrix for model predictions
    
    Args:
        model: Trained model for predictions
        X_data: Input data 
        y_data: True labels (one-hot encoded)
        classes: List of class names
        batch_size: Batch size for prediction
    """
    test_Y_hat = model.predict(X_data, batch_size=batch_size)
    conf = np.zeros([len(classes), len(classes)])
    confnorm1 = np.zeros([len(classes), len(classes)])
    
    for i in range(0, X_data.shape[0]):
        j = list(y_data[i, :]).index(1)
        k = int(np.argmax(test_Y_hat[i, :]))
        conf[j, k] = conf[j, k] + 1
    
    for i in range(0, len(classes)):
        confnorm1[i, :] = conf[i, :] / np.sum(conf[i, :])
    
    ax = sns.heatmap(confnorm1, annot=True, cmap='Blues', fmt='0.3f')
    ax.set_title('Confusion Matrix\n\n')
    ax.set_xlabel('\nPredicted Values')
    ax.set_ylabel('Actual Values')
    
    ax.xaxis.set_ticklabels(classes)
    ax.yaxis.set_ticklabels(classes)
    
    plt.show()


class Distiller(tf.keras.Model):
    def __init__(self, student, teacher):
        super(Distiller, self).__init__()
        self.teacher = teacher
        self.student = student

    def compile(
        self,
        optimizer,
        metrics,
        student_loss_fn,
        distillation_loss_fn,
        alpha=0.1,
        temperature=3,
    ):
        """Configure the distiller."""
        super(Distiller, self).compile(optimizer=optimizer, metrics=metrics)
        self.student_loss_fn = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn
        self.alpha = alpha
        self.temperature = temperature

    def train_step(self, data):
        x, y = data
        # Forward pass of teacher
        teacher_predictions = self.teacher(x, training=False)

        with tf.GradientTape() as tape:
            # Forward pass of student
            student_predictions = self.student(x, training=True)

            # Compute the two losses
            student_loss = self.student_loss_fn(y, student_predictions)
            # Both models end in a softmax, so we recover the logits as log(p) before applying the temperature
            eps = 1e-7
            teacher_logits = tf.math.log(teacher_predictions + eps)
            student_logits = tf.math.log(student_predictions + eps)
            distillation_loss = self.distillation_loss_fn(
                tf.nn.softmax(teacher_logits / self.temperature, axis=1),
                tf.nn.softmax(student_logits / self.temperature, axis=1),
            ) * (self.temperature ** 2)

            # Combine losses (correct weighting)
            loss = self.alpha * student_loss + (1 - self.alpha) * distillation_loss

        # Compute and apply gradients
        gradients = tape.gradient(loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.student.trainable_variables))

        # Update metrics
        self.compiled_metrics.update_state(y, student_predictions)

        results = {m.name: m.result() for m in self.metrics}
        results.update({
            "student_loss": student_loss,
            "distillation_loss": distillation_loss,
        })
        return results

    def test_step(self, data):
        x, y = data
        y_prediction = self.student(x, training=False)
        student_loss = self.student_loss_fn(y, y_prediction)

        self.compiled_metrics.update_state(y, y_prediction)
        results = {m.name: m.result() for m in self.metrics}
        results.update({"student_loss": student_loss})
        return results



class BranchyNetDistiller(tf.keras.Model):
    def __init__(self, student, teacher):
        super(BranchyNetDistiller, self).__init__()
        self.teacher = teacher
        self.student = student
        
        # 1. Explicitly define your metrics with custom names here
        self.front_acc = tf.keras.metrics.CategoricalAccuracy(name='front_model_accuracy')
        self.back_acc = tf.keras.metrics.CategoricalAccuracy(name='back_model_accuracy')

    def compile(
        self,
        optimizer,
        student_loss_fn,
        distillation_loss_fn,
        alpha=0.1,
        temperature=3,
        loss_weights=[1.5, 1.0]
    ):
        """Configure the distiller."""
        # Note: We omit passing 'metrics' to super() to prevent Keras from auto-generating names
        super(BranchyNetDistiller, self).compile(optimizer=optimizer)
        self.student_loss_fn = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn
        self.alpha = alpha
        self.temperature = temperature
        self.loss_weights = loss_weights

    @property
    def metrics(self):
        # 2. This ensures Keras automatically resets these metrics at the start of every epoch
        return [self.front_acc, self.back_acc]

    def train_step(self, data):
        x, y = data
        teacher_predictions = self.teacher(x, training=False)

        with tf.GradientTape() as tape:
            student_predictions = self.student(x, training=True)

            student_loss = 0
            distillation_loss = 0
            
            for i, pred in enumerate(student_predictions):
                # 1. Pérdida normal del estudiante (Cross-Entropy)
                s_loss = self.student_loss_fn(y, pred)

                # === EL TRUCO MATEMÁTICO AQUÍ ===
                # Recuperamos los logits aplicando el logaritmo a las probabilidades
                eps = 1e-7
                teacher_logits = tf.math.log(teacher_predictions[i] + eps) if isinstance(teacher_predictions, list) else tf.math.log(teacher_predictions + eps)
                student_logits = tf.math.log(pred + eps)

                # 2. Pérdida de destilación (KL-Divergence) con Temperatura aplicada a los Logits recuperados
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

        # 3. Update the explicit metrics
        self.front_acc.update_state(y, student_predictions[0])
        self.back_acc.update_state(y, student_predictions[1])

        # 4. Return them cleanly
        return {
            "loss": loss, # Total combined loss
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

        # Update metrics for validation/testing
        self.front_acc.update_state(y, student_predictions[0])
        self.back_acc.update_state(y, student_predictions[1])
        
        return {
            "student_loss": student_loss,
            "front_model_accuracy": self.front_acc.result(),
            "back_model_accuracy": self.back_acc.result(),
        }

def calculate_model_memory(model_path, batch_size=1):
    """
    Parses the output of ModelAnalyzer to estimate Flash and RAM (Tensor Arena) memory requirements.
    """

    analyzer_output = _analyzer_wrapper.ModelAnalyzer(model_path, True, False)


    # --- 1. Calculates Flash Memory (Read-Only Data) ---
    flash_size = 0
    # Busca la línea: "Model size:       9808 bytes"
    flash_pattern = re.search(r"Model size:\s+(\d+)\s+bytes", analyzer_output)
    if flash_pattern:
        flash_size = int(flash_pattern.group(1))

    # --- 2. Calculates RAM Memory (Tensor Arena) ---
    type_sizes = {
        'UINT8': 1, 'INT8': 1, 
        'FLOAT16': 2, 'INT16': 2,
        'FLOAT32': 4, 'INT32': 4, 
        'INT64': 8, 'BOOL': 1
    }

    tensor_sizes = {}
    
    # Regular expression for lines like: "T#0(shape_signature:[1, 250, 16, 1], type:UINT8) RO" or "T#1(shape:[64, 1, 3, 1], type:UINT8)"
    tensor_pattern = re.compile(
        r"(T#\d+)\(.*?\)\s+(?:shape_signature:|shape:)\[(.*?)\](?:,\s+type:([A-Z0-9]+))?(.*?)(?:\n|$)"
    )

    # Calculates RAM usage by summing the size of all tensors that are not RO (Read-Only)
    for match in tensor_pattern.finditer(analyzer_output):
        t_id = match.group(1)
        shape_str = match.group(2)
        t_type = match.group(3)
        rest = match.group(4)

        if "RO" in rest:
            continue  # Skip read-only tensors as they are stored in Flash, not RAM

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

    # Extract operations and sum the memory of their input and output tensors to find the maximum concurrent memory usage
    op_pattern = re.compile(r"Op#\d+\s+\w+\((.*?)\)\s+->\s+\[(.*?)\]")
    max_op_memory = 0

    for match in op_pattern.finditer(analyzer_output):
        inputs = [t.strip().split('[')[0] for t in match.group(1).split(',')]
        outputs = [t.strip().split('[')[0] for t in match.group(2).split(',')]

        current_op_memory = 0
        
        # Sum the memory of input and output tensors for the current operation
        for t in inputs + outputs:
            if t in tensor_sizes:
                current_op_memory += tensor_sizes[t]

        if current_op_memory > max_op_memory:
            max_op_memory = current_op_memory

    # Add some overhead for the Tensor Arena itself (e.g., for internal bookkeeping, temporary buffers, etc.)
    arena_overhead = 1024 
    ram_size = max_op_memory + arena_overhead
    
    return {
        "flash_bytes": flash_size,
        "ram_bytes": ram_size
    }
