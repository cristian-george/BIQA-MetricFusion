import numpy as np
import tensorflow as tf
from tqdm import tqdm

from util.np_metrics import get_np_metrics_from_config


class ValidationCallback(tf.keras.callbacks.Callback):
    def __init__(self, data, image_shape, input_shape, metric_names=None, has_images=True):
        super().__init__()
        self.data = data
        self.image_shape = image_shape
        self.input_shape = input_shape
        self.has_images = has_images
        self.val_metrics = get_np_metrics_from_config(metric_names)

        # Detect if the dataset has classical metrics (tuple input)
        # Only relevant when we have images.
        self.has_classical_metrics = False
        if has_images:
            for batch in self.data.take(1):
                inputs, _ = batch
                self.has_classical_metrics = isinstance(inputs, tuple)
                break

    def on_epoch_end(self, epoch, logs=None):
        y_pred = []
        y_true = []

        for batch in tqdm(self.data, total=len(self.data), desc='Validation'):
            inputs, labels = batch

            # ── Classical-only mode (no images) ─────────────────────────────
            if not self.has_images:
                batch_size = int(tf.shape(inputs)[0])
                predictions = self.model.predict(inputs, batch_size=batch_size, verbose=0)
                predictions = tf.squeeze(predictions, axis=1)
                y_pred.append(predictions.numpy())
                y_true.append(labels.numpy())
                continue

            # ── Image-based modes ───────────────────────────────────────────
            # Handle both formats: (image, score) and ((image, metrics), score)
            if self.has_classical_metrics:
                images, metrics = inputs
            else:
                images = inputs
                metrics = None

            batch_size = int(tf.shape(images)[0])

            if self.image_shape == self.input_shape:
                if metrics is not None:
                    predictions = self.model.predict((images, metrics), batch_size=batch_size, verbose=0)
                else:
                    predictions = self.model.predict(images, batch_size=batch_size, verbose=0)
                predictions = tf.squeeze(predictions, axis=1)
            else:
                # Multi-patch evaluation
                patches = tf.reshape(images, (-1,) + self.input_shape)
                if metrics is not None:
                    # Repeat metrics for each patch
                    metrics_repeated = tf.repeat(metrics, 5, axis=0)
                    patch_predictions = self.model.predict((patches, metrics_repeated), batch_size=batch_size, verbose=0)
                else:
                    patch_predictions = self.model.predict(patches, batch_size=batch_size, verbose=0)
                patch_predictions = tf.reshape(patch_predictions, (batch_size, 5))
                predictions = tf.reduce_mean(patch_predictions, axis=1)

            y_pred.append(predictions.numpy())
            y_true.append(labels.numpy())

        y_pred = np.concatenate(y_pred, axis=0)
        y_true = np.concatenate(y_true, axis=0)

        # Loss is computed on the full validation set (not chunk-averaged),
        # so batch-statistic losses (CCC, PLCC) report the true dataset-level
        # value rather than a mean of per-chunk correlations.
        logs['val_loss'] = np.round(float(self.model.loss(y_true, y_pred)), 4)

        # Compute all configured validation metrics
        for name, fn in self.val_metrics:
            logs[f'val_{name}'] = np.round(fn(y_true, y_pred), 4)
