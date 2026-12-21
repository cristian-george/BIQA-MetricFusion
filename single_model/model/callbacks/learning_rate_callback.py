import tensorflow as tf


class LearningRateCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        lr = self.model.optimizer.learning_rate
        logs['learning_rate'] = float(tf.keras.backend.get_value(lr))
