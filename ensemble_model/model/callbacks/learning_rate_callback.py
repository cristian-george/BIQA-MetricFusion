import tensorflow as tf


class LearningRateCallback(tf.keras.callbacks.Callback):
    """Log the optimizer's current learning rate into the epoch logs.

    Works both with a constant learning rate and with a
    ``LearningRateSchedule`` (evaluated at the current iteration).
    """

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        lr = self.model.optimizer.learning_rate
        if callable(lr):
            lr = lr(self.model.optimizer.iterations)
        logs['learning_rate'] = float(lr)
