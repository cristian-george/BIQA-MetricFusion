from tensorflow.keras.callbacks import TensorBoard


def get_tensorboard_callback(callbacks_info):
    tensorboard_info = callbacks_info.get('tensorboard', {})

    return TensorBoard(log_dir=tensorboard_info.get('log_dir', ''),
                       histogram_freq=tensorboard_info.get('histogram_freq', 0))
