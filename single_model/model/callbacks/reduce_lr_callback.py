from tensorflow.keras.callbacks import ReduceLROnPlateau


def get_reduce_lr_on_plateau(callbacks_info: dict):
    reduce_lr_info = callbacks_info.get('reduce_lr_on_plateau', {})
    if not reduce_lr_info:
        return None

    return ReduceLROnPlateau(monitor=reduce_lr_info.get('monitor', 'val_loss'),
                             factor=reduce_lr_info.get('factor', 0.5),
                             patience=reduce_lr_info.get('patience', 5),
                             min_delta=reduce_lr_info.get('min_delta', 1e-4),
                             cooldown=reduce_lr_info.get('cooldown', 2),
                             min_lr=reduce_lr_info.get('min_lr', 1e-7),
                             mode=reduce_lr_info.get('mode', 'min'))
