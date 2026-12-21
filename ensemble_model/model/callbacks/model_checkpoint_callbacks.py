import os

from keras.callbacks import ModelCheckpoint, EarlyStopping


def get_model_checkpoint_callbacks(callbacks_info):
    model_checkpoint_info = callbacks_info.get('model_checkpoint', {})
    ckpt_dir = model_checkpoint_info.get('ckpt_dir', '')

    callbacks = []
    ckpts_info = model_checkpoint_info.get('ckpts', [])
    for ckpt_info in ckpts_info:
        monitor = ckpt_info.get('monitor', '')
        mode = ckpt_info.get('mode', '')
        save_best_only = ckpt_info.get('save_best_only', True)
        save_weights_only = ckpt_info.get('save_weights_only', True)
        early_stopping = ckpt_info.get('early_stopping', {})

        path = os.path.join(ckpt_dir, monitor)
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)

        callbacks.append(ModelCheckpoint(
            os.path.join(str(path), 'best_model_{epoch:02d}.weights.h5'),
            monitor=monitor,
            mode=mode,
            save_best_only=save_best_only,
            save_weights_only=save_weights_only))

        callbacks.append(ModelCheckpoint(
            os.path.join(str(path), 'last_model.weights.h5'),
            monitor=monitor,
            mode=mode,
            save_best_only=False,
            save_weights_only=True))

        if early_stopping:
            patience = early_stopping.get('patience', 0)
            min_delta = early_stopping.get('min_delta', 0)
            restore_best_weights = early_stopping.get('restore_best_weights', True)
            callbacks.append(EarlyStopping(
                monitor=monitor,
                mode=mode,
                patience=patience,
                min_delta=min_delta,
                restore_best_weights=restore_best_weights))

    return callbacks
