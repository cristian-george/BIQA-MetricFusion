from config_parser.config_parser import ConfigParser

import os


class EnsembleTrainConfigParser(ConfigParser):
    def __init__(self, config_path='config/ensemble_train_config.json'):
        super().__init__(config_path)

    def parse(self):
        data = dict()
        root = self._config_data.get('root_data_dir', '')

        # ── New format: train_data / val_data dicts ─────────────────────
        if 'train_data' in self._config_data:
            train_data = self._config_data['train_data']
            data['train_directory'] = os.path.join(root, train_data.get('dir_path', ''))
            data['train_lb'] = os.path.join(root, train_data.get('lb_path', ''))
            csv = train_data.get('classical_metrics_csv', None)
            data['train_classical_csv'] = os.path.join(root, csv) if csv else None
        else:
            # Legacy flat keys
            legacy_root = self._config_data.get('root_directory', root)
            data['train_directory'] = os.path.join(legacy_root, self._config_data.get('train_directory', ''))
            data['train_lb'] = os.path.join(legacy_root, self._config_data.get('train_lb', ''))
            classical_csv = self._config_data.get('classical_metrics_csv', {})
            data['train_classical_csv'] = os.path.join(legacy_root, classical_csv['train']) if classical_csv.get(
                'train') else None

        if 'val_data' in self._config_data:
            val_data = self._config_data['val_data']
            data['val_directory'] = os.path.join(root, val_data.get('dir_path', ''))
            data['val_lb'] = os.path.join(root, val_data.get('lb_path', ''))
            csv = val_data.get('classical_metrics_csv', None)
            data['val_classical_csv'] = os.path.join(root, csv) if csv else None
            data['cache_val'] = val_data.get('cache', False)
        else:
            # Legacy flat keys
            legacy_root = self._config_data.get('root_directory', root)
            data['val_directory'] = os.path.join(legacy_root, self._config_data.get('val_directory', ''))
            data['val_lb'] = os.path.join(legacy_root, self._config_data.get('val_lb', ''))
            classical_csv = self._config_data.get('classical_metrics_csv', {})
            data['val_classical_csv'] = os.path.join(legacy_root, classical_csv['val']) if classical_csv.get(
                'val') else None
            data['cache_val'] = self._config_data.get('cache_val', False)

        augment_raw = self._config_data.get('augment', False)
        if isinstance(augment_raw, bool):
            data['augment'] = {
                'flip_left_right': augment_raw,
                'rotation': augment_raw,
            }
        elif isinstance(augment_raw, dict):
            data['augment'] = {
                'flip_left_right': augment_raw.get('flip_left_right', False),
                'rotation': augment_raw.get('rotation', False),
            }
        else:
            data['augment'] = {'flip_left_right': False, 'rotation': False}
        data['uniform_image_size'] = self._config_data.get('uniform_image_size', True)
        data['cache_normalization'] = self._config_data.get('cache_normalization', True)
        data['batch_size'] = self._config_data.get('batch_size', 16)
        data['epoch_size'] = self._config_data.get('epoch_size', 100)
        data['continue_train'] = self._config_data.get('continue_train', {})
        data['lr'] = self._config_data.get('lr', {})
        data['loss'] = self._config_data.get('loss', 'mse')
        data['metrics'] = self._config_data.get('metrics', ['plcc'])
        data['callbacks'] = self._config_data.get('callbacks', {})

        return data
