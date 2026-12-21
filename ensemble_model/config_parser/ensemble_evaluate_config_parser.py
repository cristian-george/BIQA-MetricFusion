import json
import os


class EnsembleEvaluateConfigParser:
    def __init__(self, config_path='config/ensemble_evaluate_config.json'):
        self.config_path = config_path
        with open(self.config_path, 'r') as f:
            self._config_data = json.load(f)

    def parse(self):
        data = dict()
        root = self._config_data.get('root_data_dir', '')

        # ── New format: "data" is a list of {dir_path, lb_path} dicts ───
        if 'data' in self._config_data:
            entries = self._config_data['data']
            if not isinstance(entries, list):
                raise ValueError("'data' must be a list of {dir_path, lb_path} objects.")

            test_dirs = []
            test_lbs = []
            cache_flags = []
            uniform_flags = []
            for entry in entries:
                if not isinstance(entry, dict) or 'dir_path' not in entry:
                    raise ValueError("Each 'data' entry must be a dict with at least a 'dir_path' key.")
                test_dirs.append(os.path.join(root, entry['dir_path']))
                lbl = entry.get('lb_path', None)
                if isinstance(lbl, str):
                    test_lbs.append(os.path.join(root, lbl))
                else:
                    test_lbs.append(None)
                cache_flags.append(entry.get('cache', False))
                uniform_flags.append(entry.get('uniform', True))

            data['test_dirs'] = test_dirs
            # If every label is None, store None (same semantics as before)
            data['test_lbs'] = test_lbs if any(lb is not None for lb in test_lbs) else None
            data['cache_flags'] = cache_flags
            data['uniform_flags'] = uniform_flags

        # ── Legacy format: separate test_dirs / test_lbs arrays ─────────
        else:
            test_dirs = self._config_data.get('test_dirs', '')
            if isinstance(test_dirs, str):
                test_dirs = [test_dirs]
            data['test_dirs'] = test_dirs

            test_lbs = self._config_data.get('test_lbs', None)
            if test_lbs is None:
                data['test_lbs'] = None
            elif isinstance(test_lbs, str):
                data['test_lbs'] = [test_lbs]
            elif isinstance(test_lbs, list):
                data['test_lbs'] = test_lbs
            else:
                raise ValueError("test_lbs must be null, string or list.")

            if data['test_lbs'] is not None and len(data['test_lbs']) != len(data['test_dirs']):
                raise ValueError("test_lbs length must correspond to test_dirs length.")

            data['cache_flags'] = [False] * len(data['test_dirs'])
            data['uniform_flags'] = [True] * len(data['test_dirs'])

        data['weights_path'] = self._config_data.get('weights_path', '')
        data['batch_size'] = self._config_data.get('batch_size', 16)

        return data

    def get_config_data(self):
        return self._config_data
