from config_parser.config_parser import ConfigParser


class EnsembleModelConfigParser(ConfigParser):
    def __init__(self, config_path='config/ensemble_model_config.json'):
        super().__init__(config_path)

    def parse(self):
        data = dict()
        data['pretrained_models'] = self._config_data.get('pretrained_models', [])
        data['classical_algorithms'] = self._config_data.get('classical_algorithms', [])
        data['input_shape'] = tuple(self._config_data.get('input_shape', [224, 224, 3]))

        attention_config = self._config_data.get('attention_config', {})
        data['attention_config'] = {
            'd_model': attention_config.get('d_model', 128),
            'num_heads': attention_config.get('num_heads', 4),
            'dropout': attention_config.get('dropout', 0.1),
        }

        mlp_config = self._config_data.get('mlp_config', {})
        data['mlp_dense'] = mlp_config.get('dense_layers', [256, 128])
        data['mlp_dropout'] = mlp_config.get('dropout_rates', [0.3, 0.3])
        data['mlp_output_units'] = mlp_config.get('output_units', 1)

        return data
