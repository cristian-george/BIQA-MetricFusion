from config_parser.config_parser import ConfigParser


class ModelConfigParser(ConfigParser):
    """
    Parser for individual pretrained model configurations.

    Required fields:
    - net_name: architecture name (e.g. 'efficientnet_v2_s', 'inception_v3')
    - weights: path to the weights file (.h5)

    Optional fields:
    - input_shape: input image dimensions (default: [384, 512, 3])
    - pooling: pooling type (default: 'global_avg')
    - dense: list of units for dense layers
    - dropout: list of dropout rates
    """

    def __init__(self, config_path=None):
        if config_path is None:
            config_path = 'config/pretrained_models/efficientnet_v2_s/model_config.json'
        super().__init__(config_path)

    def parse(self):
        data = dict()

        if 'net_name' not in self._config_data or not self._config_data['net_name']:
            raise ValueError("Field 'net_name' is required in the model configuration")
        data['net_name'] = self._config_data['net_name']

        input_shape = self._config_data.get('input_shape', [384, 512, 3])
        data['input_shape'] = tuple(input_shape) if isinstance(input_shape, list) else input_shape

        data['pooling'] = self._config_data.get('pooling', 'global_avg')
        data['dense'] = self._config_data.get('dense', [])
        data['dropout'] = self._config_data.get('dropout', [])

        return data
