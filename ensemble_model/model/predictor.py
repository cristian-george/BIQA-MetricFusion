from keras import Model
from keras.layers import AveragePooling2D, MaxPooling2D, GlobalAveragePooling2D, GlobalMaxPooling2D, Flatten, Dense, \
    BatchNormalization, Dropout, Activation
from keras.optimizers import Adam

from config_parser.model_config_parser import ModelConfigParser
from model.vars import network_architecture


class Predictor:
    """Loads one pretrained CNN backbone (fully frozen) as a feature/score model.

    ``input_shape`` comes from the argument (ensemble mode) or the config.
    """

    def __init__(self, input_shape=None, config_path=None, model_name=None):
        """``input_shape`` is (H, W, C); if None it is read from the config."""
        self.config_parser = ModelConfigParser(config_path)
        self.config = self.config_parser.parse()

        # If input_shape is specified externally (ensemble mode), use it
        # Otherwise, read from config or use default
        if input_shape is not None:
            self.input_shape = input_shape
        else:
            self.input_shape = self.config.get('input_shape', (384, 512, 3))

        self.model_name = model_name or 'image_quality_predictor'

        self.__init_fields()
        self.__build_model()

    def __init_fields(self):
        self.net_name = self.config['net_name']
        self.pooling = self.config['pooling']
        self.dense = self.config['dense']
        self.dropout = self.config['dropout']

    def __build_model(self):
        backbone_input, backbone_output = self.__get_backbone_net()
        tuning_output = self.__get_tuning_net(backbone_output)

        self.model = Model(name=self.model_name,
                           inputs=backbone_input,
                           outputs=tuning_output)

        self._freeze_completely()

    def __get_backbone_net(self):
        if self.net_name not in list(network_architecture.keys()):
            raise ValueError('Invalid network architecture')

        network = network_architecture[self.net_name]
        backbone = network(weights=None,
                           include_top=False,
                           input_shape=self.input_shape)

        backbone.trainable = False
        for layer in backbone.layers:
            layer.trainable = False

        if self.net_name == 'vgg16':
            feats = backbone.layers[-2]
        else:
            feats = backbone.layers[-1]

        return backbone.input, feats.output

    def __get_tuning_net(self, inputs):
        if self.pooling == 'avg':
            x = AveragePooling2D((2, 2), strides=(2, 2))(inputs)
            x = Flatten()(x)
        elif self.pooling == 'max':
            x = MaxPooling2D((2, 2), strides=(2, 2))(inputs)
            x = Flatten()(x)
        elif self.pooling == 'global_avg':
            x = GlobalAveragePooling2D()(inputs)
        elif self.pooling == 'global_max':
            x = GlobalMaxPooling2D()(inputs)
        else:
            raise ValueError('Invalid pooling type')

        # Hidden layers (all except the last one)
        hidden_dense = self.dense[:-1] if len(self.dense) > 1 else []
        hidden_dropout = self.dropout \
            if len(self.dropout) >= len(hidden_dense) \
            else self.dropout + [0.0] * (len(hidden_dense) - len(self.dropout))

        for units, rate in zip(hidden_dense, hidden_dropout):
            x = Dense(units,
                      kernel_initializer='he_normal')(x)

            if self.net_name != 'vgg16':
                bn = BatchNormalization()
                bn.trainable = False  # Frozen
                x = bn(x)

            x = Activation('relu')(x)
            x = Dropout(rate)(x)

        # Output layer (last element in dense or 1 if list is empty)
        output_units = self.dense[-1] if self.dense else 1
        return Dense(output_units,
                     kernel_initializer='he_normal')(x)

    def _freeze_completely(self):
        self.model.trainable = False
        for layer in self.model.layers:
            layer.trainable = False

    def summary(self):
        self.model.summary(show_trainable=True)
        print(f"No. of layers: {len(self.model.layers)}")

    def load_weights(self, weights_path):
        self.model.load_weights(weights_path)

    def compile(self, loss=None, learning_rate=0.001, metrics=None):
        if metrics is None:
            from util.tf_metrics import plcc as _plcc
            metrics = [_plcc]
        self.model.compile(optimizer=Adam(learning_rate=learning_rate),
                           loss=loss,
                           metrics=metrics)

    def fit(self, data, epochs, initial_epoch, callbacks, validation_data=None):
        return self.model.fit(data,
                              validation_data=validation_data,
                              epochs=epochs,
                              initial_epoch=initial_epoch,
                              callbacks=callbacks)

    def predict(self, data, batch_size):
        prediction = self.model.predict(data, batch_size=batch_size, verbose=0)
        return prediction
