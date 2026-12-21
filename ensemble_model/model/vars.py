import keras
from keras.applications import VGG16, ResNet50, InceptionV3, NASNetMobile, EfficientNetV2S

# ── Column names used in CSV / DataFrames ────────────────────────────────────
COL_MOS = 'MOS'
COL_IMAGE_NAME = 'image_name'
COL_PRED_MOS = 'pred_MOS'

# ── Supported image extensions ───────────────────────────────────────────────
IMAGE_EXTENSIONS = ('.bmp', '.jpg', '.jpeg', '.png')

# ── Suffix convention for normalised metrics ─────────────────────────────────
NORM_SUFFIX = '_norm'


def strip_norm_suffix(name: str) -> str:
    """Remove the ``_norm`` suffix from a metric name, if present."""
    return name.removesuffix(NORM_SUFFIX)


network_architecture = {
    'vgg16': VGG16,
    'resnet50': ResNet50,
    'inception_v3': InceptionV3,
    'nasnet_mobile': NASNetMobile,
    'efficientnet_v2_s': EfficientNetV2S,
}

preprocess_function = {
    'vgg16': keras.applications.vgg16.preprocess_input,
    'resnet50': keras.applications.resnet.preprocess_input,
    'inception_v3': keras.applications.inception_v3.preprocess_input,
    'nasnet_mobile': keras.applications.nasnet.preprocess_input,
    'efficientnet_v2_s': keras.applications.efficientnet_v2.preprocess_input,
}
