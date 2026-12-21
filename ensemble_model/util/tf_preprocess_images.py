import tensorflow as tf
import math


def load_and_decode_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.cast(image, tf.float32)
    return image


def random_flip_left_right(image):
    image = tf.image.random_flip_left_right(image)
    return image


def random_rotation(image, max_angle=15.0):
    max_angle_rad = max_angle * (math.pi / 180.0)
    angle_rad = tf.random.uniform((), minval=-max_angle_rad, maxval=max_angle_rad)

    cos_a = tf.cos(angle_rad)
    sin_a = tf.sin(angle_rad)

    img_shape = tf.shape(image)
    h = tf.cast(img_shape[0], tf.float32)
    w = tf.cast(img_shape[1], tf.float32)

    cy, cx = (h - 1.0) / 2.0, (w - 1.0) / 2.0

    transform = tf.stack([
        cos_a, sin_a, cx - cos_a * cx - sin_a * cy,
        -sin_a, cos_a, cy + sin_a * cx - cos_a * cy,
        0.0, 0.0,
    ])
    transform = tf.reshape(transform, [1, 8])
    image_4d = tf.expand_dims(image, 0)

    rotated = tf.raw_ops.ImageProjectiveTransformV3(
        images=image_4d,
        transforms=transform,
        output_shape=img_shape[:2],
        fill_value=tf.constant(0, dtype=image.dtype),
        interpolation='BILINEAR',
        fill_mode='REFLECT',
    )

    return tf.squeeze(rotated, 0)


def random_crop(image, crop_size):
    image_shape = tf.shape(image)[:2]
    offset_height = tf.random.uniform((), minval=0, maxval=image_shape[0] - crop_size[0] + 1, dtype=tf.int32)
    offset_width = tf.random.uniform((), minval=0, maxval=image_shape[1] - crop_size[1] + 1, dtype=tf.int32)

    image = tf.image.crop_to_bounding_box(image, offset_height, offset_width, crop_size[0], crop_size[1])
    return image


def crop_5patches(image, target_size):
    image_shape = tf.shape(image)[:2]
    height, width = image_shape[0], image_shape[1]
    center = (height // 2, width // 2)

    patches = [
        # Top-left
        tf.image.crop_to_bounding_box(image,
                                      0,
                                      0,
                                      target_size[0],
                                      target_size[1]),
        # Top-right
        tf.image.crop_to_bounding_box(image,
                                      0,
                                      width - target_size[1],
                                      target_size[0],
                                      target_size[1]),
        # Bottom-left
        tf.image.crop_to_bounding_box(image,
                                      height - target_size[0],
                                      0,
                                      target_size[0],
                                      target_size[1]),
        # Bottom-right
        tf.image.crop_to_bounding_box(image,
                                      height - target_size[0],
                                      width - target_size[1],
                                      target_size[0],
                                      target_size[1]),
        # Center
        tf.image.crop_to_bounding_box(image,
                                      center[0] - target_size[0] // 2,
                                      center[1] - target_size[1] // 2,
                                      target_size[0],
                                      target_size[1])
    ]

    return tf.stack(patches)
