import tensorflow as tf

from model.vars import preprocess_function
from util.tf_dataset import Dataset
from util.tf_preprocess_images import random_crop, random_flip_left_right, crop_5patches


def create_dataset_pipeline(dataframe,
                            directory,
                            subset='train',
                            net_name='resnet50',
                            batch_size=16,
                            target_size=(384, 512, 3),
                            augment=None,
                            sample_weights=None,
                            uniform_image_size=True):
    assert subset in ['train', 'validation', 'test']
    assert net_name in list(preprocess_function.keys())

    has_scores = 'MOS' in dataframe.columns
    has_weights = sample_weights is not None and subset == 'train'

    if subset in ['train', 'validation'] and not has_scores:
        raise ValueError(f"Missing 'MOS' column for {subset} subset.")

    dataset = Dataset.flow_from_dataframe(
        dataframe=dataframe,
        directory=directory,
        preprocessing_function=preprocess_function[net_name],
        x_col='image_name',
        y_col='MOS' if has_scores else None,
        sample_weights=sample_weights if has_weights else None
    )

    if uniform_image_size and subset != 'test':
        first = next(iter(dataset))
        raw_image = first[0] if isinstance(first, tuple) else first
        image_shape = raw_image.shape
    else:
        image_shape = None

    def process_elements(*args):
        image = args[0]
        rest = args[1:]

        if subset == 'train':
            if target_size != image_shape:
                image = random_crop(image, target_size)
            if augment:
                image = random_flip_left_right(image)
        else:
            if target_size != image_shape:
                image = crop_5patches(image, target_size)

        return (image,) + rest if rest else image

    dataset = dataset.map(process_elements, num_parallel_calls=tf.data.AUTOTUNE)

    if subset == 'train':
        buffer_size = 1024
        dataset = dataset.shuffle(buffer_size, reshuffle_each_iteration=True)

    dataset = dataset.batch(batch_size)

    if subset == 'validation':
        dataset = dataset.cache()

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, image_shape
