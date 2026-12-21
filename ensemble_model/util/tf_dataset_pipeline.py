import tensorflow as tf

from util.tf_preprocess_images import random_crop, random_flip_left_right, random_rotation, crop_5patches


def _load_raw_image(path):
    """Load the image as float32 [0-255] without preprocessing."""
    from util.tf_preprocess_images import load_and_decode_image
    return tf.cast(load_and_decode_image(path), tf.float32)


def _peek_image_shape(dataset):
    """Return the shape of the first image in the dataset (single decode)."""
    first = next(iter(dataset))
    img = first[0] if isinstance(first, tuple) else first
    return tuple(img.shape.as_list())


def create_ensemble_dataset_pipeline(dataframe,
                                     directory,
                                     classical_algorithms=None,
                                     is_training_data=True,
                                     batch_size=16,
                                     target_size=(384, 512, 3),
                                     augment=None,
                                     load_images=True,
                                     cache_data=None,
                                     uniform_image_size=True):
    """
    Build the tf.data pipeline for the ensemble (images and/or classical metrics).

    Modes: images only, images + classical metrics, or classical metrics only
    (``load_images=False``). Training data is shuffled/augmented/random-cropped;
    eval data uses 5-patch cropping. ``uniform_image_size=False`` treats the image
    size as unknown (forces cropping) for variable-size datasets. ``cache_data``
    caches non-training data in memory.

    Returns ``(dataset, image_shape)``; the dataset yields ``((image, metrics),
    score)`` / ``(image, score)`` / ``(metrics, score)`` per the mode, and
    ``image_shape`` is the source image shape (None if variable / no images).
    """
    has_classical = bool(classical_algorithms)
    has_scores = 'MOS' in dataframe.columns

    if not load_images and not has_classical:
        raise ValueError(
            "load_images=False requires classical_algorithms to be specified. "
            "The model needs at least one input source."
        )

    if is_training_data and not has_scores:
        raise ValueError("Missing 'MOS' column for training data.")

    # Verify classical metric columns exist
    if has_classical:
        missing = [c for c in classical_algorithms if c not in dataframe.columns]
        if missing:
            raise ValueError(f"Missing classical metric columns: {missing}. Run precompute_for_dataset() first.")

    # ── Classical-only mode (no images) ────────────────────────────────────
    if not load_images:
        classical_values = dataframe[classical_algorithms].values.astype('float32')

        if has_scores:
            scores = dataframe['MOS'].tolist()
            dataset = tf.data.Dataset.from_tensor_slices((classical_values, scores))
        else:
            dataset = tf.data.Dataset.from_tensor_slices(classical_values)

        if is_training_data:
            buffer_size = 1024
            dataset = dataset.shuffle(buffer_size, reshuffle_each_iteration=True)

        dataset = dataset.batch(batch_size)

        if not is_training_data and cache_data:
            dataset = dataset.cache()

        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        return dataset, None  # No image shape

    # ── Image-based mode (with or without classical metrics) ───────────────

    # Build tensors
    image_paths = dataframe['image_name'].apply(lambda x: f"{directory}/{x}").tolist()

    # Create the base dataset and load images
    if has_classical and has_scores:
        classical_values = dataframe[classical_algorithms].values.astype('float32')
        scores = dataframe['MOS'].tolist()
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, classical_values, scores))
        dataset = dataset.map(
            lambda p, m, s: (_load_raw_image(p), m, s),
            num_parallel_calls=tf.data.AUTOTUNE)
    elif has_classical and not has_scores:
        classical_values = dataframe[classical_algorithms].values.astype('float32')
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, classical_values))
        dataset = dataset.map(
            lambda p, m: (_load_raw_image(p), m),
            num_parallel_calls=tf.data.AUTOTUNE)
    elif has_scores:
        scores = dataframe['MOS'].tolist()
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, scores))
        dataset = dataset.map(
            lambda p, s: (_load_raw_image(p), s),
            num_parallel_calls=tf.data.AUTOTUNE)
    else:
        dataset = tf.data.Dataset.from_tensor_slices(image_paths)
        dataset = dataset.map(
            lambda p: _load_raw_image(p),
            num_parallel_calls=tf.data.AUTOTUNE)

    # Get image shape from a single sample (uniform sets), else leave unknown.
    image_shape = _peek_image_shape(dataset) if uniform_image_size else None

    # Apply cropping if images have different sizes or don't match target
    needs_crop = image_shape is None or tuple(target_size) != image_shape
    if needs_crop:
        crop_fn = random_crop if is_training_data else crop_5patches
        if has_classical and has_scores:
            dataset = dataset.map(
                lambda img, met, sc: (crop_fn(img, target_size), met, sc),
                num_parallel_calls=tf.data.AUTOTUNE)
        elif has_classical:
            dataset = dataset.map(
                lambda img, met: (crop_fn(img, target_size), met),
                num_parallel_calls=tf.data.AUTOTUNE)
        elif has_scores:
            dataset = dataset.map(
                lambda img, sc: (crop_fn(img, target_size), sc),
                num_parallel_calls=tf.data.AUTOTUNE)
        else:
            dataset = dataset.map(
                lambda img: crop_fn(img, target_size),
                num_parallel_calls=tf.data.AUTOTUNE)

    # Apply augmentation for training
    if is_training_data and augment:
        do_flip = augment.get('flip_left_right', False) if isinstance(augment, dict) else bool(augment)
        do_rotate = augment.get('rotation', False) if isinstance(augment, dict) else bool(augment)

        def _augment(img):
            if do_flip:
                img = random_flip_left_right(img)
            if do_rotate:
                img = random_rotation(img)
            return img

        if has_classical and has_scores:
            dataset = dataset.map(
                lambda img, met, sc: (_augment(img), met, sc),
                num_parallel_calls=tf.data.AUTOTUNE)
        elif has_classical:
            dataset = dataset.map(
                lambda img, met: (_augment(img), met),
                num_parallel_calls=tf.data.AUTOTUNE)
        elif has_scores:
            dataset = dataset.map(
                lambda img, sc: (_augment(img), sc),
                num_parallel_calls=tf.data.AUTOTUNE)
        else:
            dataset = dataset.map(
                lambda img: _augment(img),
                num_parallel_calls=tf.data.AUTOTUNE)

    # Shuffle for training
    if is_training_data:
        buffer_size = 1024
        dataset = dataset.shuffle(buffer_size, reshuffle_each_iteration=True)

    # Batch
    dataset = dataset.batch(batch_size)

    # Restructure to ((image, metrics), score) format for model.fit() if using classical + scores
    if has_classical and has_scores:
        dataset = dataset.map(
            lambda img, met, sc: ((img, met), sc),
            num_parallel_calls=tf.data.AUTOTUNE)

    # Cache non-training data if requested
    if not is_training_data and cache_data:
        dataset = dataset.cache()

    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset, image_shape
