"""
obs_transforms.py

Contains observation-level transforms used in the orca data pipeline.

These transforms operate on the "observation" dictionary, and are applied at a per-frame level.
"""

from typing import Dict, Tuple, Union

import dlimp as dl
import tensorflow as tf
from absl import logging


# ruff: noqa: B023
def augment(obs: Dict, seed: tf.Tensor, augment_kwargs: Union[Dict, Dict[str, Dict]]) -> Dict:
    """
    Augments images with ADVANCED & SAFE transforms (No Spatial Augmentation).
    """
    image_names = {key[6:] for key in obs if key.startswith("image_")}
    
    default_kwargs = {
        "brightness_delta": 0.2,
        "contrast_lower": 0.8, "contrast_upper": 1.2,
        "saturation_lower": 0.8, "saturation_upper": 1.2,
        "hue_delta": 0.02,
        "noise_stddev": 0.02,   # Gaussian noise strength
        "prob": 0.5             # Probability for each augmentation
    }

    if "augment_order" in augment_kwargs:
        augment_kwargs = {name: augment_kwargs for name in image_names}

    for i, name in enumerate(image_names):
        if name not in augment_kwargs:
            continue
        
        kwargs = {**default_kwargs, **augment_kwargs[name]}
        logging.debug(f"Applying ADVANCED SAFE AUGMENTATION to image_{name}")

        def advanced_safe_augment_fn():
            image = obs[f"image_{name}"]
            image = tf.image.convert_image_dtype(image, dtype=tf.float32)
            
            # Generate unique seed sequence
            base_seed = tf.stack([seed[0], seed[1] + i])
            seeds = tf.random.experimental.stateless_split(base_seed, num=10) 

            # Helper: 
            def apply_randomly(img, op_fn, idx, p=kwargs["prob"]):
                should_apply = tf.random.stateless_uniform([], seed=seeds[idx]) < p
                return tf.cond(should_apply, lambda: op_fn(img), lambda: img)

            # 1. Color Jitter 
            image = apply_randomly(image, lambda x: tf.image.stateless_random_brightness(x, kwargs["brightness_delta"], seed=seeds[1]), 1)
            image = apply_randomly(image, lambda x: tf.image.stateless_random_contrast(x, kwargs["contrast_lower"], kwargs["contrast_upper"], seed=seeds[2]), 2)
            image = apply_randomly(image, lambda x: tf.image.stateless_random_saturation(x, kwargs["saturation_lower"], kwargs["saturation_upper"], seed=seeds[3]), 3)
            image = apply_randomly(image, lambda x: tf.image.stateless_random_hue(x, kwargs["hue_delta"], seed=seeds[4]), 4)

            # 2. Gaussian Noise 
            def add_noise(img):
                noise = tf.random.stateless_normal(tf.shape(img), stddev=kwargs["noise_stddev"], seed=seeds[5])
                return tf.clip_by_value(img + noise, 0.0, 1.0)
            image = apply_randomly(image, add_noise, 5, p=0.3)

            # 3. Random Blur 
            def simulate_blur(img):
                h = tf.shape(img)[0]
                w = tf.shape(img)[1]
                scale = tf.random.stateless_uniform([], minval=0.5, maxval=0.9, seed=seeds[6])
                new_h = tf.cast(tf.cast(h, tf.float32) * scale, tf.int32)
                new_w = tf.cast(tf.cast(w, tf.float32) * scale, tf.int32)
                img_small = tf.image.resize(img, [new_h, new_w], method='bilinear')
                return tf.image.resize(img_small, [h, w], method='bilinear')
            
            image = apply_randomly(image, simulate_blur, 6, p=0.2)
            
            # 4. JPEG Quality 
            def jpeg_degrade(img):
                img_uint8 = tf.image.convert_image_dtype(img, dtype=tf.uint8, saturate=True)
                quality = tf.random.stateless_uniform([], minval=50, maxval=100, dtype=tf.int32, seed=seeds[7])
                img_jpeg = tf.image.adjust_jpeg_quality(img_uint8, quality)
                return tf.image.convert_image_dtype(img_jpeg, dtype=tf.float32)
            
            image = apply_randomly(image, jpeg_degrade, 7, p=0.2)

            # 5. Random Grayscale
            def to_gray(img):
                return tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(img))
            image = apply_randomly(image, to_gray, 8, p=0.1)

            image = tf.clip_by_value(image, 0.0, 1.0)
            image = tf.image.convert_image_dtype(image, dtype=tf.uint8, saturate=True)
            return image

        # Apply augmentation
        obs[f"image_{name}"] = tf.cond(
            obs["pad_mask_dict"][f"image_{name}"],
            advanced_safe_augment_fn,
            lambda: obs[f"image_{name}"],
        )

    return obs


def decode_and_resize(
    obs: Dict,
    resize_size: Union[Tuple[int, int], Dict[str, Tuple[int, int]]],
    depth_resize_size: Union[Tuple[int, int], Dict[str, Tuple[int, int]]],
) -> Dict:
    """Decodes images and depth images, and then optionally resizes them."""
    image_names = {key[6:] for key in obs if key.startswith("image_")}
    depth_names = {key[6:] for key in obs if key.startswith("depth_")}

    if isinstance(resize_size, tuple):
        resize_size = {name: resize_size for name in image_names}
    if isinstance(depth_resize_size, tuple):
        depth_resize_size = {name: depth_resize_size for name in depth_names}

    for name in image_names:
        if name not in resize_size:
            logging.warning(
                f"No resize_size was provided for image_{name}. This will result in 1x1 "
                "padding images, which may cause errors if you mix padding and non-padding images."
            )
        image = obs[f"image_{name}"]
        if image.dtype == tf.string:
            if tf.strings.length(image) == 0:
                # this is a padding image
                image = tf.zeros((*resize_size.get(name, (1, 1)), 3), dtype=tf.uint8)
            else:
                image = tf.io.decode_image(image, expand_animations=False, dtype=tf.uint8)
        elif image.dtype != tf.uint8:
            raise ValueError(f"Unsupported image dtype: found image_{name} with dtype {image.dtype}")
        
        # Ensure image has 3 channels (sometimes png is 4 or grayscale is 1)
        if image.shape.rank == 3 and image.shape[2] == 1:
             image = tf.image.grayscale_to_rgb(image)
        # Squeeze if needed or ensure shape is correct before resize if strictly required, 
        # but dl.transforms.resize_image handles it well usually.
        
        if name in resize_size:
            image = dl.transforms.resize_image(image, size=resize_size[name])
        obs[f"image_{name}"] = image

    for name in depth_names:
        if name not in depth_resize_size:
            logging.warning(
                f"No depth_resize_size was provided for depth_{name}. This will result in 1x1 "
                "padding depth images, which may cause errors if you mix padding and non-padding images."
            )
        depth = obs[f"depth_{name}"]

        if depth.dtype == tf.string:
            if tf.strings.length(depth) == 0:
                depth = tf.zeros((*depth_resize_size.get(name, (1, 1)), 1), dtype=tf.float32)
            else:
                depth = tf.io.decode_image(depth, expand_animations=False, dtype=tf.float32)[..., 0]
        elif depth.dtype != tf.float32:
            raise ValueError(f"Unsupported depth dtype: found depth_{name} with dtype {depth.dtype}")

        if name in depth_resize_size:
            depth = dl.transforms.resize_depth_image(depth, size=depth_resize_size[name])

        obs[f"depth_{name}"] = depth

    return obs