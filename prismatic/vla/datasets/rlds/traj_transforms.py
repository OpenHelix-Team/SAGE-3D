"""
traj_transforms.py

Contains trajectory transforms used in the orca data pipeline. Trajectory transforms operate on a dictionary
that represents a single trajectory, meaning each tensor has the same leading dimension (the trajectory length).
"""

import logging
from typing import Dict

import tensorflow as tf
import torch
import numpy as np

import os


def chunk_act_obs(traj: Dict, window_size: int, future_action_window_size: int = 0) -> Dict:
    """
    Chunks actions and observations into the given window_size.

    "observation" keys are given a new axis (at index 1) of size `window_size` containing `window_size - 1`
    observations from the past and the current observation. "action" is given a new axis (at index 1) of size
    `window_size + future_action_window_size` containing `window_size - 1` actions from the past, the current
    action, and `future_action_window_size` actions from the future. "pad_mask" is added to "observation" and
    indicates whether an observation should be considered padding (i.e. if it had come from a timestep
    before the start of the trajectory).
    """
    traj_len = tf.shape(traj["action"])[0]
    action_dim = traj["action"].shape[-1]
    effective_traj_len = traj_len - future_action_window_size
    chunk_indices = tf.broadcast_to(tf.range(-window_size + 1, 1), [effective_traj_len, window_size]) + tf.broadcast_to(
        tf.range(effective_traj_len)[:, None], [effective_traj_len, window_size]
    )

    action_chunk_indices = tf.broadcast_to(
        tf.range(-window_size + 1, 1 + future_action_window_size),
        [effective_traj_len, window_size + future_action_window_size],
    ) + tf.broadcast_to(
        tf.range(effective_traj_len)[:, None],
        [effective_traj_len, window_size + future_action_window_size],
    )

    floored_chunk_indices = tf.maximum(chunk_indices, 0)

    goal_timestep = tf.fill([effective_traj_len], traj_len - 1)

    floored_action_chunk_indices = tf.minimum(tf.maximum(action_chunk_indices, 0), goal_timestep[:, None])

    traj["observation"] = tf.nest.map_structure(lambda x: tf.gather(x, floored_chunk_indices), traj["observation"])
    traj["action"] = tf.gather(traj["action"], floored_action_chunk_indices)

    # indicates whether an entire observation is padding
    traj["observation"]["pad_mask"] = chunk_indices >= 0

    # Truncate other elements of the trajectory dict
    traj["task"] = tf.nest.map_structure(lambda x: tf.gather(x, tf.range(effective_traj_len)), traj["task"])
    traj["dataset_name"] = tf.gather(traj["dataset_name"], tf.range(effective_traj_len))
    traj["absolute_action_mask"] = tf.gather(traj["absolute_action_mask"], tf.range(effective_traj_len))
    if "episode_idx" in traj:
        traj["episode_idx"] = tf.gather(traj["episode_idx"], tf.range(effective_traj_len))
    if "tor_embeds" in traj:
        traj["tor_embeds"] = tf.gather(traj["tor_embeds"], tf.range(effective_traj_len))
    if "tor_embeds_path" in traj:
        del traj["tor_embeds_path"]
    return traj


def subsample(traj: Dict, subsample_length: int) -> Dict:
    """Subsamples trajectories to the given length."""
    traj_len = tf.shape(traj["action"])[0]
    if traj_len > subsample_length:
        indices = tf.random.shuffle(tf.range(traj_len))[:subsample_length]
        traj = tf.nest.map_structure(lambda x: tf.gather(x, indices), traj)

    return traj


def add_pad_mask_dict(traj: Dict) -> Dict:
    """
    Adds a dictionary indicating which elements of the observation/task should be treated as padding.
        =>> traj["observation"|"task"]["pad_mask_dict"] = {k: traj["observation"|"task"][k] is not padding}
    """
    traj_len = tf.shape(traj["action"])[0]

    for key in ["observation", "task"]:
        pad_mask_dict = {}
        for subkey in traj[key]:
            # Handles "language_instruction", "image_*", and "depth_*"
            if traj[key][subkey].dtype == tf.string:
                pad_mask_dict[subkey] = tf.strings.length(traj[key][subkey]) != 0

            # All other keys should not be treated as padding
            else:
                pad_mask_dict[subkey] = tf.ones([traj_len], dtype=tf.bool)

        traj[key]["pad_mask_dict"] = pad_mask_dict

    return traj

def add_midi_path_tf(traj: Dict) -> Dict:
    """
    Constructs the path to the MIDI embedding file (.pt) based on dataset name and episode ID.
    Must match the saving structure in get_save_midi_embeds.py.
    """
    traj_len = tf.shape(traj["action"])[0]
    
    episode_id = traj["episode_idx"][0]
    dataset_name = traj["dataset_name"][0] 

    midi_root = "./midi_embeddings_output"

    embed_path = tf.strings.format("{}/{}/0.7.0/{}/episode_{}.pt",
                                (midi_root, dataset_name, dataset_name, episode_id))

    embed_path = tf.strings.regex_replace(embed_path, '"', '')

    traj["tor_embeds_path"] = tf.repeat(embed_path, traj_len)
    return traj




def read_midi_embeds_from_disk(traj: Dict) -> Dict:
    traj_len = tf.shape(traj["action"])[0]
    bin_path = tf.strings.regex_replace(
        traj["tor_embeds_path"][0],
        r"\.pt$",
        ".bin",
    )
    bin_path = tf.strings.regex_replace(
        bin_path,
        "midi_embeddings_output",
        "midi_embeddings_npy_bin",
    )

    # Read raw binary
    raw = tf.io.read_file(bin_path)
    
    # Parse to float32
    embeds = tf.io.decode_raw(raw, tf.float32)
    
    # Set shape
    embeds = tf.reshape(embeds, [-1, 2, 10, 3584])
    
    # Truncate to traj_len
    embeds = embeds[:traj_len]

    traj["tor_embeds"] = embeds
    return traj

