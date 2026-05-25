"""
get_save_midi_embeds_fast.py

Speed-optimized version:
- DepthPro inference micro-batched
- Avoid CPU<->GPU roundtrips for embeddings
- Async disk writer for torch.save
- Enable TF32 / matmul precision
"""

import io
import os
import sys
import threading
import queue
import time
import draccus
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional
from PIL import Image

import depth_pro
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, CLIPProcessor, CLIPVisionModel, SiglipProcessor, SiglipVisionModel

from prismatic.vla.datasets.rlds.dataset import make_dataset_from_rlds
from prismatic.vla.datasets.rlds.oxe.materialize import make_oxe_dataset_kwargs
from prismatic.vla.datasets.rlds.oxe.materialize import ACTION_PROPRIO_NORMALIZATION_TYPE
from prismatic.vla.datasets.rlds.dataset import apply_trajectory_transforms

# --- Import Project Modules ---
sys.path.insert(0, os.getcwd())
from ssr.models.midi import MIDIInference
from ssr.utils.prompt import SSRSpecialToken, insert_tor
from depth_pro.depth_pro import create_model_and_transforms


# --- Constants ---
CLIP_PATH = "./clip-vit-large-patch14"
SIGLIP_PATH = "./siglip-so400m-patch14-384"
DEPTH_PRO_PATH = "./depth_pro.pt"
MAMBA_PATH = "./mamba-130m-hf"
MIDI_PATH = "./SSR-MIDI-7B"


# -------------------------
#  Perf helpers
# -------------------------
def enable_perf_flags():
    # TF32 boosts on Ampere+ for matmul/conv (usually safe for embeddings)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    torch.backends.cudnn.benchmark = True


# -------------------------
#  Models / alignment
# -------------------------
class VisualEmbedAligner(nn.Module):
    def __init__(self, target_side=16):
        super().__init__()
        self.target_side = target_side

    def forward(self, img_emb, depth_emb):
        # depth_emb: [B,N,L,D]
        B, N, L_depth, D_depth = depth_emb.shape
        depth_flat = depth_emb.view(B * N, L_depth, D_depth)
        src_side = int(np.sqrt(L_depth))
        depth_map = depth_flat.permute(0, 2, 1).view(B * N, D_depth, src_side, src_side)
        depth_map_resized = F.interpolate(
            depth_map,
            size=(self.target_side, self.target_side),
            mode="bilinear",
            align_corners=False,
        )
        depth_seq = depth_map_resized.flatten(2).transpose(1, 2)  # [B*N, S, D]
        cls_token = torch.zeros((B * N, 1, D_depth), dtype=depth_emb.dtype, device=depth_emb.device)
        depth_out = torch.cat([cls_token, depth_seq], dim=1)
        depth_out = depth_out.view(B, N, -1, D_depth)
        return img_emb, depth_out


# -------------------------
#  Async writer
# -------------------------
class AsyncEpisodeWriter:
    """
    Background thread to torch.save tensors without blocking main loop.
    """
    def __init__(self, max_queue: int = 64):
        self.q = queue.Queue(maxsize=max_queue)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self._stop = threading.Event()
        self._exc: Optional[BaseException] = None
        self.thread.start()

    def _run(self):
        try:
            while not self._stop.is_set():
                item = self.q.get()
                if item is None:
                    break
                save_path, tensor_bf16 = item
                save_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(tensor_bf16, save_path)
                self.q.task_done()
        except BaseException as e:
            self._exc = e

    def submit(self, save_path: Path, tensor_bf16: torch.Tensor):
        if self._exc is not None:
            raise RuntimeError("Async writer crashed") from self._exc
        self.q.put((save_path, tensor_bf16), block=True)

    def close(self):
        # Wait all tasks
        self.q.join()
        self.q.put(None)
        self.thread.join(timeout=30)
        if self._exc is not None:
            raise RuntimeError("Async writer crashed") from self._exc


class ShuffledEpisodeAccumulator:
    def __init__(self, output_root: Path, episode_lengths: Dict[Tuple[str, int], int], writer: AsyncEpisodeWriter):
        self.output_root = output_root
        self.episode_lengths = episode_lengths
        self.writer = writer
        self.buffer = defaultdict(list)
        self.saved_count = 0
        self.unknown_episodes = set()

    def add(self, dataset_name, episode_id, timestep, tensor_data: torch.Tensor):
        key = (dataset_name, episode_id)
        # store CPU to reduce GPU memory pressure
        self.buffer[key].append((int(timestep), tensor_data.detach().cpu()))

        if key in self.episode_lengths:
            expected_len = self.episode_lengths[key]
            current_len = len(self.buffer[key])
            if current_len == expected_len:
                self._save_to_disk(key)
                del self.buffer[key]
            elif current_len > expected_len:
                print(f"[WARN] Episode {key} got {current_len} frames, expected {expected_len}. Force saving.")
                self._save_to_disk(key)
                del self.buffer[key]
        else:
            if key not in self.unknown_episodes:
                print(f"[WARN] Encountered unknown episode: {key}. Will save only at finalize().")
                self.unknown_episodes.add(key)

    def _save_to_disk(self, key):
        dataset_name, episode_id = key
        frames = self.buffer[key]
        frames.sort(key=lambda x: x[0])
        sorted_tensors = [f[1] for f in frames]  # each [N, Seq, Dim] (or similar)
        full_episode_tensor = torch.stack(sorted_tensors, dim=0)  # [T, ...]
        save_dir = self.output_root / dataset_name
        save_path = save_dir / f"episode_{episode_id}.pt"
        # convert once; writer saves
        self.writer.submit(save_path, full_episode_tensor.to(torch.bfloat16))
        self.saved_count += 1

    def finalize(self):
        remaining = len(self.buffer)
        if remaining > 0:
            print(f"Finalizing: Force saving remaining {remaining} episodes (incomplete or unknown)...")
            for key in list(self.buffer.keys()):
                self._save_to_disk(key)
                del self.buffer[key]
        print(f"Done! Queued total {self.saved_count} episodes to {self.output_root}")


# -------------------------
#  RAW extraction
# -------------------------
@dataclass
class RawDataBatchTransform:
    use_wrist_image: bool = False

    def __call__(self, rlds_frame: Dict[str, Any]) -> Dict[str, Any]:
        img_primary_arr = rlds_frame["observation"]["image_primary"]
        img_bytes = img_primary_arr.item()
        img_primary = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        raw_images = [img_primary]
        if self.use_wrist_image:
            for k in rlds_frame["observation"].keys():
                if "wrist" in k:
                    img_wrist_arr = rlds_frame["observation"][k]
                    wrist_bytes = img_wrist_arr.item()
                    img_wrist = Image.open(io.BytesIO(wrist_bytes)).convert("RGB")
                    raw_images.append(img_wrist)

        lang_bytes = rlds_frame["task"]["language_instruction"]
        if isinstance(lang_bytes, np.ndarray) and lang_bytes.size == 1:
            lang_bytes = lang_bytes.item()
        lang_str = lang_bytes.decode("utf-8").lower() if isinstance(lang_bytes, (bytes, bytearray)) else str(lang_bytes).lower()

        def clean_scalar(x):
            return x.item() if isinstance(x, np.ndarray) and x.size == 1 else x

        dataset_name = clean_scalar(rlds_frame["dataset_name"])
        if isinstance(dataset_name, bytes):
            dataset_name = dataset_name.decode("utf-8")
        dataset_name = str(dataset_name)

        return {
            "raw_images": raw_images,
            "language_instruction": lang_str,
            "episode_idx": int(clean_scalar(rlds_frame["episode_idx"])),
            "dataset_name": dataset_name,
            "time_step": int(clean_scalar(rlds_frame["observation"]["timestep"])),
        }


def raw_collate_fn(batch):
    out = {
        "raw_images": [],
        "language_instruction": [],
        "episode_idx": [],
        "dataset_name": [],
        "time_step": [],
    }
    for item in batch:
        out["raw_images"].append(item["raw_images"])
        out["language_instruction"].append(item["language_instruction"])
        out["episode_idx"].append(item["episode_idx"])
        out["dataset_name"].append(item["dataset_name"])
        out["time_step"].append(item["time_step"])
    out["episode_idx"] = torch.tensor(out["episode_idx"], dtype=torch.int64)
    out["time_step"] = torch.tensor(out["time_step"], dtype=torch.int64)
    return out


# -------------------------
#  Dataset helpers
# -------------------------
@dataclass
class GenerateConfig:
    data_root_dir: str = "./data/libero"
    dataset_name: str = "libero_10_no_noops"
    batch_size: int = 8
    output_dir: str = "./midi_embeddings_output/libero_10_no_noops"

    # perf knobs
    depth_micro_batch: int = 16        # micro-batch for depth inference (B*N may be bigger)
    num_workers: int = 0              # TF as_numpy_iterator often doesn't like >0; try 0 first
    pin_memory: bool = False          # if num_workers>0, set True
    prefetch_factor: int = 2
    persistent_workers: bool = False

    try_torch_compile: bool = False   # may or may not work
    writer_queue: int = 64


def get_oxe_dataset_kwargs_and_weights(
    cfg: GenerateConfig,
    data_root_dir: Path,
    load_camera_views: Tuple[str] = ("primary",),
    load_depth: bool = False,
    load_proprio: bool = True,
    load_language: bool = True,
    action_proprio_normalization_type=ACTION_PROPRIO_NORMALIZATION_TYPE,
):
    dataset_kwargs = make_oxe_dataset_kwargs(
        cfg.dataset_name,
        data_root_dir,
        load_camera_views,
        load_depth,
        load_proprio,
        load_language,
        action_proprio_normalization_type,
    )
    return dataset_kwargs


def scan_dataset_lengths(dataset_kwargs, cfg) -> Dict[Tuple[str, int], int]:
    print("--- Scanning dataset for episode lengths ---")
    scan_ds, _ = make_dataset_from_rlds(
        **dataset_kwargs,
        train=True,
        num_parallel_calls=16,
        num_parallel_reads=8,
    )

    episode_lengths = {}
    count = 0
    for traj in tqdm.tqdm(scan_ds.as_numpy_iterator(), desc="Scanning Metadata"):
        ep_len = len(traj["observation"]["timestep"])

        d_name = traj["dataset_name"]
        if isinstance(d_name, np.ndarray) and d_name.size > 1:
            d_name = d_name[0]
        if isinstance(d_name, np.ndarray) and d_name.size == 1:
            d_name = d_name.item()
        if isinstance(d_name, bytes):
            d_name = d_name.decode("utf-8")

        ep_id = traj["episode_idx"]
        if isinstance(ep_id, np.ndarray) and ep_id.size > 1:
            ep_id = ep_id[0]
        if isinstance(ep_id, np.ndarray):
            ep_id = ep_id.item()

        key = (str(d_name), int(ep_id))
        episode_lengths[key] = int(ep_len)
        count += 1

    print(f"--- Scanned {count} episodes. Length map built. ---")
    return episode_lengths


# -------------------------
#  Depth + embed funcs (optimized)
# -------------------------
def get_depth_from_pil_microbatched(
    pil_imgs_list: List[List[Image.Image]],
    depthpro,
    depth_transform,
    device: int,
    micro_batch: int = 16,
):
    """
    Returns: torch.uint8 depth RGB tensor on CPU with shape [B, N, H, W, 3]
    Uses micro-batching to increase GPU utilization.
    """
    flat = [img for sample in pil_imgs_list for img in sample]
    B = len(pil_imgs_list)
    N = len(pil_imgs_list[0])
    assert B * N == len(flat)

    depth_rgb_chunks = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        i = 0
        while i < len(flat):
            chunk = flat[i : i + micro_batch]
            imgs = []
            f_pxs = []
            for img_pil in chunk:
                img_processed, _, f_px = depth_pro.load_pil(img_pil)
                imgs.append(depth_transform(img_processed))
                f_pxs.append(f_px)

            img_batch = torch.stack(imgs, dim=0).to(device, non_blocking=True)
            # Try batched infer; if fails, fall back to per-sample
            try:
                pred = depthpro.infer(img_batch, f_px=f_pxs)
                depth = pred["depth"]
                if depth.ndim == 4:
                    depth = depth[:, 0]
            except Exception:
                depths = []
                for j in range(img_batch.shape[0]):
                    pred = depthpro.infer(img_batch[j : j + 1], f_px=f_pxs[j])
                    d = pred["depth"]
                    if d.ndim == 4:
                        d = d[:, 0]
                    depths.append(d[0])
                depth = torch.stack(depths, 0)

            # per-sample normalize (matches your old behavior closer)
            d_min = depth.amin(dim=(1, 2), keepdim=True)
            d_max = depth.amax(dim=(1, 2), keepdim=True)
            depth_norm = (depth - d_min) / (d_max - d_min + 1e-6)

            depth_rgb = (depth_norm.unsqueeze(-1).repeat(1, 1, 1, 3) * 255).to(torch.uint8)  # [mb,H,W,3]
            depth_rgb_chunks.append(depth_rgb.cpu())
            i += micro_batch

    depth_rgb_all = torch.cat(depth_rgb_chunks, dim=0)  # [B*N,H,W,3] CPU uint8
    H, W = depth_rgb_all.shape[1], depth_rgb_all.shape[2]
    return depth_rgb_all.view(B, N, H, W, 3)


def get_visual_embeds_from_pil_fast(
    pil_imgs_list: List[List[Image.Image]],
    depth_rgb_uint8_cpu: torch.Tensor,  # [B,N,H,W,3] uint8 on CPU
    clip_processor,
    clip_model,
    siglip_processor,
    siglip_model,
):
    """
    Returns:
      image_embeds: torch.Tensor [B,N,Seq,D] on GPU
      depth_embeds: torch.Tensor [B,N,Seq,D] on GPU
    """
    device = clip_model.device
    B = len(pil_imgs_list)
    N = len(pil_imgs_list[0])

    flat_pil = [img for sample in pil_imgs_list for img in sample]
    depth_flat = depth_rgb_uint8_cpu.view(B * N, *depth_rgb_uint8_cpu.shape[2:])  # [B*N,H,W,3]

    with torch.no_grad():
        clip_inputs = clip_processor(images=flat_pil, return_tensors="pt")
        clip_inputs = {k: v.to(device, non_blocking=True) for k, v in clip_inputs.items()}
        image_embeds = clip_model(**clip_inputs).last_hidden_state  # [B*N,Seq,D]

        # SigLIP processor expects PIL/np; convert once (still cheaper than numpy roundtrips of embeds)
        siglip_inputs = siglip_processor(images=list(depth_flat.numpy()), return_tensors="pt")
        siglip_inputs = {k: v.to(device, non_blocking=True) for k, v in siglip_inputs.items()}
        depth_embeds = siglip_model(**siglip_inputs).last_hidden_state  # [B*N,Seq,D]

    image_embeds = image_embeds.view(B, N, image_embeds.shape[1], image_embeds.shape[2])
    depth_embeds = depth_embeds.view(B, N, depth_embeds.shape[1], depth_embeds.shape[2])
    return image_embeds, depth_embeds


# -------------------------
#  Main
# -------------------------
@draccus.wrap()
def main(cfg: GenerateConfig) -> None:
    device_id = 0
    torch.cuda.set_device(device_id)
    enable_perf_flags()

    output_path = Path(cfg.output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    print(f"=== MIDI Embedding Generation (FAST) ===")
    print(f"Dataset: {cfg.dataset_name}")
    print(f"Output: {output_path}")

    if "aloha" in cfg.dataset_name:
        load_camera_views = ("primary", "left_wrist", "right_wrist")
    else:
        load_camera_views = ("primary", "wrist")

    dataset_kwargs = get_oxe_dataset_kwargs_and_weights(cfg, Path(cfg.data_root_dir), load_camera_views)
    episode_lengths_map = scan_dataset_lengths(dataset_kwargs, cfg)

    print(f"\n--- Processing: {dataset_kwargs['name']} ---")
    _, dataset_statistics = make_dataset_from_rlds(**dataset_kwargs, train=True)

    # NOTE: you had num_parallel_calls/reads=1; that can throttle TF input pipeline.
    dataset, _ = make_dataset_from_rlds(
        **dataset_kwargs,
        train=True,
        num_parallel_calls=16,
        num_parallel_reads=8,
        dataset_statistics=dataset_statistics,
    )

    print("Loading models...")
    clip_processor = CLIPProcessor.from_pretrained(CLIP_PATH)
    clip_model = CLIPVisionModel.from_pretrained(CLIP_PATH).to(device_id).eval()

    siglip_processor = SiglipProcessor.from_pretrained(SIGLIP_PATH)
    siglip_model = SiglipVisionModel.from_pretrained(SIGLIP_PATH).to(device_id).eval()

    depthpro, depth_transform = create_model_and_transforms(checkpoint_uri=DEPTH_PRO_PATH)
    depthpro = depthpro.to(device_id).eval()

    mamba_tokenizer = AutoTokenizer.from_pretrained(MAMBA_PATH)
    mamba_tokenizer.add_tokens(SSRSpecialToken.TOR_TOKEN, special_tokens=True)
    tor_token_id = mamba_tokenizer._tokenizer.token_to_id(SSRSpecialToken.TOR_TOKEN)

    midi = MIDIInference.from_pretrained(MIDI_PATH, device_map=device_id).eval()
    embed_aligner = VisualEmbedAligner(target_side=16).to(device_id).eval()

    if cfg.try_torch_compile:
        try:
            clip_model = torch.compile(clip_model)
            siglip_model = torch.compile(siglip_model)
            # depthpro/midi may be dynamic; compile only if you dare:
            # depthpro = torch.compile(depthpro)
            # midi = torch.compile(midi)
            print("[INFO] torch.compile enabled for CLIP/SigLIP.")
        except Exception as e:
            print(f"[WARN] torch.compile failed, continuing without. Error: {e}")

    dataset = apply_trajectory_transforms(
        dataset,
        train=False,
        window_size=1,
        future_action_window_size=0,
        skip_unlabeled=True,
        num_parallel_calls=16,
    )
    dataset = dataset.flatten(num_parallel_calls=16)

    raw_transform = RawDataBatchTransform(use_wrist_image=True)

    class PyTorchShimDataset(torch.utils.data.IterableDataset):
        def __init__(self, tf_dataset, transform):
            self.tf_dataset = tf_dataset
            self.transform = transform

        def __iter__(self):
            for sample in self.tf_dataset.as_numpy_iterator():
                yield self.transform(sample)

    pytorch_dataset = PyTorchShimDataset(dataset, raw_transform)

    dataloader = DataLoader(
        pytorch_dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        collate_fn=raw_collate_fn,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers if cfg.num_workers > 0 else False,
        prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
    )

    writer = AsyncEpisodeWriter(max_queue=cfg.writer_queue)
    accumulator = ShuffledEpisodeAccumulator(output_path, episode_lengths_map, writer)

    try:
        total = dataset_statistics.get("num_transitions", None) if isinstance(dataset_statistics, dict) else None
    except Exception:
        total = None

    print("Starting generation loop...")
    t0 = time.time()

    with torch.no_grad():
        for batch in tqdm.tqdm(dataloader, desc="Processing", total=total):
            raw_pil_images = batch["raw_images"]  # List[List[PIL]]

            # 1) Depth micro-batched
            depth_rgb = get_depth_from_pil_microbatched(
                raw_pil_images, depthpro, depth_transform, device_id, micro_batch=cfg.depth_micro_batch
            )  # CPU uint8 [B,N,H,W,3]

            # 2) CLIP + SigLIP embeds (stay on GPU)
            image_embeds, depth_embeds = get_visual_embeds_from_pil_fast(
                raw_pil_images, depth_rgb, clip_processor, clip_model, siglip_processor, siglip_model
            )  # torch on GPU

            # 3) Text tokenize
            raw_instructions = batch["language_instruction"]
            question_with_tor = [insert_tor(text, 10) for text in raw_instructions]
            mamba_question = mamba_tokenizer(
                question_with_tor, add_special_tokens=False, return_tensors="pt", padding=True
            )
            mamba_question = {k: v.to(device_id, non_blocking=True) for k, v in mamba_question.items()}
            mamba_input_ids = mamba_question["input_ids"]
            mamba_attention_mask = mamba_question["attention_mask"]

            # 4) Align
            image_embeds_aligned, depth_embeds_aligned = embed_aligner(image_embeds, depth_embeds)

            B, N = image_embeds_aligned.shape[:2]
            image_embeds_flat = image_embeds_aligned.reshape(B * N, -1, image_embeds_aligned.shape[-1])
            depth_embeds_flat = depth_embeds_aligned.reshape(B * N, -1, depth_embeds_aligned.shape[-1])

            mamba_input_ids = mamba_input_ids.repeat_interleave(N, dim=0)
            mamba_attention_mask = mamba_attention_mask.repeat_interleave(N, dim=0)

            new_attention_part = torch.ones(
                (image_embeds_flat.shape[0], image_embeds_flat.shape[1] + depth_embeds_flat.shape[1]),
                dtype=mamba_attention_mask.dtype,
                device=mamba_attention_mask.device,
            )
            mamba_attention_mask = torch.cat([new_attention_part, mamba_attention_mask], dim=1)

            # 5) MIDI inference
            tor_embeds = midi(
                mamba_input_ids=mamba_input_ids,
                mamba_attention_mask=mamba_attention_mask,
                image_embeds=image_embeds_flat,
                depth_embeds=depth_embeds_flat,
                tor_token_id=tor_token_id,
            )

            dim_final = tor_embeds.shape[-1]
            tor_embeds_reshaped = tor_embeds.view(B, N, -1, dim_final)

            # 6) Accumulate / async save
            episode_idxs = batch["episode_idx"]
            timesteps = batch["time_step"]
            dataset_names = batch["dataset_name"]

            for i in range(B):
                accumulator.add(
                    dataset_names[i],
                    int(episode_idxs[i].item()),
                    int(timesteps[i].item()),
                    tor_embeds_reshaped[i],
                )

    accumulator.finalize()
    writer.close()

    dt = time.time() - t0
    print(f"Done! Total wall time: {dt/60:.2f} min")


if __name__ == "__main__":
    main()