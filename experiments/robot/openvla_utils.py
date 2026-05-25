"""Utils for evaluating OpenVLA or fine-tuned OpenVLA policies."""

import filecmp
import json
import os
import shutil
import time
import depth_pro
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import json_numpy
import numpy as np
import requests
import tensorflow as tf
import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
import torch.nn.functional as F
# Apply JSON numpy patch for serialization
json_numpy.patch()

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.action_heads import DiffusionActionHead, L1RegressionActionHead
from prismatic.models.film_vit_wrapper import FiLMedPrismaticVisionBackbone
from prismatic.models.projectors import NoisyActionProjector, ProprioProjector
from prismatic.vla.constants import (
    ACTION_DIM,
    ACTION_PROPRIO_NORMALIZATION_TYPE,
)
from prismatic.vla.datasets.rlds.utils.data_utils import NormalizationType
from ssr.models.midi import MIDIInference
from ssr.utils.prompt import SSRSpecialToken, insert_tor
from depth_pro import create_model_and_transforms
from transformers import AutoTokenizer, CLIPProcessor, CLIPVisionModel, SiglipProcessor, SiglipVisionModel
from PIL import Image
from torchvision import transforms
from ssr.utils.prompt import SSRSpecialToken, insert_tor
from depth_pro.depth_pro import DepthPro
from depth_pro.utils import load_rgb, load_pil

import torch.nn as nn
class TorAdapter(nn.Module):
    def __init__(
            self, 
            input_dim: int, 
            output_dim: int,
            use_vlm_norm: bool = True,
        ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.fc1 = nn.Linear(self.input_dim, self.output_dim, bias=True)
        self.fc2 = nn.Linear(self.output_dim, self.output_dim, bias=True)
        self.act_fn1 = nn.GELU()
        
        self.vlm_norm = nn.LayerNorm(input_dim) if use_vlm_norm else None

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

    def align_dimension(self, Tor_embedding: torch.Tensor = None) -> torch.Tensor:
        if self.vlm_norm is not None:
            Tor_embedding = self.vlm_norm(Tor_embedding)
        projected_features = self.fc1(Tor_embedding)
        projected_features = self.act_fn1(projected_features)
        projected_features = self.fc2(projected_features)
        return projected_features
    
    def forward(self, x):
        x = self.align_dimension(x)
        return x


# Initialize important constants
DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
OPENVLA_IMAGE_SIZE = 224  # Standard image size expected by OpenVLA

# Configure NumPy print settings
np.set_printoptions(formatter={"float": lambda x: "{0:0.3f}".format(x)})

CLIP_PATH = "./clip-vit-large-patch14"
SIGLIP_PATH = "./siglip-so400m-patch14-384"
DEPTH_PRO_PATH = "./depth_pro.pt"
MAMBA_PATH = "./mamba-130m-hf"
MIDI_PATH = "./SSR-MIDI-7B"


class VisualEmbedAligner(torch.nn.Module):
    def __init__(self, target_side=16): 
        super().__init__()
        self.target_side = target_side
    
    def forward(self, img_emb, depth_emb):
        B, N, L_depth, D_depth = depth_emb.shape
        depth_flat = depth_emb.view(B * N, L_depth, D_depth)
        src_side = int(np.sqrt(L_depth))
        depth_map = depth_flat.permute(0, 2, 1).view(B * N, D_depth, src_side, src_side)
        
        depth_map_resized = F.interpolate(
            depth_map, 
            size=(self.target_side, self.target_side), 
            mode='bilinear', 
            align_corners=False
        )
        
        depth_seq = depth_map_resized.flatten(2).transpose(1, 2)
        cls_token = torch.zeros((B * N, 1, D_depth), dtype=depth_emb.dtype, device=depth_emb.device)
        depth_out = torch.cat([cls_token, depth_seq], dim=1)
        depth_out = depth_out.view(B, N, -1, D_depth)
        return img_emb, depth_out
    
""" class TorCrossAttentionModule(torch.nn.Module):
    def __init__(self, embed_dim, num_heads=16):
        super().__init__()
        self.norm = torch.nn.LayerNorm(embed_dim)
        self.cross_attn = torch.nn.MultiheadAttention(
            embed_dim=embed_dim, 
            num_heads=num_heads, 
            batch_first=True
        )
        self.gate_alpha = torch.nn.Parameter(torch.zeros(1)) 

    def forward(self, input_embeddings, tor_embeds):
        query = self.norm(input_embeddings)
        attn_output, _ = self.cross_attn(
            query=query,
            key=tor_embeds,
            value=tor_embeds
        )
        gate = torch.tanh(self.gate_alpha)
        return attn_output * gate """
    
class MidiInferenceWrapper:
    def __init__(self, device):
        self.device = device
        print("Initializing MIDI Inference Pipeline...")
        # 1. Visual Encoders
        self.clip_processor = CLIPProcessor.from_pretrained(CLIP_PATH)
        self.clip_model = CLIPVisionModel.from_pretrained(CLIP_PATH).to(device).eval()
        
        self.siglip_processor = SiglipProcessor.from_pretrained(SIGLIP_PATH)
        self.siglip_model = SiglipVisionModel.from_pretrained(SIGLIP_PATH).to(device).eval()
        
        # 2. DepthPro
        self.depthpro, self.depth_transform = create_model_and_transforms(checkpoint_uri=DEPTH_PRO_PATH)
        self.depthpro = self.depthpro.to(device).eval()
        
        # 3. MIDI
        self.mamba_tokenizer = AutoTokenizer.from_pretrained(MAMBA_PATH)
        self.mamba_tokenizer.add_tokens(SSRSpecialToken.TOR_TOKEN, special_tokens=True)
        self.tor_token_id = self.mamba_tokenizer._tokenizer.token_to_id(SSRSpecialToken.TOR_TOKEN)
        self.midi = MIDIInference.from_pretrained(MIDI_PATH).to(device).eval()
        self.embed_aligner = VisualEmbedAligner(target_side=16).to(device).eval()
        
        print("MIDI pipeline loaded.")

    def _get_depth(self, pil_imgs):
        depth_results = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): 
            for img_pil in pil_imgs:
                img1 = Image.open("image.png")
                img_pil = img1
                img_processed, _, f_px = depth_pro.load_pil(img_pil)
                img_input = self.depth_transform(img_processed).to(self.device)
                prediction = self.depthpro.infer(img_input, f_px=f_px)
                depth = prediction["depth"]
                d_min = depth.min()
                d_max = depth.max()
                depth_norm = (depth - d_min) / (d_max - d_min + 1e-6)
                depth_results.append(depth_norm)
        
        depth_stack = torch.stack(depth_results) 
        _, H_out, W_out = depth_stack.shape
        depth_stack = depth_stack.unsqueeze(-1).repeat(1, 1, 1, 3)
        depth_stack = (depth_stack * 255).byte()
        return depth_stack.cpu().numpy()
    
    def _get_visual_embeds(self, pil_imgs, raw_depth):
        with torch.no_grad():
            clip_inputs = self.clip_processor(images=pil_imgs, return_tensors="pt").to(self.device)
            image_embeds = self.clip_model(**clip_inputs).last_hidden_state # [N, Seq, Dim]
            siglip_inputs = self.siglip_processor(images=list(raw_depth), return_tensors="pt").to(self.device)
            depth_embeds = self.siglip_model(**siglip_inputs).last_hidden_state # [N, Seq, Dim]
            
        return image_embeds, depth_embeds
    
    @torch.no_grad()
    def get_tor_embeds(self, obs_images_pil, task_description):
        """
        Input: 
            obs_images_pil: List[PIL.Image], e.g. [primary] or [primary, wrist]
            task_description: str
        Output:
            tor_embeds: torch.Tensor [1, N*Seq, Dim]
        """
        N = len(obs_images_pil)
        
        # 1. Depth Extraction
        raw_depth = self._get_depth(obs_images_pil)

        # 2. Visual Embeddings (CLIP + SigLIP)
        image_embeds, depth_embeds = self._get_visual_embeds(obs_images_pil, raw_depth)

        # 3. Alignment
        img_aligned, dep_aligned = self.embed_aligner(image_embeds.unsqueeze(0), depth_embeds.unsqueeze(0))
        # [1, N, Seq, D] -> [1*N, Seq, D]
        img_flat = img_aligned.view(1*N, -1, img_aligned.shape[-1])
        dep_flat = dep_aligned.view(1*N, -1, dep_aligned.shape[-1])
        
        # 4. Text Processing (Use insert_tor)
        question_with_tor = [insert_tor(task_description, 10)]
        mamba_question = self.mamba_tokenizer(question_with_tor, add_special_tokens=False, return_tensors="pt", padding=True)
        mamba_input_ids = mamba_question["input_ids"].to(self.device) # [1, L]
        mamba_attention_mask = mamba_question["attention_mask"].to(self.device)
        
        # Repeat for each image in the sequence (standard MIDI logic)
        mamba_input_ids = mamba_input_ids.repeat_interleave(N, dim=0)
        mamba_attention_mask = mamba_attention_mask.repeat_interleave(N, dim=0)
        
        new_att = torch.ones(
            (img_flat.shape[0], img_flat.shape[1] + dep_flat.shape[1]), 
            dtype=mamba_attention_mask.dtype, 
            device=self.device
        )
        mamba_attention_mask = torch.cat([new_att, mamba_attention_mask], dim=1)
        
        # 5. MIDI Forward
        tor_embeds = self.midi(
            mamba_input_ids=mamba_input_ids,
            mamba_attention_mask=mamba_attention_mask,
            image_embeds=img_flat,
            depth_embeds=dep_flat,
            tor_token_id=self.tor_token_id
        )
        
        # 6. Reshape: [B*N, Seq, Dim] -> [B, N*Seq, Dim] (Batch size is 1 here)
        dim_final = tor_embeds.shape[-1]
        tor_embeds = tor_embeds.view(1, -1, dim_final)
        return tor_embeds

def get_midi_components(cfg: Any) -> Tuple[torch.nn.Module, Any]:
    print("Loading MIDI components...")
    
    tor_adapter = TorAdapter(input_dim=3584, output_dim=4096).to(DEVICE).to(torch.bfloat16)
    tor_adapter.eval()
 
    adapter_filename = "tor_adapter--latest_checkpoint.pt" 
    if model_is_on_hf_hub(cfg.pretrained_checkpoint):
        adapter_path = hf_hub_download(repo_id=cfg.pretrained_checkpoint, filename=adapter_filename)
    else:
        checkpoint_files = []
        file_pattern = 'tor_adapter'
        for filename in os.listdir(cfg.pretrained_checkpoint):
            if cfg.use_merge:
                if "action" in filename or "tor_adapter" in filename:
                    if file_pattern in filename and "checkpoint" in filename:
                        full_path = os.path.join(cfg.pretrained_checkpoint, filename)
                        checkpoint_files.append(full_path)
                else:
                    if file_pattern in filename and "merge" in filename:
                        full_path = os.path.join(cfg.pretrained_checkpoint, filename)
                        checkpoint_files.append(full_path)
            else:
                if file_pattern in filename and "checkpoint" in filename:
                    full_path = os.path.join(cfg.pretrained_checkpoint, filename)
                    checkpoint_files.append(full_path)

        adapter_path = checkpoint_files[0]
    print(checkpoint_files)

    print(f"Loading Adapter weights from: {adapter_path}")
    state_dict = load_component_state_dict(adapter_path) 
    tor_adapter.load_state_dict(state_dict)

    # 2. Initialize MIDI Pipeline
    midi_pipeline = MidiInferenceWrapper(DEVICE)
    
    return tor_adapter, midi_pipeline

""" def get_cross_attn(cfg: Any, llm_dim: int) -> Optional[torch.nn.Module]:
    
    Get Cross Attention Module for TOR embeddings.
    
    print("Loading TorCrossAttentionModule...")
    
    if model_is_on_hf_hub(cfg.pretrained_checkpoint):
        raise NotImplementedError("HF Hub loading for CrossAttn not implemented yet.")
    else:
        import glob
        checkpoint_dir = cfg.pretrained_checkpoint
        if os.path.isfile(checkpoint_dir):
            checkpoint_dir = os.path.dirname(checkpoint_dir)
        candidates = glob.glob(os.path.join(checkpoint_dir, "tor_cross_attn--*.pt"))  
        if len(candidates) == 0:
            print("Warning: No cross_attn_modules checkpoint found! (Ignore if not using it)")
            return None
        ckpt_path = candidates[0]

    module = TorCrossAttentionModule(embed_dim=llm_dim, num_heads=16)
    
    print(f"Loading Cross Attn weights from: {ckpt_path}")
    raw_state_dict = torch.load(ckpt_path, map_location="cpu")
    new_state_dict = {}
    for k, v in raw_state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v 
        else:
            new_state_dict[k] = v
    raw_state_dict = new_state_dict
    if "tor_cross_attn" in raw_state_dict and "tor_attn_norm" in raw_state_dict:
        print("Converting legacy checkpoint format and merging LoRA weights...")
        new_state_dict = {}
        
        for k, v in raw_state_dict["tor_attn_norm"].items():
            new_state_dict[f"norm.{k}"] = v
        out_proj_parts = {} 
        
        for k, v in raw_state_dict["tor_cross_attn"].items():
            
            if "out_proj" in k and ("lora_" in k or "base_layer" in k):
                out_proj_parts[k] = v
            else:
                new_state_dict[f"cross_attn.{k}"] = v
        
        if "out_proj.base_layer.weight" in out_proj_parts:
            print("  -> Merging LoRA for out_proj...")
            base_w = out_proj_parts["out_proj.base_layer.weight"]
            
            if "out_proj.lora_A.default.weight" in out_proj_parts:
                lora_a = out_proj_parts["out_proj.lora_A.default.weight"]
                lora_b = out_proj_parts["out_proj.lora_B.default.weight"]               
                scaling = 16.0 / 32.0               
                merged_w = base_w + (lora_b @ lora_a) * scaling
            else:
                merged_w = base_w

            new_state_dict["cross_attn.out_proj.weight"] = merged_w
            if "out_proj.base_layer.bias" in out_proj_parts:
                new_state_dict["cross_attn.out_proj.bias"] = out_proj_parts["out_proj.base_layer.bias"]
        module.load_state_dict(new_state_dict)
        
    else:
        module.load_state_dict(raw_state_dict)


    module = module.to(DEVICE).to(torch.bfloat16)
    module.eval()
    
    return module """

def model_is_on_hf_hub(model_path: str) -> bool:
    """Checks whether a model path points to a model on Hugging Face Hub."""
    # If the API call below runs without error, the model is on the hub
    try:
        HfApi().model_info(model_path)
        return True
    except Exception:
        return False


def update_auto_map(pretrained_checkpoint: str) -> None:
    """
    Update the AutoMap configuration in the checkpoint config.json file.

    This loads the config.json file inside the checkpoint directory and overwrites
    the AutoConfig and AutoModelForVision2Seq fields to use OpenVLA-specific classes.

    Args:
        pretrained_checkpoint: Path to the checkpoint directory
    """
    if not os.path.isdir(pretrained_checkpoint):
        return

    config_path = os.path.join(pretrained_checkpoint, "config.json")
    if not os.path.exists(config_path):
        print(f"Warning: No config.json found at {config_path}")
        return

    # Create timestamped backup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(pretrained_checkpoint, f"config.json.back.{timestamp}")
    shutil.copy2(config_path, backup_path)
    print(f"Created backup of original config at: {os.path.abspath(backup_path)}")

    # Read and update the config
    with open(config_path, "r") as f:
        config = json.load(f)

    config["auto_map"] = {
        "AutoConfig": "configuration_prismatic.OpenVLAConfig",
        "AutoModelForVision2Seq": "modeling_prismatic.OpenVLAForActionPrediction",
    }

    # Write back the updated config
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"Updated config.json at: {os.path.abspath(config_path)}")
    print("Changes made:")
    print('  - Set AutoConfig to "configuration_prismatic.OpenVLAConfig"')
    print('  - Set AutoModelForVision2Seq to "modeling_prismatic.OpenVLAForActionPrediction"')


def check_identical_files(path1: Union[str, Path], path2: Union[str, Path]) -> bool:
    """
    Check if two files are identical in content.

    Args:
        path1: Path to the first file
        path2: Path to the second file

    Returns:
        bool: True if files are identical, False otherwise
    """
    path1, path2 = Path(path1), Path(path2)

    # First check if file sizes match
    if path1.stat().st_size != path2.stat().st_size:
        return False

    # Check if contents match
    return filecmp.cmp(path1, path2, shallow=False)


def _handle_file_sync(curr_filepath: str, checkpoint_filepath: str, file_type: str) -> None:
    """
    Handle syncing of files between current directory and checkpoint.

    Creates backups if files exist but differ, and copies current versions to checkpoint.

    Args:
        curr_filepath: Path to the current file version
        checkpoint_filepath: Path where the file should be in the checkpoint
        file_type: Description of the file type for logging
    """
    if os.path.exists(checkpoint_filepath):
        # Check if existing files are identical
        match = check_identical_files(curr_filepath, checkpoint_filepath)

        if not match:
            print(
                "\n------------------------------------------------------------------------------------------------\n"
                f"Found mismatch between:\n"
                f"Current:   {curr_filepath}\n"
                f"Checkpoint: {checkpoint_filepath}\n"
            )

            # Create timestamped backup
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = f"{checkpoint_filepath}.back.{timestamp}"
            shutil.copy2(checkpoint_filepath, backup_path)
            print(f"Created backup of original checkpoint file at: {os.path.abspath(backup_path)}")

            # Copy current version to checkpoint directory
            shutil.copy2(curr_filepath, checkpoint_filepath)
            print(f"Copied current version to checkpoint at: {os.path.abspath(checkpoint_filepath)}")
            print(
                f"Changes complete. The checkpoint will now use the current version of {file_type}"
                "\n------------------------------------------------------------------------------------------------\n"
            )
    else:
        # If file doesn't exist in checkpoint directory, copy it
        shutil.copy2(curr_filepath, checkpoint_filepath)
        print(
            "\n------------------------------------------------------------------------------------------------\n"
            f"No {file_type} found in checkpoint directory.\n"
            f"Copied current version from: {curr_filepath}\n"
            f"To checkpoint location: {os.path.abspath(checkpoint_filepath)}"
            "\n------------------------------------------------------------------------------------------------\n"
        )


def check_model_logic_mismatch(pretrained_checkpoint: str) -> None:
    """
    Check and sync model logic files between current code and checkpoint.

    Handles the relationship between current and checkpoint versions of both
    modeling_prismatic.py and configuration_prismatic.py:
    - If checkpoint file exists and differs: creates backup and copies current version
    - If checkpoint file doesn't exist: copies current version

    Args:
        pretrained_checkpoint: Path to the checkpoint directory
    """
    if not os.path.isdir(pretrained_checkpoint):
        return

    # Find current files
    curr_files = {"modeling_prismatic.py": None, "configuration_prismatic.py": None}

    for root, _, files in os.walk("./prismatic/"):
        for filename in curr_files.keys():
            if filename in files and curr_files[filename] is None:
                curr_files[filename] = os.path.join(root, filename)

    # Check and handle each file
    for filename, curr_filepath in curr_files.items():
        if curr_filepath is None:
            print(f"WARNING: `{filename}` is not found anywhere in the current directory.")
            continue

        checkpoint_filepath = os.path.join(pretrained_checkpoint, filename)
        _handle_file_sync(curr_filepath, checkpoint_filepath, filename)


def find_checkpoint_file(cfg, pretrained_checkpoint: str, file_pattern: str) -> str:
    """
    Find a specific checkpoint file matching a pattern.

    Args:
        pretrained_checkpoint: Path to the checkpoint directory
        file_pattern: String pattern to match in filenames

    Returns:
        str: Path to the matching checkpoint file

    Raises:
        AssertionError: If no files or multiple files match the pattern
    """
    assert os.path.isdir(pretrained_checkpoint), f"Checkpoint path must be a directory: {pretrained_checkpoint}"

    checkpoint_files = []
    for filename in os.listdir(pretrained_checkpoint):
        if cfg.use_merge:
            if "action" in filename or "tor_adapter" in filename:
                if file_pattern in filename and "checkpoint" in filename:
                    full_path = os.path.join(pretrained_checkpoint, filename)
                    checkpoint_files.append(full_path)
            else:
                if file_pattern in filename and "merge" in filename:
                    full_path = os.path.join(pretrained_checkpoint, filename)
                    checkpoint_files.append(full_path)
        else:
            if file_pattern in filename and "checkpoint" in filename:
                full_path = os.path.join(pretrained_checkpoint, filename)
                checkpoint_files.append(full_path)
    print(checkpoint_files)
    assert len(checkpoint_files) == 1, (
        f"Expected exactly 1 {file_pattern} checkpoint but found {len(checkpoint_files)} in directory: {pretrained_checkpoint}"
    )

    return checkpoint_files[0]


def load_component_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    """
    Load a component's state dict from checkpoint and handle DDP prefix if present.

    Args:
        checkpoint_path: Path to the checkpoint file

    Returns:
        Dict: The processed state dictionary for loading
    """
    state_dict = torch.load(checkpoint_path, weights_only=True)

    # If the component was trained with DDP, elements in the state dict have prefix "module." which we must remove
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v

    return new_state_dict


def get_vla(cfg: Any) -> torch.nn.Module:
    """
    Load and initialize the VLA model from checkpoint.

    Args:
        cfg: Configuration object

    Returns:
        torch.nn.Module: The initialized VLA model
    """
    print("Instantiating pretrained VLA policy...")

    # If loading a locally stored pretrained checkpoint, check whether config or model files
    # need to be synced so that any changes the user makes to the VLA modeling code will
    # actually go into effect
    # If loading a pretrained checkpoint from Hugging Face Hub, we just assume that the policy
    # will be used as is, with its original modeling logic
    if not model_is_on_hf_hub(cfg.pretrained_checkpoint):
        # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
        AutoConfig.register("openvla", OpenVLAConfig)
        AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
        AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
        AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

        # Update config.json and sync model files
        update_auto_map(cfg.pretrained_checkpoint)
        check_model_logic_mismatch(cfg.pretrained_checkpoint)

    # Load the model
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.pretrained_checkpoint,
        # attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        load_in_8bit=cfg.load_in_8bit,
        load_in_4bit=cfg.load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    # If using FiLM, wrap the vision backbone to allow for infusion of language inputs
    if cfg.use_film:
        vla = _apply_film_to_vla(vla, cfg)

    # Set number of images in model input
    vla.vision_backbone.set_num_images_in_input(cfg.num_images_in_input)

    vla.eval()

    # Move model to device if not using quantization
    if not cfg.load_in_8bit and not cfg.load_in_4bit:
        vla = vla.to(DEVICE)

    # Load dataset stats for action normalization
    _load_dataset_stats(vla, cfg.pretrained_checkpoint)

    return vla


def _apply_film_to_vla(vla: torch.nn.Module, cfg: Any) -> torch.nn.Module:
    """
    Apply FiLM (Feature-wise Linear Modulation) to the VLA vision backbone.

    Args:
        vla: The VLA model
        cfg: Configuration object with model parameters

    Returns:
        torch.nn.Module: VLA model with FiLM applied
    """
    from peft import LoraConfig, get_peft_model

    # Apply LoRA configuration
    lora_config = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=min(cfg.lora_rank, 16),
        lora_dropout=0.0,
        target_modules="all-linear",
        init_lora_weights="gaussian",
    )
    vla = get_peft_model(vla, lora_config)

    # Create and apply FiLMed vision backbone
    new_vision_backbone = FiLMedPrismaticVisionBackbone(
        vision_backbone=vla.vision_backbone, llm_dim=vla.llm_dim,
    )
    vla.model.vision_backbone = new_vision_backbone

    # Load vision backbone checkpoin
    checkpoint_path = find_checkpoint_file(cfg, cfg.pretrained_checkpoint, "vision_backbone")
    state_dict = torch.load(checkpoint_path, weights_only=True)
    vla.model.vision_backbone.load_state_dict(state_dict)

    # Use the model component instead of wrapper and convert to bfloat16
    vla = vla.model
    vla.vision_backbone = vla.vision_backbone.to(torch.bfloat16)

    return vla


def _load_dataset_stats(vla: torch.nn.Module, checkpoint_path: str) -> None:
    """
    Load dataset statistics used during training for action normalization.

    Args:
        vla: The VLA model
        checkpoint_path: Path to the checkpoint directory
    """
    if model_is_on_hf_hub(checkpoint_path):
        # Download dataset stats directly from HF Hub
        dataset_statistics_path = hf_hub_download(
            repo_id=checkpoint_path,
            filename="dataset_statistics.json",
        )
    else:
        dataset_statistics_path = os.path.join(checkpoint_path, "dataset_statistics.json")
    if os.path.isfile(dataset_statistics_path):
        with open(dataset_statistics_path, "r") as f:
            norm_stats = json.load(f)
        vla.norm_stats = norm_stats
    else:
        print(
            "WARNING: No local dataset_statistics.json file found for current checkpoint.\n"
            "You can ignore this if you are loading the base VLA (i.e. not fine-tuned) checkpoint."
            "Otherwise, you may run into errors when trying to call `predict_action()` due to an absent `unnorm_key`."
        )


def get_processor(cfg: Any) -> AutoProcessor:
    """
    Get the VLA model's Hugging Face processor.

    Args:
        cfg: Configuration object with model parameters

    Returns:
        AutoProcessor: The model's processor
    """
    return AutoProcessor.from_pretrained(cfg.pretrained_checkpoint, trust_remote_code=True)


def get_proprio_projector(cfg: Any, llm_dim: int, proprio_dim: int) -> ProprioProjector:
    """
    Get proprioception projector for the VLA model.

    Args:
        cfg: Configuration object with model parameters
        llm_dim: Dimension of the language model
        proprio_dim: Dimension of proprioception data

    Returns:
        ProprioProjector: The initialized proprio projector
    """
    # Initialize projector and move to device
    proprio_projector = ProprioProjector(
        llm_dim=llm_dim,
        proprio_dim=proprio_dim,
    ).to(DEVICE)
    proprio_projector = proprio_projector.to(torch.bfloat16).to(DEVICE)
    proprio_projector.eval()

    # Find and load checkpoint (may be on Hugging Face Hub or stored locally)
    if model_is_on_hf_hub(cfg.pretrained_checkpoint):
        model_path_to_proprio_projector_name = {
            "moojink/openvla-7b-oft-finetuned-libero-spatial": "proprio_projector--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-object": "proprio_projector--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-goal": "proprio_projector--50000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-10": "proprio_projector--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10": "proprio_projector--300000_checkpoint.pt",
        }
        if cfg.pretrained_checkpoint not in model_path_to_proprio_projector_name.keys():
            raise ValueError("Unsupported HF Hub pretrained checkpoint found!")
        # Download proprio projector directly from HF Hub
        proprio_projector_path = hf_hub_download(
            repo_id=cfg.pretrained_checkpoint, filename=model_path_to_proprio_projector_name[cfg.pretrained_checkpoint]
        )
        state_dict = load_component_state_dict(proprio_projector_path)
        proprio_projector.load_state_dict(state_dict)
    else:
        checkpoint_path = find_checkpoint_file(cfg, cfg.pretrained_checkpoint, "proprio_projector")
        state_dict = load_component_state_dict(checkpoint_path)
        proprio_projector.load_state_dict(state_dict)

    return proprio_projector


def get_noisy_action_projector(cfg: Any, llm_dim: int) -> NoisyActionProjector:
    """
    Get noisy action projector for diffusion-based action prediction.

    Args:
        cfg: Configuration object with model parameters
        llm_dim: Dimension of the language model

    Returns:
        NoisyActionProjector: The initialized noisy action projector
    """
    # Initialize projector and move to device
    noisy_action_projector = NoisyActionProjector(
        llm_dim=llm_dim,
    ).to(DEVICE)
    noisy_action_projector = noisy_action_projector.to(torch.bfloat16).to(DEVICE)
    noisy_action_projector.eval()

    # Find and load checkpoint
    checkpoint_path = find_checkpoint_file(cfg, cfg.pretrained_checkpoint, "noisy_action_projector")
    state_dict = load_component_state_dict(checkpoint_path)
    noisy_action_projector.load_state_dict(state_dict)

    return noisy_action_projector


def get_action_head(cfg: Any, llm_dim: int) -> Union[L1RegressionActionHead, DiffusionActionHead]:
    """
    Get action head for continuous value prediction.

    Args:
        cfg: Configuration object with model parameters
        llm_dim: Dimension of the language model

    Returns:
        Union[L1RegressionActionHead, DiffusionActionHead]: The initialized action head

    Raises:
        AssertionError: If both L1 regression and diffusion are specified
    """
    assert not (cfg.use_l1_regression and cfg.use_diffusion), "Cannot use both L1 regression and diffusion action head!"

    # Initialize appropriate action head based on configuration
    if cfg.use_l1_regression:
        action_head = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=ACTION_DIM)
    elif cfg.use_diffusion:
        action_head = DiffusionActionHead(
            input_dim=llm_dim, hidden_dim=llm_dim, action_dim=ACTION_DIM, num_diffusion_steps_train=cfg.num_diffusion_steps_train
        )
        # Set number of diffusion steps for inference
        action_head.noise_scheduler.set_timesteps(cfg.num_diffusion_steps_inference)
    else:
        raise ValueError("Either use_l1_regression or use_diffusion must be True")

    action_head = action_head.to(torch.bfloat16).to(DEVICE)
    action_head.eval()

    # Find and load checkpoint (may be on Hugging Face Hub or stored locally)
    if model_is_on_hf_hub(cfg.pretrained_checkpoint):
        model_path_to_action_head_name = {
            "moojink/openvla-7b-oft-finetuned-libero-spatial": "action_head--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-object": "action_head--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-goal": "action_head--50000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-10": "action_head--150000_checkpoint.pt",
            "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10": "action_head--300000_checkpoint.pt",
        }
        if cfg.pretrained_checkpoint not in model_path_to_action_head_name.keys():
            raise ValueError("Unsupported HF Hub pretrained checkpoint found!")
        # Download proprio projector directly from HF Hub
        action_head_path = hf_hub_download(
            repo_id=cfg.pretrained_checkpoint, filename=model_path_to_action_head_name[cfg.pretrained_checkpoint]
        )
        state_dict = load_component_state_dict(action_head_path)
        action_head.load_state_dict(state_dict)
    else:
        checkpoint_path = find_checkpoint_file(cfg, cfg.pretrained_checkpoint, "action_head")
        state_dict = load_component_state_dict(checkpoint_path)
        action_head.load_state_dict(state_dict)

    return action_head


def resize_image_for_policy(img: np.ndarray, resize_size: Union[int, Tuple[int, int]]) -> np.ndarray:
    """
    Resize an image to match the policy's expected input size.

    Uses the same resizing scheme as in the training data pipeline for distribution matching.

    Args:
        img: Numpy array containing the image
        resize_size: Target size as int (square) or (height, width) tuple

    Returns:
        np.ndarray: The resized image
    """
    assert isinstance(resize_size, int) or isinstance(resize_size, tuple)
    if isinstance(resize_size, int):
        resize_size = (resize_size, resize_size)

    # Resize using the same pipeline as in RLDS dataset builder
    img = tf.image.encode_jpeg(img)  # Encode as JPEG
    img = tf.io.decode_image(img, expand_animations=False, dtype=tf.uint8)  # Decode back
    img = tf.image.resize(img, resize_size, method="lanczos3", antialias=True)
    img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)

    return img.numpy()


def crop_and_resize(image: tf.Tensor, crop_scale: float, batch_size: int) -> tf.Tensor:
    """
    Center-crop an image and resize it back to original dimensions.

    Uses the same logic as in the training data pipeline for distribution matching.

    Args:
        image: TF Tensor of shape (batch_size, H, W, C) or (H, W, C) with values in [0,1]
        crop_scale: Area of center crop relative to original image
        batch_size: Batch size

    Returns:
        tf.Tensor: The cropped and resized image
    """
    # Handle 3D inputs by adding batch dimension if needed
    assert image.shape.ndims in (3, 4), "Image must be 3D or 4D tensor"
    expanded_dims = False
    if image.shape.ndims == 3:
        image = tf.expand_dims(image, axis=0)
        expanded_dims = True

    # Calculate crop dimensions (note: we use sqrt(crop_scale) for h/w)
    new_heights = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))
    new_widths = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))

    # Create bounding box for the crop
    height_offsets = (1 - new_heights) / 2
    width_offsets = (1 - new_widths) / 2
    bounding_boxes = tf.stack(
        [
            height_offsets,
            width_offsets,
            height_offsets + new_heights,
            width_offsets + new_widths,
        ],
        axis=1,
    )

    # Apply crop and resize
    image = tf.image.crop_and_resize(
        image, bounding_boxes, tf.range(batch_size), (OPENVLA_IMAGE_SIZE, OPENVLA_IMAGE_SIZE)
    )

    # Remove batch dimension if it was added
    if expanded_dims:
        image = image[0]

    return image


def center_crop_image(image: Union[np.ndarray, Image.Image]) -> Image.Image:
    """
    Center crop an image to match training data distribution.

    Args:
        image: Input image (PIL or numpy array)

    Returns:
        Image.Image: Cropped PIL Image
    """
    batch_size = 1
    crop_scale = 0.9

    # Convert to TF Tensor if needed
    if not isinstance(image, tf.Tensor):
        image = tf.convert_to_tensor(np.array(image))

    orig_dtype = image.dtype

    # Convert to float32 in range [0,1]
    image = tf.image.convert_image_dtype(image, tf.float32)

    # Apply center crop and resize
    image = crop_and_resize(image, crop_scale, batch_size)

    # Convert back to original data type
    image = tf.clip_by_value(image, 0, 1)
    image = tf.image.convert_image_dtype(image, orig_dtype, saturate=True)

    # Convert to PIL Image
    return Image.fromarray(image.numpy()).convert("RGB")


def check_image_format(image: Any) -> None:
    """
    Validate input image format.

    Args:
        image: Image to check

    Raises:
        AssertionError: If image format is invalid
    """
    is_numpy_array = isinstance(image, np.ndarray)
    has_correct_shape = len(image.shape) == 3 and image.shape[-1] == 3
    has_correct_dtype = image.dtype == np.uint8

    assert is_numpy_array and has_correct_shape and has_correct_dtype, (
        "Incorrect image format detected! Make sure that the input image is a "
        "numpy array with shape (H, W, 3) and dtype np.uint8!"
    )


def normalize_proprio(proprio: np.ndarray, norm_stats: Dict[str, Any]) -> np.ndarray:
    """
    Normalize proprioception data to match training distribution.

    Args:
        proprio: Raw proprioception data
        norm_stats: Normalization statistics

    Returns:
        np.ndarray: Normalized proprioception data
    """
    if ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS:
        mask = norm_stats.get("mask", np.ones_like(norm_stats["min"], dtype=bool))
        proprio_high, proprio_low = np.array(norm_stats["max"]), np.array(norm_stats["min"])
    elif ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99:
        mask = norm_stats.get("mask", np.ones_like(norm_stats["q01"], dtype=bool))
        proprio_high, proprio_low = np.array(norm_stats["q99"]), np.array(norm_stats["q01"])
    else:
        raise ValueError("Unsupported action/proprio normalization type detected!")

    normalized_proprio = np.clip(
        np.where(
            mask,
            2 * (proprio - proprio_low) / (proprio_high - proprio_low + 1e-8) - 1,
            proprio,
        ),
        a_min=-1.0,
        a_max=1.0,
    )

    return normalized_proprio


def prepare_images_for_vla(images: List[np.ndarray], cfg: Any) -> List[Image.Image]:
    """
    Prepare images for VLA input by resizing and cropping as needed.

    Args:
        images: List of input images as numpy arrays
        cfg: Configuration object with parameters

    Returns:
        List[Image.Image]: Processed images ready for the model
    """
    processed_images = []

    for image in images:
        # Validate format
        check_image_format(image)

        # Resize if needed
        if image.shape != (OPENVLA_IMAGE_SIZE, OPENVLA_IMAGE_SIZE, 3):
            image = resize_image_for_policy(image, OPENVLA_IMAGE_SIZE)

        # Convert to PIL image
        pil_image = Image.fromarray(image).convert("RGB")

        # Apply center crop if configured
        if cfg.center_crop:
            pil_image = center_crop_image(pil_image)

        processed_images.append(pil_image)

    return processed_images


def get_vla_action(
    cfg: Any,
    vla: torch.nn.Module,
    processor: Any,
    obs: Dict[str, Any],
    task_label: str,
    action_head: Optional[torch.nn.Module] = None,
    proprio_projector: Optional[torch.nn.Module] = None,
    noisy_action_projector: Optional[torch.nn.Module] = None,
    use_film: bool = False,
    tor_adapter: Optional[torch.nn.Module] = None,
    midi_pipeline: Optional[Any] = None,
    use_midi_downstream: bool = False,
    # tor_cross_attn: Optional[torch.nn.Module] = None,
) -> List[np.ndarray]:
    """
    Generate action predictions with the VLA policy.

    Args:
        cfg: Configuration object with parameters
        vla: The VLA model
        processor: Model processor for inputs
        obs: Observation dictionary
        task_label: Text description of the task
        action_head: Optional action head for continuous actions
        proprio_projector: Optional proprioception projector
        noisy_action_projector: Optional noisy action projector for diffusion
        use_film: Whether to use FiLM

    Returns:
        List[np.ndarray]: Predicted actions
    """
    with torch.inference_mode():

        # Collect all input images
        all_images = [obs["full_image"]]
        if cfg.num_images_in_input > 1:
            wrist_images = [obs[k] for k in obs.keys() if "wrist" in k and "_raw" not in k]
            all_images.extend(wrist_images)

        tor_embeds = None
        if getattr(cfg, "use_midi", False) and tor_adapter is not None and midi_pipeline is not None:
            if "full_image_raw" in obs:
                img_primary = obs["full_image_raw"]
                img_wrist = obs.get("wrist_image_raw")
            else:
                img_primary = obs["full_image"]
                img_wrist = obs.get("wrist_image")
            pil_images = [img_primary]
            if cfg.num_images_in_input > 1 and img_wrist is not None:
                 pil_images.append(img_wrist)
            tor_embeds_raw = midi_pipeline.get_tor_embeds(pil_images, task_label)

            # 3. Run Adapter
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tor_embeds = tor_adapter(tor_embeds_raw) #[1,20,4096]

        # Process images
        all_images = prepare_images_for_vla(all_images, cfg)

        # Extract primary image and additional images
        primary_image = all_images.pop(0)

        # Build VLA prompt
        prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"

        # Process primary image
        inputs = processor(prompt, primary_image).to(DEVICE, dtype=torch.bfloat16)
                
        # Process additional wrist images if any
        if all_images:
            all_wrist_inputs = [
                processor(prompt, image_wrist).to(DEVICE, dtype=torch.bfloat16) for image_wrist in all_images
            ]
            # Concatenate all images
            primary_pixel_values = inputs["pixel_values"]
            all_wrist_pixel_values = [wrist_inputs["pixel_values"] for wrist_inputs in all_wrist_inputs]
            inputs["pixel_values"] = torch.cat([primary_pixel_values] + all_wrist_pixel_values, dim=1)

        # Process proprioception data if used
        proprio = None
        if cfg.use_proprio:
            proprio = obs["state"]
            proprio_norm_stats = vla.norm_stats[cfg.unnorm_key]["proprio"]
            obs["state"] = normalize_proprio(proprio, proprio_norm_stats)
            proprio = obs["state"]

        # Generate action
        if action_head is None:
            # Standard VLA output (single-image inputs, discrete actions)
            action, _ = vla.predict_action(**inputs, unnorm_key=cfg.unnorm_key, do_sample=False, tor_embeds=tor_embeds, tor_cross_attn=tor_cross_attn)
        else:
            # Custom action head for continuous actions
            action, _ = vla.predict_action(
                **inputs,
                unnorm_key=cfg.unnorm_key,
                do_sample=False,
                proprio=proprio,
                proprio_projector=proprio_projector,
                noisy_action_projector=noisy_action_projector,
                action_head=action_head,
                use_film=use_film,
                tor_embeds=tor_embeds,
                use_midi_downstream=use_midi_downstream,
                # tor_cross_attn=tor_cross_attn
            )

    # Return action chunk as list of actions
    return [action[i] for i in range(len(action))]


def get_action_from_server(
    observation: Dict[str, Any], server_endpoint: str = "http://0.0.0.0:8777/act"
) -> Dict[str, Any]:
    """
    Get VLA action from remote inference server.

    Args:
        observation: Observation data to send to server
        server_endpoint: URL of the inference server

    Returns:
        Dict[str, Any]: Action response from server
    """
    response = requests.post(
        server_endpoint,
        json=observation,
    )
    return response.json()
