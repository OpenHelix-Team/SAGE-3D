import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image
from io import BytesIO
from tqdm import tqdm

# --- Import Dependencies ---
# Adjust paths if your environment setup requires explicit inserts
# sys.path.insert(0, os.getcwd())

from transformers import AutoTokenizer, CLIPProcessor, CLIPVisionModel, SiglipProcessor, SiglipVisionModel
from ssr.models.midi import MIDIInference
from ssr.utils.prompt import SSRSpecialToken, insert_tor
from depth_pro.depth_pro import create_model_and_transforms
from depth_pro.depth_pro import load_pil as dp_load_pil

# --- Constants (From your provided file) ---
CLIP_PATH = "./clip-vit-large-patch14"
SIGLIP_PATH = "./siglip-so400m-patch14-384"
DEPTH_PRO_PATH = "./depth_pro.pt"
MAMBA_PATH = "./mamba-130m-hf"
MIDI_PATH = "./SSR-MIDI-7B"

# --- Helper Classes ---

class VisualEmbedAligner(nn.Module):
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

class MidiInferenceWrapper:
    """Singleton wrapper to load models once and keep them on GPU."""
    def __init__(self, device_id=0):
        self.device = f"cuda:{device_id}"
        print(f"Loading MIDI models on {self.device}...")

        # 1. Load Visual Encoders
        self.clip_processor = CLIPProcessor.from_pretrained(CLIP_PATH)
        self.clip_model = CLIPVisionModel.from_pretrained(CLIP_PATH).to(self.device).eval()
        
        self.siglip_processor = SiglipProcessor.from_pretrained(SIGLIP_PATH)
        self.siglip_model = SiglipVisionModel.from_pretrained(SIGLIP_PATH).to(self.device).eval()

        self.depthpro, self.depth_transform = create_model_and_transforms(checkpoint_uri=DEPTH_PRO_PATH)
        self.depthpro = self.depthpro.to(self.device).eval()

        # 2. Load Mamba & MIDI
        self.mamba_tokenizer = AutoTokenizer.from_pretrained(MAMBA_PATH)
        self.mamba_tokenizer.add_tokens(SSRSpecialToken.TOR_TOKEN, special_tokens=True)
        self.tor_token_id = self.mamba_tokenizer._tokenizer.token_to_id(SSRSpecialToken.TOR_TOKEN)

        self.midi = MIDIInference.from_pretrained(MIDI_PATH, device_map=self.device).eval()
        
        # 3. Aligner
        self.embed_aligner = VisualEmbedAligner(target_side=16).to(self.device).eval()

    def get_depth(self, pil_image):
        # DepthPro preprocessing
        img_processed, _, f_px = dp_load_pil(pil_image)
        img_input = self.depth_transform(img_processed).to(self.device)
        prediction = self.depthpro.infer(img_input, f_px=f_px)
        depth = prediction["depth"]
        d_min = depth.min()
        d_max = depth.max()
        depth_norm = (depth - d_min) / (d_max - d_min + 1e-6)
        
        # [H, W] -> [H, W, 3] (uint8 style approximation for siglip)
        depth_stack = depth_norm.unsqueeze(-1).repeat(1, 1, 3)
        depth_stack = (depth_stack * 255).byte().cpu().numpy()
        return depth_stack

    def get_embeddings(self, pil_image, depth_np):
        # Prepare Batch
        # CLIP
        clip_inputs = self.clip_processor(images=pil_image, return_tensors="pt").to(self.device)
        image_embeds = self.clip_model(**clip_inputs).last_hidden_state # [1, Seq, Dim]

        # SigLIP
        siglip_inputs = self.siglip_processor(images=depth_np, return_tensors="pt").to(self.device)
        depth_embeds = self.siglip_model(**siglip_inputs).last_hidden_state # [1, Seq, Dim]

        return image_embeds, depth_embeds

    @torch.no_grad()
    def process_frame(self, pil_image, instruction):
        """Processes a single frame and returns the 3584-dim TOR embedding."""
        
        # 1. Visual Feature Extraction
        depth_np = self.get_depth(pil_image)
        img_emb, depth_emb = self.get_embeddings(pil_image, depth_np)
        
        # Add 'N' dimension for aligner: [B=1, Seq, Dim] -> [B=1, N=1, Seq, Dim]
        img_emb = img_emb.unsqueeze(1)
        depth_emb = depth_emb.unsqueeze(1)

        # 2. Alignment
        img_emb_aligned, depth_emb_aligned = self.embed_aligner(img_emb, depth_emb)

        # 3. Text Processing
        text_with_tor = insert_tor(instruction, 10)
        mamba_inputs = self.mamba_tokenizer(text_with_tor, return_tensors="pt", add_special_tokens=False)
        input_ids = mamba_inputs["input_ids"].to(self.device)
        attn_mask = mamba_inputs["attention_mask"].to(self.device)
        input_ids = input_ids.repeat_interleave(N, dim=0)
        attn_mask = attn_mask.repeat_interleave(N, dim=0)
        # 4. Flatten Visuals & Cat Masks
        B, N, N_seq, D = img_emb_aligned.shape
        img_flat = img_emb_aligned.view(B, -1, D)   # [1, 1*Seq, D]
        depth_flat = depth_emb_aligned.view(B, -1, D)

        vis_len = img_flat.shape[1] + depth_flat.shape[1]
        new_attn = torch.ones((B, vis_len), device=self.device, dtype=attn_mask.dtype)
        full_attn_mask = torch.cat([new_attn, attn_mask], dim=1)

        # 5. Inference
        tor_embeds = self.midi(
            mamba_input_ids=input_ids,
            mamba_attention_mask=full_attn_mask,
            image_embeds=img_flat,
            depth_embeds=depth_flat,
            tor_token_id=self.tor_token_id
        )
        
        # Output: [1, Seq_Len_of_Text, 3584] -> We usually want the vector corresponding to <tor> or similar
        # Based on your previous code, you want the whole sequence or specific token.
        # Returning [Seq, Dim] on CPU
        return tor_embeds.cpu()

def traj_to_numpy(traj):
    """Deep convert TF tensors to Numpy."""
    return tf.nest.map_structure(lambda x: x.numpy() if tf.is_tensor(x) else x, traj)

def process_single_trajectory(traj, midi_model, output_root):
    """
    Processes one trajectory dictionary and saves .pt files.
    Structure: output_root/dataset_name/traj_{episode_idx}/{k}.pt
    """
    # 1. Extract Metadata
    dataset_name = traj["dataset_name"][0]
    if isinstance(dataset_name, bytes):
        dataset_name = dataset_name.decode("utf-8")
        
    # Robust Episode ID Extraction (as discussed previously)
    if "episode_idx" in traj:
        episode_idx = traj["episode_idx"][0]
    elif "_traj_index" in traj:
        episode_idx = traj["_traj_index"][0]
    else:
        # Fallback
        episode_idx = 0
        if "traj_metadata" in traj and "episode_metadata" in traj["traj_metadata"]:
             episode_idx = traj["traj_metadata"]["episode_metadata"]["episode_id"][0]

    # 2. Setup Directory
    traj_dir = os.path.join(output_root, dataset_name, f"traj_{episode_idx}")
    if os.path.exists(traj_dir):
        print(f"Skipping existing: {traj_dir}")
        return
    os.makedirs(traj_dir, exist_ok=True)

    # 3. Extract Instruction
    instruction = traj["task"]["language_instruction"][0]
    if isinstance(instruction, bytes):
        instruction = instruction.decode("utf-8")
    
    # 4. Iterate Frames
    images = traj["observation"]["image_primary"]
    for k in range(len(images)):
        img_data = images[k]
        
        # Convert to PIL
        if isinstance(img_data, (bytes, bytearray)):
            image = Image.open(BytesIO(img_data)).convert("RGB")
        else:
            # Assuming numpy array
            image = Image.fromarray(img_data).convert("RGB")
        
        # Inference
        try:
            tor_embeds = midi_model.process_frame(image, instruction)
            
            # Save: output_root/dataset_name/traj_episode_idx/k.pt
            save_path = os.path.join(traj_dir, f"{k}.pt")
            torch.save(tor_embeds.clone(), save_path)
        except Exception as e:
            print(f"Error frame {k} in ep {episode_idx}: {e}")
            # Create a dummy zero file to prevent pipeline crash later? 
            # Or just continue and let the reader handle missing files.
            continue


def midi_save(dataset, output_root="./tmp"):
    """
    Main entry point called by get_save_midi.py.
    """
    print("Loading dataset into memory (as numpy list)...")
    # This matches your 'motion_save' logic: read all first
    traj_list = [traj_to_numpy(traj) for traj in tqdm(dataset.as_numpy_iterator(), desc="Reading TFDS")]
    
    print(f"Initializing MIDI Model (Single Process)...")
    # Initialize ONCE. Do NOT use ProcessPoolExecutor (it will duplicate GPU memory usage and crash).
    midi_model = MidiInferenceWrapper(device_id=0)

    print(f"Processing {len(traj_list)} trajectories...")
    for traj in tqdm(traj_list, desc="Processing Trajectories"):
        
        dataset_name = traj["dataset_name"][0]
        if isinstance(dataset_name, bytes):
            dataset_name = dataset_name.decode("utf-8")
            
        if "episode_idx" in traj:
            episode_idx = traj["episode_idx"][0]
        elif "_traj_index" in traj:
            episode_idx = traj["_traj_index"][0]
        else:
            try:
                episode_idx = traj["traj_metadata"]["episode_metadata"]["episode_id"][0]
            except:
                episode_idx = 0 

        traj_dir = os.path.join(output_root, dataset_name, f"traj_{episode_idx}")
        if os.path.exists(traj_dir):
            print(f"Skipping existing: {traj_dir}")
            continue 
        os.makedirs(traj_dir, exist_ok=True)

        instruction = traj["task"]["language_instruction"][0]
        if isinstance(instruction, bytes):
            instruction = instruction.decode("utf-8")
        images = traj["observation"]["image_primary"]
        
        for k in range(len(images)):
            img_data = images[k]
            
            if isinstance(img_data, (bytes, bytearray)):
                image = Image.open(BytesIO(img_data)).convert("RGB")
            else:
                image = Image.fromarray(img_data).convert("RGB")
            
            try:
                tor_embeds = midi_model.process_frame(image, instruction)
                
                save_path = os.path.join(traj_dir, f"{k}.pt")
                torch.save(tor_embeds.clone(), save_path)
                
            except Exception as e:
                print(f"Error frame {k} in ep {episode_idx}: {e}")
                continue