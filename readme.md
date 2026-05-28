# Run SAGE-3D on LIBERO (Simulation)

> This example demonstrates how to run on the **LIBERO** simulation benchmark.`<br/>`
> We choose **OpenVLA-OFT** as base model for this simulation.

⭐ Please select this dir here `SAGE-3D/` as **root dir** for the following steps.

## 1. Environment Setup

```bash
# Create and activate conda environment
conda create -n sage3d python=3.10.16 -y
conda activate sage3d

# Install PyTorch
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0


# Clone SAGE-3D repo and pip install to download dependencies
git clone https://github.com/OpenHelix-Team/SAGE-3D.git
cd SAGE-3D
pip install -e .

# Install Flash Attention 2 for training (https://github.com/Dao-AILab/flash-attention)
#   =>> If you run into difficulty, try `pip cache remove flash_attn` first
pip install packaging ninja
ninja --version; echo $?  # Verify Ninja --> should return exit code "0"
pip install "flash-attn==2.5.5" --no-build-isolation
```

- If you are uncertain about the version of a dependency, please refer to our [**complete envs list**](envs_list.txt).

## 2. Data Preparation

*LIBERO
First, clone and install the [LIBERO repo](https://github.com/Lifelong-Robot-Learning/LIBERO) and required packages:

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
pip install -e LIBERO
pip install -r experiments/robot/libero/libero_requirements.txt
```

(Optional, if you plan to launch training) Then, to download the [LIBERO datasets](https://huggingface.co/datasets/openvla/modified_libero_rlds) that we used in our fine-tuning experiments, run the command below or download them manually. This will download the LIBERO-Spatial, LIBERO-Object, LIBERO-Goal, and LIBERO-10 datasets in RLDS data format (~10 GB total). You can use these to fine-tune SAGE-3D or train other methods like OpenVLA. Note that these are the same datasets used in the original OpenVLA project. If needed, see details on how to download the original non-RLDS datasets [here](https://github.com/openvla/openvla?tab=readme-ov-file#libero-setup).

```bash
git clone git@hf.co:datasets/openvla/modified_libero_rlds ./data/libero  # or download manually
```

Finally, the directory structure will be as below:

```
SAGE-3D
    ├── data
    ·   ├── libero
        │   ├── libero_10_no_noops
        │   │   └── 1.0.0  (It contains some json files and 32 tfrecord files)
        │   ├── libero_goal_no_noops
        │   │   └── 1.0.0  (It contains some json files and 16 tfrecord files)
        │   ├── libero_object_no_noops
        │   │   └── 1.0.0  (It contains some json files and 32 tfrecord files)
        │   ├── libero_spatial_no_noops
        │   │   └── 1.0.0  (It contains some json files and 16 tfrecord files)
        │
        └── other benchmarks ...
```

*CALVIN
For the CALVIN ABC→D dataset, we use the rlds version from [calvin_abc_rlds](https://huggingface.co/datasets/zhouhongyi/calvin_abc_rlds).

```bash
git clone --recurse-submodules https://github.com/mees/calvin.git
$ export CALVIN_ROOT=$(pwd)/calvin
$ cd $CALVIN_ROOT
$ sh install.sh
```

## 3. Obtaining tor_embeds

Before running `get_midi_episode.py`, you need to download the following 5 models/weights to the corresponding paths in the repository root directory (consistent with the constants in `get_midi_episode.py`):

### 1) Downloading

- `CLIP_PATH = ./clip-vit-large-patch14` ([openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14))
- `SIGLIP_PATH = ./siglip-so400m-patch14-384` ([google/siglip-so400m-patch14-384](https://huggingface.co/google/siglip-so400m-patch14-384))
- `DEPTH_PRO_PATH = ./depth_pro.pt`
- `MAMBA_PATH = ./mamba-130m-hf` ([state-spaces/mamba-130m-hf](https://huggingface.co/state-spaces/mamba-130m-hf))
- `MIDI_PATH = ./SSR-MIDI-7B` ([yliu-cs/SSR-MIDI-7B](https://huggingface.co/yliu-cs/SSR-MIDI-7B/tree/main))

For `depth_pro.pt`: Please download the corresponding checkpoint file from the official DepthPro release channel and place it in the repository root directory, naming it `depth_pro.pt`.

### 2) Extracting tor_embeds

```bash
python get_midi_episode.py \
  --data_root_dir ./data/libero \
  --dataset_name libero_10_no_noops \
  --output_dir ./midi_embeddings_output/libero_10_no_noops
```

Finally, the directory structure will be as below:

```
SAGE-3D
  └── midi_embeddings_output/
    ├── libero_spatial_no_noops/ (It contains 432 .pt files)
    │   ├── episode_0.pt
    │   ├── episode_1.pt
    │   └── ...
    ├── libero_object_no_noops/ (It contains 454 .pt files)
    │   ├── episode_0.pt
    │   └── ...
    ├── libero_goal_no_noops/ (It contains 428 .pt files)
    │   ├── episode_0.pt
    │   └── ...
    └── libero_10_no_noops/ (It contains 379 .pt files)
      ├── episode_0.pt
      └── ...
```

If you want to convert `.pt` to `.bin`:

```bash
python data_process.py
```

## 4. Training

First, be sure you have downloaded the LIBERO datasets, as mentioned in the [Data Preparation Section](#data-preparation): `libero_spatial_no_noops`, `libero_object_no_noops`, `libero_goal_no_noops`, `libero_10_no_noops`. (`"_no_noops"` stands for no no-op actions, i.e., training samples with near-zero actions are filtered out).

Then, download the [OpenVLA](https://huggingface.co/openvla/openvla-7b/tree/main) and place them in the `./ckpts/` folder. The directory structure is as below:

```
SAGE-3D
    ├── ckpts
    ·   ├── openvla-7b
        │   ├── added_tokens.json
        │   ├── model-00001-of-00003.safetensors
        │   └── ...
        ·
```

The command below launches fine-tuning on LIBERO-Spatial with the hyperparameters that we used in our paper. Here, batch size 8 , GPU will require ~74 GB VRAM, and batch size 1 per GPU will require ~30 GB VRAM.

```bash
torchrun --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py \
  --vla_path ckpts/openvla-7b \
  --data_root_dir data/libero/ \
  --dataset_name $task_suite_name \
  --run_root_dir ckpts \
  --use_l1_regression True \
  --grad_accumulation_steps 1 \
  --use_midi True \
  --use_midi_downstream True \
  --use_diffusion False \
  --use_film False \
  --num_images_in_input 2 \
  --use_proprio True \
  --batch_size 8 \
  --learning_rate 5e-4 \
  --max_steps $MAX_STEPS \
  --save_freq 12684 \
  --save_latest_checkpoint_only False \
  --merge_lora_during_training False \
  --image_aug True \
  --lora_rank 32 \
  --wandb_entity "your_wandb_entity" \
  --wandb_project "your_wandb_project" \
  --scheduler CosineAnnealingLR \
  --lr_warmup_steps 500 \
  --withlongtail False \
```

Please be sure to test your policy with the same device/GPU used to train it! Otherwise, performance may drop substantially. You may be able to avoid the performance drop if you merge the LoRA weights into the base model on the downstream device used for testing (e.g., if you train on H100 and then merge on A100 before testing on A100). You can see our script [vla-scripts/merge_lora_weights_and_save.py](vla-scripts/merge_lora_weights_and_save.py) for merging the LoRA adapter into the base model offline. It's okay if you already merged LoRA weights into the base OpenVLA model during fine-tuning; you can always redownload the base model and merge again as long as you still have the LoRA adapter (`merge_lora_weights_and_save.py` will handle this for you).

## 5. Inference

```bash
# Launch LIBERO-Spatial evals
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint $CKPT_PATH \
  --task_suite_name libero_10 \
  --use_midi_downstream True \
  --use_midi True \
  
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint $CKPT_PATH \
  --task_suite_name libero_10 \
  --use_midi_downstream True \
  --use_midi True \
```
