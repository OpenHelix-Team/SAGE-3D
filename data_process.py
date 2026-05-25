import torch
import numpy as np
from pathlib import Path

pt_root = Path("./midi_embeddings_output")
out_root = Path("./midi_embeddings_npy_bin")

for pt_path in pt_root.rglob("episode_*.pt"):
    print(pt_path)
    obj = torch.load(pt_path, map_location="cpu")
    print(obj.size())

    embeds = obj.detach().cpu().float()
    arr = embeds.numpy()
    if arr.ndim == 2:
        arr = arr.reshape(arr.shape[0], 2, 10, 3584)

    out_path = out_root / pt_path.relative_to(pt_root)
    out_path = out_path.with_suffix(".bin")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out_path)
