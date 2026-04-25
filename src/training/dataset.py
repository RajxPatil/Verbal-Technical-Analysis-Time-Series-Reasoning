from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    def __init__(self, npz_path: str | Path):
        loaded = np.load(npz_path, allow_pickle=True)
        self.X = loaded["X"].astype(np.float32)
        self.y = loaded["y"].astype(np.float32)
        self.meta = json.loads(str(loaded["meta"]))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])
