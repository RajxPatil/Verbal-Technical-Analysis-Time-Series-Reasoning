
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ConditionalWindowDataset(Dataset):
    def __init__(self, npz_path: str | Path):
        data = np.load(npz_path, allow_pickle=True)
        self.X = data["X"].astype(np.float32)
        self.y = data["y"].astype(np.float32)
        self.C = data["C"].astype(np.float32)
        self.has_reasoning = data["has_reasoning"].astype(np.int64)
        self.meta = json.loads(str(data["meta"]))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),
            torch.from_numpy(self.C[idx]),
            torch.from_numpy(self.y[idx]),
            torch.tensor(self.has_reasoning[idx], dtype=torch.long),
        )
