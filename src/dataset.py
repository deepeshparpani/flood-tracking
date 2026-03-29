import os
import glob
import rasterio
import torch
from torch.utils.data import Dataset
import numpy as np

class UrbanFloodsDataset(Dataset):
    def __init__(self, base_dir, split="train"):
        self.sar_dir = os.path.join(base_dir, "03_FU", "SAR")
        self.gt_dir = os.path.join(base_dir, "03_FU", "GT")
        self.pop_dir = os.path.join(base_dir, "03_FU", "POP")
        
        # Find all SAR chips that successfully generated a POP chip
        all_sar_files = glob.glob(os.path.join(self.sar_dir, "*_SAR.tif"))
        self.sar_files = [f for f in all_sar_files if os.path.exists(f.replace("SAR", "POP"))]
        
        # Simple 80/20 train/val split for our testing
        split_idx = int(len(self.sar_files) * 0.8)
        if split == "train":
            self.sar_files = self.sar_files[:split_idx]
        else:
            self.sar_files = self.sar_files[split_idx:]

    def __len__(self):
        return len(self.sar_files)

    def __getitem__(self, idx):
        sar_path = self.sar_files[idx]
        # Replace the folder and suffix to match TUM's naming conventions
        gt_path = sar_path.replace("SAR", "GT")
        pop_path = sar_path.replace("SAR", "POP")

        # Load input features
        with rasterio.open(sar_path) as src:
            sar_data = src.read()  # Shape: (Channels, Height, Width)
            
        # Load ground truth mask
        with rasterio.open(gt_path) as src:
            gt_data = src.read(1)  # Shape: (Height, Width)
            
        # Load population weights
        with rasterio.open(pop_path) as src:
            pop_data = src.read(1) # Shape: (Height, Width)

        # Convert everything to PyTorch tensors
        features = torch.tensor(sar_data, dtype=torch.float32)
        # Binarize GT just in case it's stored as 255 instead of 1
        padding = torch.zeros((2, features.shape[1], features.shape[2]), dtype=torch.float32)
        # Concatenate the zeros onto the existing 8 channels
        features = torch.cat((features, padding), dim=0)
        targets = torch.tensor(gt_data > 0, dtype=torch.long)
        pop_weights = torch.tensor(pop_data, dtype=torch.float32)

        return {"features": features, "mask": targets, "pop_weight": pop_weights}