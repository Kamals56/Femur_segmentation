from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os
import torch

xray_folder = "/home/kamal/machine_vision/projects/bone_segmentation/data/xrays"
mask_folder = "/home/kamal/machine_vision/projects/bone_segmentation/data/masks"

def read_xray(filename):
    # Build full path
    path = os.path.join(xray_folder, os.path.basename(filename))
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"X-ray file not found: {path}")
    
    xray = cv2.imread(path, cv2.IMREAD_GRAYSCALE) # H, W
    if xray is None:
        raise ValueError(f"Failed to read X-ray image: {path}")
    
    xray = xray.astype('float32') / 255.0  # Normalize
    xray = torch.from_numpy(xray).unsqueeze(0)  # Add channel dimension -> (1, H, W)
    return xray

def read_mask(filename):
    path = os.path.join(mask_folder, os.path.basename(filename))
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"Mask file not found: {path}")
    
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to read mask image: {path}")
    
    mask = (mask > 0).astype('float32')
    mask = torch.from_numpy(mask).unsqueeze(0)   # Add channel dimension -> (1, H, W)
    return mask


class Knee_dataset(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        image  = read_xray(self.df["xrays"].iloc[index])  # self.sd.xrays
        mask = read_mask(self.df["masks"].iloc[index])

        res = {
            "image": image,
            "masks": mask
        }

        return res

