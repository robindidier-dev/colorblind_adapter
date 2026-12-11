# rgb_dataset.py
# Role: Photograph crops (decoded to linear RGB) and image-level splits for the compensation model.

import random

import numpy as np
import torch
from PIL import Image

from .config import RGB_DIR, SEED
from .rgb_simulator import srgb_to_linear


def split_images():
    files = sorted(RGB_DIR.rglob("*.png"))
    random.Random(SEED).shuffle(files)
    train_end = int(0.70*len(files))
    validation_end = train_end + int(0.15*len(files))
    return files[:train_end], files[train_end:validation_end], files[validation_end:]


class RGBDataset:
    def __init__(self, files, crop=256, crops_per_image=1, random_crop=True):
        self.files = files
        self.crop = crop
        self.crops_per_image = crops_per_image
        self.random_crop = random_crop

    def __len__(self):
        return len(self.files)*self.crops_per_image

    def __getitem__(self, index):
        image = Image.open(self.files[index//self.crops_per_image]).convert("RGB")
        width, height = image.size
        if self.random_crop:
            left, top = random.randint(0, width - self.crop), random.randint(0, height - self.crop)
        else:
            left, top = (width - self.crop)//2, (height - self.crop)//2
        image = image.crop((left, top, left + self.crop, top + self.crop))
        return srgb_to_linear(torch.from_numpy(np.asarray(image, dtype=np.float32)/255).permute(2, 0, 1))
