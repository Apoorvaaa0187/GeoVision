
import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch


class LEVIRDataset(Dataset):
    def __init__(self, root_dir, split="train", image_size=256):
        self.root_dir = root_dir
        self.split = split
        self.image_size = image_size

        self.A_dir = os.path.join(root_dir, split, "A")
        self.B_dir = os.path.join(root_dir, split, "B")
        self.label_dir = os.path.join(root_dir, split, "label")

        self.images = sorted(os.listdir(self.A_dir))

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        filename = self.images[idx]

        img_A = Image.open(os.path.join(self.A_dir, filename)).convert("RGB")
        img_B = Image.open(os.path.join(self.B_dir, filename)).convert("RGB")
        mask = Image.open(os.path.join(self.label_dir, filename)).convert("L")

        img_A = self.transform(img_A)
        img_B = self.transform(img_B)

        mask = transforms.Resize(
            (self.image_size, self.image_size),
            interpolation=transforms.InterpolationMode.NEAREST
        )(mask)

        mask = torch.from_numpy(
            __import__("numpy").array(mask)
        ).float() / 255.0

        mask = (mask > 0.5).float().unsqueeze(0)

        return img_A, img_B, mask
