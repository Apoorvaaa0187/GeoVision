
import os
import torch
import matplotlib.pyplot as plt
import numpy as np

from dataset import LEVIRDataset
from model import SiameseUNet


DATASET_PATH = r"C:\Users\DELL\Downloads\LEVIR-CD"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = "results/visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load test dataset
dataset = LEVIRDataset(
    DATASET_PATH,
    split="test",
    image_size=256
)

# Load trained model
model = SiameseUNet().to(DEVICE)
model.load_state_dict(
    torch.load("checkpoints/geovision_best.pth", map_location=DEVICE)
)
model.eval()


def tensor_to_image(tensor):
    return tensor.permute(1, 2, 0).cpu().numpy()


# Visualize 5 test samples
sample_indices = [0, 10, 25, 50, 75]

for idx in sample_indices:

    img_A, img_B, mask = dataset[idx]

    with torch.no_grad():
        img_A_batch = img_A.unsqueeze(0).to(DEVICE)
        img_B_batch = img_B.unsqueeze(0).to(DEVICE)

        output = model(img_A_batch, img_B_batch)
        prediction = (torch.sigmoid(output) > 0.5).float()

    before = tensor_to_image(img_A)
    after = tensor_to_image(img_B)

    ground_truth = mask.squeeze().cpu().numpy()
    predicted = prediction.squeeze().cpu().numpy()

    # Highlight detected changes in red
    overlay = after.copy()
    overlay[predicted > 0] = (
        0.5 * overlay[predicted > 0] + 0.5 * np.array([1, 0, 0])
    )

    fig, axes = plt.subplots(1, 5, figsize=(20, 5))

    axes[0].imshow(before)
    axes[0].set_title("Before")

    axes[1].imshow(after)
    axes[1].set_title("After")

    axes[2].imshow(ground_truth, cmap="gray")
    axes[2].set_title("Ground Truth")

    axes[3].imshow(predicted, cmap="gray")
    axes[3].set_title("GeoVision Prediction")

    axes[4].imshow(overlay)
    axes[4].set_title("Detected Changes Overlay")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    save_path = os.path.join(
        OUTPUT_DIR,
        f"sample_{idx}.png"
    )

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved: {save_path}")

print("\nVisualization generation complete!")
