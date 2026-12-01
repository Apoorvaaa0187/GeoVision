
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import LEVIRDataset
from model import SiameseUNet

DATASET_PATH = r"C:\Users\DELL\Downloads\LEVIR-CD"
IMAGE_SIZE = 256
BATCH_SIZE = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load test dataset
test_dataset = LEVIRDataset(
    DATASET_PATH,
    split="test",
    image_size=IMAGE_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Load best trained model
model = SiameseUNet().to(DEVICE)
model.load_state_dict(
    torch.load("checkpoints/geovision_best.pth", map_location=DEVICE)
)

model.eval()

total_tp = 0
total_fp = 0
total_fn = 0

print(f"Testing on {len(test_dataset)} unseen image pairs...")

with torch.no_grad():
    for img_A, img_B, masks in tqdm(test_loader):

        img_A = img_A.to(DEVICE)
        img_B = img_B.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(img_A, img_B)

        predictions = (torch.sigmoid(outputs) > 0.5).float()

        total_tp += (predictions * masks).sum().item()
        total_fp += (predictions * (1 - masks)).sum().item()
        total_fn += ((1 - predictions) * masks).sum().item()

precision = total_tp / (total_tp + total_fp + 1e-7)
recall = total_tp / (total_tp + total_fn + 1e-7)
f1 = 2 * precision * recall / (precision + recall + 1e-7)
iou = total_tp / (total_tp + total_fp + total_fn + 1e-7)

print("\n========== GEOVISION TEST RESULTS ==========")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"IoU      : {iou:.4f}")
print("========================================")
