
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import LEVIRDataset
from model import SiameseUNet


# ---------------- CONFIG ----------------
DATASET_PATH = r"C:\Users\DELL\Downloads\LEVIR-CD"
IMAGE_SIZE = 256
BATCH_SIZE = 2
EPOCHS = 10
LEARNING_RATE = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("checkpoints", exist_ok=True)


# ---------------- LOSS ----------------
class DiceLoss(nn.Module):
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        intersection = (probs * targets).sum()
        union = probs.sum() + targets.sum()

        dice = (2 * intersection + 1e-6) / (union + 1e-6)
        return 1 - dice


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        return self.bce(logits, targets) + self.dice(logits, targets)


# ---------------- METRICS ----------------
def calculate_metrics(predictions, targets):
    predictions = (torch.sigmoid(predictions) > 0.5).float()

    tp = (predictions * targets).sum()
    fp = (predictions * (1 - targets)).sum()
    fn = ((1 - predictions) * targets).sum()

    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)

    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    iou = tp / (tp + fp + fn + 1e-7)

    return precision.item(), recall.item(), f1.item(), iou.item()


# ---------------- DATA ----------------
train_dataset = LEVIRDataset(
    DATASET_PATH, split="train", image_size=IMAGE_SIZE
)

val_dataset = LEVIRDataset(
    DATASET_PATH, split="val", image_size=IMAGE_SIZE
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ---------------- MODEL ----------------
model = SiameseUNet().to(DEVICE)

criterion = CombinedLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ---------------- TRAINING ----------------
best_f1 = 0.0

print(f"Device: {DEVICE}")
print(f"Training images: {len(train_dataset)}")
print(f"Validation images: {len(val_dataset)}")

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0

    progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for img_A, img_B, masks in progress:

        img_A = img_A.to(DEVICE)
        img_B = img_B.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(img_A, img_B)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        progress.set_postfix(loss=loss.item())

    avg_train_loss = train_loss / len(train_loader)


    # ---------------- VALIDATION ----------------
    model.eval()

    val_loss = 0.0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    with torch.no_grad():

        for img_A, img_B, masks in val_loader:

            img_A = img_A.to(DEVICE)
            img_B = img_B.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(img_A, img_B)

            loss = criterion(outputs, masks)
            val_loss += loss.item()

            predictions = (torch.sigmoid(outputs) > 0.5).float()

            total_tp += (predictions * masks).sum().item()
            total_fp += (predictions * (1 - masks)).sum().item()
            total_fn += ((1 - predictions) * masks).sum().item()


    avg_val_loss = val_loss / len(val_loader)

    precision = total_tp / (total_tp + total_fp + 1e-7)
    recall = total_tp / (total_tp + total_fn + 1e-7)

    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    iou = total_tp / (total_tp + total_fp + total_fn + 1e-7)


    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {avg_train_loss:.4f}")
    print(f"Val Loss:   {avg_val_loss:.4f}")
    print(f"Precision:  {precision:.4f}")
    print(f"Recall:     {recall:.4f}")
    print(f"F1 Score:   {f1:.4f}")
    print(f"IoU:       {iou:.4f}")


    # Save best model
    if f1 > best_f1:

        best_f1 = f1

        torch.save(
            model.state_dict(),
            "checkpoints/geovision_best.pth"
        )

        print("Best model saved!")


print("\nTraining completed!")
print(f"Best Validation F1: {best_f1:.4f}")
