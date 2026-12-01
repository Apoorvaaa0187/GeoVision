import matplotlib.pyplot as plt
import numpy as np
import os

# Results
methods = [
    "Pixel Difference\n(Otsu)",
    "Siamese U-Net\n(GeoVision)"
]

f1_scores = [0.0746, 0.7261]
iou_scores = [0.0409, 0.5700]
precision_scores = [0.0537, 0.7624]
recall_scores = [0.2312, 0.6931]

metrics = {
    "F1 Score": f1_scores,
    "IoU": iou_scores,
    "Precision": precision_scores,
    "Recall": recall_scores
}

os.makedirs("results", exist_ok=True)

# Plot comparison
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()

for i, (metric, values) in enumerate(metrics.items()):
    bars = axes[i].bar(methods, values)

    axes[i].set_title(metric)
    axes[i].set_ylim(0, 1)
    axes[i].set_ylabel("Score")
    axes[i].grid(axis="y", linestyle="--", alpha=0.4)

    for bar, value in zip(bars, values):
        axes[i].text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.2%}",
            ha="center",
            fontsize=10
        )

plt.suptitle(
    "GeoVision: Classical CV vs Deep Learning",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig("results/performance_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

print("Graph saved to results/performance_comparison.png")