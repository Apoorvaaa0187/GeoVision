import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(16, 8))
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")

def draw_box(x, y, width, height, text, color):
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.15",
        linewidth=1.8,
        edgecolor=color,
        facecolor=color,
        alpha=0.18
    )
    ax.add_patch(box)
    ax.text(
        x + width/2, y + height/2,
        text, ha="center", va="center",
        fontsize=10, fontweight="bold"
    )

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="->", mutation_scale=15,
        linewidth=1.5
    ))

# Inputs
draw_box(0.5, 6.3, 2, 1, "Before Image (A)", "#3498db")
draw_box(0.5, 2.3, 2, 1, "After Image (B)", "#2ecc71")

# Shared encoder
draw_box(3.5, 6.3, 2.3, 1, "Shared Encoder\n(Weights Shared)", "#9b59b6")
draw_box(3.5, 2.3, 2.3, 1, "Shared Encoder\n(Weights Shared)", "#9b59b6")

arrow(2.5, 6.8, 3.5, 6.8)
arrow(2.5, 2.8, 3.5, 2.8)

# Features
draw_box(6.5, 6.3, 2.2, 1, "Feature A", "#f39c12")
draw_box(6.5, 2.3, 2.2, 1, "Feature B", "#f39c12")

arrow(5.8, 6.8, 6.5, 6.8)
arrow(5.8, 2.8, 6.5, 2.8)

# Difference
draw_box(9.5, 4.3, 2, 1.2, "Feature Difference\n|A − B|", "#e74c3c")
arrow(8.7, 6.8, 9.7, 5.5)
arrow(8.7, 2.8, 9.7, 4.3)

# Decoder
draw_box(12.2, 4.3, 2, 1.2, "U-Net Decoder\nUpsampling", "#1abc9c")
arrow(11.5, 4.9, 12.2, 4.9)

# Output
draw_box(14.6, 4.3, 1.2, 1.2, "Change\nMask", "#34495e")
arrow(14.2, 4.9, 14.6, 4.9)

ax.text(8, 8.3, "GeoVision — Siamese U-Net Architecture",
        fontsize=17, fontweight="bold", ha="center")

plt.tight_layout()
plt.savefig("results/architecture_diagram.png", dpi=300, bbox_inches="tight")
plt.show()

print("Architecture diagram saved!")