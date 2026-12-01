# GeoVision — Satellite Image Change Detection

A deep learning-based system that detects changes between two satellite images captured at different time periods using a Siamese U-Net architecture.

## Overview

GeoVision analyzes satellite images captured at two different points in time to identify changes in the landscape. It compares an earlier image with a later image and generates a change mask highlighting areas where changes have occurred.

The project combines traditional computer vision techniques with deep learning to explore and evaluate satellite image change detection.

## Features

- Before-and-after satellite image comparison
- Change detection using a Siamese U-Net model
- Pixel-level change mask generation
- Red-overlay visualization of detected changes
- Classical computer vision baseline using Pixel Difference and Otsu thresholding
- Model evaluation using Precision, Recall, F1-score, and IoU
- Interactive Streamlit interface
- Downloadable change masks

## Model Architecture

GeoVision uses a Siamese U-Net architecture.

- **Siamese Encoder:** Extracts features from both satellite images using shared weights.
- **Feature Comparison:** Compares the extracted representations of the two images.
- **Decoder:** Reconstructs spatial information and generates a change prediction.
- **Output:** A pixel-level binary change mask.

## Dataset

The model was trained and evaluated using the **LEVIR-CD dataset**, which contains pairs of satellite images captured at different times and corresponding change annotations.

| Dataset | Image Pairs |
|---|---:|
| Training | 445 |
| Validation | 64 |
| Testing | 128 |
| Total | 637 |

Images were resized to 256 × 256 pixels for model input.

## Results

### Siamese U-Net — Test Set

| Metric | Score |
|---|---:|
| Precision | 76.24% |
| Recall | 69.31% |
| F1-score | 72.61% |
| IoU | 57.00% |

### Classical Computer Vision Baseline

Pixel Difference + Otsu Thresholding:

| Metric | Score |
|---|---:|
| Precision | 5.37% |
| Recall | 23.12% |
| F1-score | 7.46% |
| IoU | 4.09% |

> Note: The classical baseline metrics were calculated on 10 samples, while the Siamese U-Net metrics were calculated on the 128-image test set. The comparison is therefore indicative rather than a strictly controlled benchmark.

## Tech Stack

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Matplotlib
- Streamlit
- Pillow

## Project Structure

```text
GeoVision/
├── app.py
├── model.py
├── dataset.py
├── train.py
├── evaluate.py
├── visualize.py
├── plot_results.py
├── architecture.py
├── checkpoints/
│   └── geovision_best.pth
├── results/
│   ├── visualizations/
│   ├── performance_comparison.png
│   └── architecture_diagram.png
└── README.md
```

## Running the Application

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd GeoVision
```

### 2. Install dependencies

```bash
pip install torch torchvision streamlit opencv-python numpy matplotlib pillow
```

### 3. Run the application

```bash
streamlit run app.py
```

Upload the earlier and later satellite images to generate the predicted change mask.

## Future Improvements

- Evaluate classical and deep learning approaches on identical test samples
- Improve detection of small and subtle changes
- Explore stronger change detection architectures
- Improve visualization and interpretability
- Expand the application for larger satellite image inputs

## Author

**Apoorva Chaudhary**  
Computer Science Engineering Student
