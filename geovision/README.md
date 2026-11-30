# GeoVision — Satellite Image Change Detection

A student computer-vision project that compares satellite imagery of the same area across time and highlights visual changes.


## Current prototype
The initial app uses classical image processing (absolute pixel difference, thresholding, and light morphological cleanup) as a baseline. It is **not yet a trained deep-learning model**.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Upload before/after images of the same location. Ideally, images should have similar dimensions, zoom, and alignment.

## Roadmap
- [x] Streamlit upload interface
- [x] Classical image-difference baseline
- [ ] Dataset exploration and preprocessing
- [ ] Train/evaluate a deep-learning change detector
- [ ] Compare baseline vs model
- [ ] Add model metrics and improve UI
