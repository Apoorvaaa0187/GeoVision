
import streamlit as st
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from model import SiameseUNet
from huggingface_hub import hf_hub_download

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="GeoVision | Change Detection",
    page_icon="🛰️",
    layout="wide"
)

# =========================
# CUSTOM UI STYLING
# =========================
st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #f8fafc;
}

[data-testid="stMetric"] {
    background: #151e30;
    border: 1px solid #263449;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

div[data-testid="stFileUploader"] {
    background: #111a2b;
    border: 1px solid #263449;
    padding: 12px;
    border-radius: 12px;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #2563eb, #0891b2);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.75rem;
    font-weight: 600;
}

.stButton > button:hover {
    border: 1px solid #38bdf8;
    color: white;
}

div[data-testid="stImage"] {
    border-radius: 12px;
}

hr {
    border-color: #263449;
}

</style>
""", unsafe_allow_html=True)


# =========================
# MODEL CONFIG
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 256

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


@st.cache_resource
def load_model():
    model = SiameseUNet().to(DEVICE)

    checkpoint_path = hf_hub_download(
        repo_id="Apoorva0187/GeoVision",
        filename="geovision_best.pth"
    )

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint)
    model.eval()

    return model

model = load_model()

# =========================
# PREDICTION
# =========================
def predict_change(before_img, after_img):

    before_img = before_img.convert("RGB")
    after_img = after_img.convert("RGB")

    before_tensor = transform(before_img).unsqueeze(0).to(DEVICE)
    after_tensor = transform(after_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(before_tensor, after_tensor)
        prediction = (torch.sigmoid(output) > 0.5).float()

    mask = prediction.squeeze().cpu().numpy()

    changed_pixels = int(np.count_nonzero(mask))
    total_pixels = mask.size

    change_percentage = (changed_pixels / total_pixels) * 100

    # Resize AFTER image for model-aligned overlay
    after_resized = after_img.resize((IMAGE_SIZE, IMAGE_SIZE))
    after_array = np.array(after_resized).astype(np.float32) / 255.0

    overlay = after_array.copy()
    overlay[mask > 0] = (
        0.55 * overlay[mask > 0] +
        0.45 * np.array([1.0, 0.12, 0.12])
    )

    overlay = np.clip(overlay, 0, 1)

    return mask, overlay, change_percentage, changed_pixels


# =========================
# HEADER
# =========================
st.markdown("# 🛰️ GeoVision")
st.markdown(
    "### Satellite Image Change Detection",
)
st.markdown(
    "Analyze two satellite images of the same location to identify "
    "potential changes over time."
)

st.markdown("---")

st.markdown("""
**AI Engine:** Siamese U-Net &nbsp;&nbsp;|&nbsp;&nbsp;
**Dataset:** LEVIR-CD &nbsp;&nbsp;|&nbsp;&nbsp;
**Task:** Binary Change Detection
""")

# =========================
# IMAGE UPLOAD
# =========================
st.markdown("## 📤 Upload Satellite Images")

upload_col1, upload_col2 = st.columns(2, gap="large")

with upload_col1:
    st.markdown("### 🕒 Before")
    before_file = st.file_uploader(
        "Upload the earlier satellite image",
        type=["png", "jpg", "jpeg"],
        key="before"
    )

with upload_col2:
    st.markdown("### 🕒 After")
    after_file = st.file_uploader(
        "Upload the later satellite image",
        type=["png", "jpg", "jpeg"],
        key="after"
    )


# =========================
# BEFORE / AFTER PREVIEW
# =========================
if before_file and after_file:

    before_img = Image.open(before_file).convert("RGB")
    after_img = Image.open(after_file).convert("RGB")

    st.markdown("## 🖼️ Image Comparison")

    preview_col1, preview_col2 = st.columns(2, gap="large")

    with preview_col1:
        st.markdown("**BEFORE IMAGE**")
        st.image(
            before_img,
            use_container_width=True
        )

    with preview_col2:
        st.markdown("**AFTER IMAGE**")
        st.image(
            after_img,
            use_container_width=True
        )

    st.markdown("---")

    # =========================
    # DETECTION BUTTON
    # =========================
    if st.button("🔍 Analyze Changes", type="primary"):

        with st.spinner("Analyzing satellite imagery..."):

            mask, overlay, change_percentage, changed_pixels = predict_change(
                before_img,
                after_img
            )

        st.success("Change detection analysis completed.")

        # =========================
        # METRICS
        # =========================
        st.markdown("## 📊 Analysis Summary")

        metric1, metric2, metric3 = st.columns(3, gap="large")

        metric1.metric(
            "Changed Area",
            f"{change_percentage:.2f}%"
        )

        metric2.metric(
            "Unchanged Area",
            f"{100 - change_percentage:.2f}%"
        )

        metric3.metric(
            "Changed Pixels",
            f"{changed_pixels:,}"
        )

        st.markdown("---")

        # =========================
        # RESULTS
        # =========================
        st.markdown("## 🎯 Change Detection Results")

        result_col1, result_col2 = st.columns(2, gap="large")

        with result_col1:
            st.markdown("### Predicted Change Mask")
            st.image(
                mask,
                clamp=True,
                use_container_width=True
            )

        with result_col2:
            st.markdown("### Detected Changes")
            st.image(
                overlay,
                clamp=True,
                use_container_width=True
            )

        # =========================
        # DOWNLOAD MASK
        # =========================
        mask_image = Image.fromarray(
            (mask * 255).astype(np.uint8)
        )

        import io

        buffer = io.BytesIO()
        mask_image.save(buffer, format="PNG")

        st.download_button(
            label="⬇️ Download Change Mask",
            data=buffer.getvalue(),
            file_name="geovision_change_mask.png",
            mime="image/png"
        )

        st.caption(
            "Red regions represent areas predicted as changed by the model. "
            "Predictions may include false positives or missed changes."
        )

else:

    st.markdown("---")

    st.markdown("### How to use GeoVision")

    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("### ①")
        st.markdown("**Upload Before**")
        st.caption("Select the earlier satellite image.")

    with step2:
        st.markdown("### ②")
        st.markdown("**Upload After**")
        st.caption("Select the later image of the same location.")

    with step3:
        st.markdown("### ③")
        st.markdown("**Analyze Changes**")
        st.caption("Run the model to generate the change mask.")


# =========================
# FOOTER
# =========================
st.markdown("---")

st.markdown(
    "<div style='text-align:center;color:#64748b;padding:15px;'>"
    "GeoVision · Deep Learning-Based Satellite Image Change Detection · Siamese U-Net"
    "</div>",
    unsafe_allow_html=True
)
