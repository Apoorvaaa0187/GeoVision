import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title='GeoVision | Satellite Change Detection', page_icon='🛰️', layout='wide')
st.title('🛰️ GeoVision')
st.caption('Satellite Image Change Detection — compare two images of the same area over time.')

with st.sidebar:
    st.header('Detection settings')
    threshold = st.slider('Difference threshold', 5, 100, 30, help='Higher values reduce sensitivity to small pixel differences.')
    blur = st.slider('Noise smoothing', 0, 15, 5, step=2, help='Gaussian blur kernel size. Zero disables smoothing.')
    st.info('This first version uses classical image processing as a baseline. A trained deep-learning model will be added in a later phase.')

col1, col2 = st.columns(2)
with col1:
    before_file = st.file_uploader('Upload BEFORE image', type=['png', 'jpg', 'jpeg'], key='before')
with col2:
    after_file = st.file_uploader('Upload AFTER image', type=['png', 'jpg', 'jpeg'], key='after')

if before_file and after_file:
    before = Image.open(before_file).convert('RGB')
    after = Image.open(after_file).convert('RGB')
    if before.size != after.size:
        st.warning('The images have different dimensions. The AFTER image will be resized to match the BEFORE image.')
        after = after.resize(before.size)

    a = np.array(before)
    b = np.array(after)
    diff = cv2.absdiff(a, b)
    gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
    if blur > 0:
        k = blur if blur % 2 else blur + 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    overlay = b.copy()
    overlay[mask > 0] = [255, 40, 40]
    overlay = cv2.addWeighted(b, 0.65, overlay, 0.35, 0)
    changed_pct = float(np.count_nonzero(mask)) / mask.size * 100

    st.divider()
    st.subheader('Results')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Changed pixels', f'{np.count_nonzero(mask):,}')
    c2.metric('Change coverage', f'{changed_pct:.2f}%')
    c3.metric('Image dimensions', f'{before.width} × {before.height}')
    c4.metric('Method', 'Pixel difference')

    v1, v2, v3, v4 = st.columns(4)
    v1.image(a, caption='Before image', use_container_width=True)
    v2.image(b, caption='After image', use_container_width=True)
    v3.image(mask, caption='Change mask', use_container_width=True)
    v4.image(overlay, caption='Changes highlighted', use_container_width=True)
else:
    st.markdown('### How to use it')
    st.write('1. Upload a BEFORE satellite image.\n2. Upload an AFTER image of the same location.\n3. Adjust sensitivity in the sidebar.\n4. Explore the change mask and overlay.')
    st.info('Tip: use images of the same location, similar zoom, and similar alignment for meaningful results.')
