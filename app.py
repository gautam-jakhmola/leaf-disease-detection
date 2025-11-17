import streamlit as st
from predict import predict_leaf
from PIL import Image
import tempfile
import json
import os

# Load CSS
with open("static/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Load Remedies
with open("models/remedies.json") as f:
    REMEDIES = json.load(f)

# Header Section
st.markdown("""
<div class='header'>
    <h1>🌿 Crop Disease Detection</h1>
    <p>AI-powered diagnosis with professional, clean interface</p>
</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader("Upload Leaf Image", type=["jpg", "png", "jpeg"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        img.save(tmp.name)
        path = tmp.name

    col1, col2 = st.columns([1, 2])

    # IMAGE PANEL
    with col1:
        st.markdown("<div class='section-title'>📸 Uploaded Image</div>", unsafe_allow_html=True)
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.image(img, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # PREDICTION PANEL
    with col2:
        probs = predict_leaf(path, return_all=True)
        pred = max(probs, key=probs.get)
        conf = probs[pred]

        st.markdown(f"<div class='badge'>Predicted: {pred} ({conf*100:.2f}%)</div>", unsafe_allow_html=True)

        # Probability card
        st.markdown("<div class='section-title'>📊 Probability Breakdown</div>", unsafe_allow_html=True)
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        for cls, prob in probs.items():
            st.write(f"**{cls}**")
            st.progress(prob)
        st.markdown("</div>", unsafe_allow_html=True)

        # Remedies
        st.markdown("<div class='section-title'>🌱 Remedies</div>", unsafe_allow_html=True)
        st.markdown("<div class='card'>", unsafe_allow_html=True)

        for r in REMEDIES[pred]["remedy"]:
            st.markdown(f"<div class='remedy-item'>• {r}</div>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    os.remove(path)

# Training Graph
st.markdown("---")
with st.expander("📈 Training Graph"):
    if os.path.exists("training_results.png"):
        st.image("training_results.png")
