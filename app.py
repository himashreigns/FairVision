# app.py — FairVision demo (Modern UI)
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
from model import FairVisionCNN

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="FairVision — Age Group Classifier",
    page_icon="🎯",
    layout="centered",
)

# -------------------- Custom CSS --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global ── */
html, body, .stApp {
    font-family: 'Inter', sans-serif !important;
}
.stApp {
    background: linear-gradient(160deg, #0a0a1a 0%, #0d1117 40%, #111827 100%);
}
header[data-testid="stHeader"] {
    background: transparent !important;
}

/* ── Hero Section ── */
.hero-container {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    animation: fadeInDown 0.8s ease-out;
}
.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(168,85,247,0.15));
    border: 1px solid rgba(99,102,241,0.3);
    color: #a78bfa;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    padding: 0.35rem 1rem;
    border-radius: 50px;
    text-transform: uppercase;
    margin-bottom: 1rem;
}
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #e0e7ff 0%, #a78bfa 50%, #7c3aed 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0.5rem 0;
    line-height: 1.15;
}
.hero-subtitle {
    color: #94a3b8;
    font-size: 1.05rem;
    max-width: 560px;
    margin: 0.5rem auto 0;
    line-height: 1.6;
}

/* ── Glass Cards ── */
.glass-card {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.3s;
}
.glass-card:hover {
    border-color: rgba(139,92,246,0.3);
}

/* ── Stat Chips ── */
.stat-row {
    display: flex;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-top: 0.75rem;
}
.stat-chip {
    flex: 1;
    min-width: 140px;
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.stat-chip .label { color: #94a3b8; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.3rem; }
.stat-chip .value { color: #e0e7ff; font-size: 1.4rem; font-weight: 700; }

/* ── Upload Area ── */
.upload-section-title {
    color: #e0e7ff;
    font-size: 1.3rem;
    font-weight: 700;
    margin-bottom: 0.25rem;
}
.upload-section-sub {
    color: #64748b;
    font-size: 0.85rem;
    margin-bottom: 1rem;
}
section[data-testid="stFileUploader"] > div {
    border: 2px dashed rgba(139,92,246,0.3) !important;
    border-radius: 14px !important;
    background: rgba(139,92,246,0.04) !important;
    transition: border-color 0.3s, background 0.3s;
}
section[data-testid="stFileUploader"] > div:hover {
    border-color: rgba(139,92,246,0.6) !important;
    background: rgba(139,92,246,0.08) !important;
}

/* ── Prediction Results ── */
.result-header {
    color: #e0e7ff;
    font-size: 1.25rem;
    font-weight: 700;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.prediction-item {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
    transition: transform 0.2s, border-color 0.3s;
}
.prediction-item:hover {
    transform: translateX(4px);
    border-color: rgba(139,92,246,0.3);
}
.rank-badge {
    width: 32px; height: 32px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 0.85rem;
    flex-shrink: 0;
}
.rank-1 { background: linear-gradient(135deg, #7c3aed, #6366f1); color: #fff; }
.rank-2 { background: rgba(99,102,241,0.2); color: #a78bfa; }
.rank-3 { background: rgba(99,102,241,0.1); color: #818cf8; }
.pred-info { flex: 1; }
.pred-label { color: #e0e7ff; font-weight: 600; font-size: 0.95rem; }
.pred-conf { color: #94a3b8; font-size: 0.8rem; }
.pred-bar-track {
    height: 6px;
    background: rgba(255,255,255,0.06);
    border-radius: 3px;
    margin-top: 0.4rem;
    overflow: hidden;
}
.pred-bar-fill {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, #7c3aed, #6366f1);
    transition: width 0.8s ease-out;
}

/* ── Footer ── */
.footer-bar {
    text-align: center;
    padding: 2rem 0 1rem;
    color: #475569;
    font-size: 0.78rem;
    border-top: 1px solid rgba(255,255,255,0.05);
    margin-top: 2rem;
}

/* ── Image styling ── */
[data-testid="stImage"] img {
    border-radius: 14px;
    border: 1px solid rgba(255,255,255,0.08);
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 14px !important;
    overflow: hidden;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary p,
.streamlit-expanderHeader {
    font-weight: 600 !important;
    color: #cbd5e1 !important;
}
/* Force all text inside expanders to be visible */
[data-testid="stExpander"] [data-testid="stMarkdownContainer"],
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] li,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] span,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] em,
[data-testid="stExpander"] .stMarkdown,
[data-testid="stExpander"] .stMarkdown p,
[data-testid="stExpander"] .stMarkdown li,
[data-testid="stExpander"] .stMarkdown ul,
[data-testid="stExpander"] .stMarkdown ol {
    color: #c8d1db !important;
}
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] strong {
    color: #e0e7ff !important;
}

/* ── Bar chart override ── */
[data-testid="stBarChart"] {
    border-radius: 12px;
    overflow: hidden;
}

/* ── Animations ── */
@keyframes fadeInDown {
    from { opacity: 0; transform: translateY(-18px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(18px); }
    to   { opacity: 1; transform: translateY(0); }
}
.fade-in-up { animation: fadeInUp 0.6s ease-out; }

/* ── Selectbox ── */
[data-testid="stSelectbox"] label { color: #94a3b8 !important; }

/* ── Info box ── */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border: 1px solid rgba(99,102,241,0.2) !important;
    background: rgba(99,102,241,0.06) !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #c8d1db !important;
}

/* ── Divider ── */
hr {
    border-color: rgba(255,255,255,0.06) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(139,92,246,0.3); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# -------------------- Constants --------------------
MODEL_PATH = "fairvision_model.pt"
DEVICE = torch.device("cpu")

# -------------------- Model loading (cached) --------------------
@st.cache_resource
def load_model():
    payload = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model = FairVisionCNN(num_classes=payload["num_classes"])
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload

model, meta = load_model()
AGE_NAMES = meta["age_names"]
IMG_SIZE  = meta["img_size"]

# -------------------- Image transform --------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=meta["norm_mean"], std=meta["norm_std"]),
])

# -------------------- Hero --------------------
st.markdown("""
<div class="hero-container">
    <div class="hero-badge">AI-Powered Classification</div>
    <div class="hero-title">FairVision</div>
    <div class="hero-subtitle">
        CNN-based age group classification with bias-mitigation,
        trained on the <strong style="color:#a78bfa">FairFace</strong> dataset.
    </div>
</div>
""", unsafe_allow_html=True)

# -------------------- Stats Row --------------------
st.markdown(f"""
<div class="stat-row" style="margin-bottom:1.5rem;">
    <div class="stat-chip">
        <div class="label">Accuracy</div>
        <div class="value">{meta['test_overall_accuracy']:.1%}</div>
    </div>
    <div class="stat-chip">
        <div class="label">Race Gap</div>
        <div class="value">{meta['test_race_gap']:.1%}</div>
    </div>
    <div class="stat-chip">
        <div class="label">Age Groups</div>
        <div class="value">{len(AGE_NAMES)}</div>
    </div>
    <div class="stat-chip">
        <div class="label">Strategy</div>
        <div class="value" style="font-size:0.75rem;line-height:1.4;">{meta['training_strategy']}</div>
    </div>
</div>
""", unsafe_allow_html=True)

# -------------------- About / Limitations --------------------
with st.expander("ℹ️ About this system"):
    st.markdown(f"""
**Task:** Predict an age group from a single face image.

**Age groups:** {", ".join(AGE_NAMES)}

**Model:** Custom CNN trained from scratch in PyTorch on a stratified
20,000-image subset of FairFace, using **subgroup-balanced sampling**
(race × age) as a bias-mitigation strategy.

**Test-set performance:**
- Overall accuracy: **{meta['test_overall_accuracy']:.2%}**
- Race accuracy gap (best − worst): **{meta['test_race_gap']:.2%}**

**Training strategy:** {meta['training_strategy']}
""")

with st.expander("⚠️ Limitations and responsible use"):
    st.markdown("""
**This is a research prototype. It is not deployment-ready.**

- Overall accuracy on a held-out test set is approximately 42% across 9 classes.
- A measurable race-accuracy gap remains (~5 pp between best- and worst-performing groups).
- The model is trained on a public dataset (FairFace) with its own
  demographic and quality limitations.
- Predictions should **not** be used for any high-stakes decision
  (employment, security, identity verification, healthcare, law enforcement).
- This demo is for educational and engineering-audit purposes only.
- Please do not upload images of identifiable people without their consent.
""")

# -------------------- Upload Section --------------------
st.markdown('<div class="upload-section-title">📸 Upload a Face Image</div>', unsafe_allow_html=True)
st.markdown('<div class="upload-section-sub">Drag & drop or browse for a JPG / PNG face image</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose a face image:",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

# Optional: bundled sample images — only used when nothing is uploaded
sample_dir = "sample_images"
selected_image = uploaded_file  # uploaded file always takes priority

if os.path.isdir(sample_dir):
    samples = sorted([f for f in os.listdir(sample_dir)
                      if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    if samples:
        sample_choice = st.selectbox(
            "Or try a sample image:", ["Select"] + samples,
        )
        if uploaded_file is None and sample_choice != "Select":
            selected_image = open(os.path.join(sample_dir, sample_choice), "rb")

# -------------------- Inference --------------------
if selected_image is not None:
    image = Image.open(selected_image).convert("RGB")

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        st.image(image, caption="Input image", use_container_width=True)

    # Run inference
    with torch.no_grad():
        x = transform(image).unsqueeze(0).to(DEVICE)
        logits = model(x)
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    # Top-3 predictions
    top_indices = probs.argsort()[::-1][:3]

    with col2:
        st.markdown('<div class="result-header">🏆 Top Predictions</div>', unsafe_allow_html=True)

        for rank, idx in enumerate(top_indices, start=1):
            label = AGE_NAMES[idx]
            confidence = probs[idx]
            pct = f"{confidence:.1%}"
            bar_w = f"{confidence * 100:.1f}%"
            st.markdown(f"""
            <div class="prediction-item">
                <div class="rank-badge rank-{rank}">{rank}</div>
                <div class="pred-info">
                    <div class="pred-label">{label}</div>
                    <div class="pred-conf">{pct} confidence</div>
                    <div class="pred-bar-track"><div class="pred-bar-fill" style="width:{bar_w}"></div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Full probability distribution
    st.markdown('<div class="result-header">📊 Full Probability Distribution</div>', unsafe_allow_html=True)
    full_probs = {AGE_NAMES[i]: float(probs[i]) for i in range(len(AGE_NAMES))}
    st.bar_chart(full_probs)

else:
    st.markdown("""
    <div class="glass-card fade-in-up" style="text-align:center; padding:2.5rem 1rem;">
        <div style="font-size:2.5rem; margin-bottom:0.5rem;">🖼️</div>
        <div style="color:#94a3b8; font-size:0.95rem;">
            Upload an image or pick a sample above to see predictions
        </div>
    </div>
    """, unsafe_allow_html=True)

# -------------------- Footer --------------------
st.markdown("""
<div class="footer-bar">
    FairVision — Built as part of the IJSE Certified AI &amp; ML Engineer program. Educational use only.
</div>
""", unsafe_allow_html=True)