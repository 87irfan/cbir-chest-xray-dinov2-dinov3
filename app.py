import gc
from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

st.set_page_config(
    page_title="CBIR Chest X-Ray: DINOv2 vs DINOv3",
    page_icon="🫁",
    layout="wide"
)

class ChestXrayDINO(nn.Module):
    def __init__(self, model_name, embed_dim=256, dropout=0.2):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=True,
            num_classes=0,
            img_size=224
        )
        self.feature_dim = self.backbone.num_features
        torch.manual_seed(42)
        self.projection_head = nn.Sequential(
            nn.Linear(self.feature_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, images, baseline_only=False):
        features = self.backbone.forward_features(images)
        cls_features = features[:, 0]
        if baseline_only:
            return F.normalize(cls_features, p=2, dim=1)
        embeddings = self.projection_head(cls_features)
        return F.normalize(embeddings, p=2, dim=1)

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
])

# max_entries=1 memastikan hanya 1 model berada di RAM pada satu waktu (aman di bawah 1 GB)
@st.cache_resource(max_entries=1, show_spinner="Memuat arsitektur model...")
def load_model(arch_key):
    gc.collect()
    model_name = "vit_base_patch14_dinov2" if arch_key == "DINOv2" else "vit_base_patch16_dinov3"
    model = ChestXrayDINO(model_name=model_name, embed_dim=256, dropout=0.2)
    model.eval()
    return model

@st.cache_data(max_entries=4, show_spinner="Mengekstrak fitur database gallery...")
def build_gallery_index(arch_key, is_baseline, gallery_dir="gallery"):
    model = load_model(arch_key)
    gallery_path = Path(gallery_dir)
    image_paths, labels, embeddings = [], [], []

    for class_name in ["NORMAL", "PNEUMONIA"]:
        class_dir = gallery_path / class_name
        if not class_dir.exists():
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                img = Image.open(img_path).convert("RGB")
                tensor = eval_transform(img).unsqueeze(0)
                with torch.no_grad():
                    emb = model(tensor, baseline_only=is_baseline).squeeze(0).numpy()
                image_paths.append(str(img_path))
                labels.append(class_name)
                embeddings.append(emb)

    if len(embeddings) == 0:
        return [], [], np.array([])
    return image_paths, labels, np.vstack(embeddings)

st.title("🫁 Content-Based Image Retrieval (CBIR) Citra Chest X-Ray")
st.markdown(
    "Perbandingan **4 Skenario Eksperimen**: **DINOv2 (ViT-B/14)** dan **DINOv3 (ViT-B/16)** "
    "pada kondisi *Baseline (Zero-Shot)* vs *Online Batch-Hard Triplet Loss*."
)

with st.sidebar:
    st.header("⚙️ Pengaturan Pencarian")
    selected_option = st.selectbox(
        "Pilih Skenario Model:",
        [
            "DINOv2 + Triplet Loss",
            "DINOv3 + Triplet Loss",
            "DINOv2 Baseline (Zero-Shot)",
            "DINOv3 Baseline (Zero-Shot)",
        ]
    )
    top_k = st.slider("Jumlah Citra Hasil (Top-K):", min_value=1, max_value=10, value=5)

    st.divider()
    st.markdown("**Penulis:** Muhamad Irfan & Agus Eko Minarno")
    st.markdown("**Afiliasi:** Universitas Muhammadiyah Malang")

arch_key = "DINOv2" if "DINOv2" in selected_option else "DINOv3"
is_baseline = "Baseline" in selected_option

gallery_paths, gallery_labels, gallery_embeddings = build_gallery_index(arch_key, is_baseline)

if len(gallery_paths) == 0:
    st.error("Folder `gallery/` tidak ditemukan atau kosong.")
    st.stop()

uploaded_file = st.file_uploader(
    "Unggah Citra Query Chest X-Ray (JPG/JPEG/PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    query_img = Image.open(uploaded_file).convert("RGB")
    model = load_model(arch_key)

    tensor = eval_transform(query_img).unsqueeze(0)
    with torch.no_grad():
        query_emb = model(tensor, baseline_only=is_baseline).squeeze(0).numpy()

    similarities = np.dot(gallery_embeddings, query_emb)
    ranked_indices = np.argsort(similarities)[::-1][:top_k]

    col_q, col_info = st.columns([1, 2])
    with col_q:
        st.subheader("Citra Query")
        st.image(query_img, width="stretch")

    with col_info:
        st.subheader("Ringkasan Hasil Retrieval")
        top_labels = [gallery_labels[idx] for idx in ranked_indices]
        pred_class = max(set(top_labels), key=top_labels.count)
        st.metric("Prediksi Mayoritas (Top-K)", pred_class)
        st.metric("Skor Kemiripan Tertinggi (Top-1)", f"{similarities[ranked_indices[0]]:.4f}")
        st.write(f"Skenario aktif: **{selected_option}** | Dimensi fitur: **{query_emb.shape[0]}-D**")

    st.divider()
    st.subheader(f"Top-{top_k} Citra Paling Mirip ({selected_option})")

    cols = st.columns(min(top_k, 5))
    for i, idx in enumerate(ranked_indices):
        with cols[i % 5]:
            st.image(gallery_paths[idx], width="stretch")
            st.caption(f"**Rank #{i+1}** | Kelas: **{gallery_labels[idx]}**")
            st.caption(f"Cosine Similarity: `{similarities[idx]:.4f}`")
