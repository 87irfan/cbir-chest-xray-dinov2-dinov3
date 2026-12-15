import os
from pathlib import Path
import numpy as np
from PIL import Image
import gdown

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import timm

st.set_page_config(
    page_title="CBIR Chest X-Ray: DINOv2 vs DINOv3",
    page_icon="🫁",
    layout="wide"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

class DINOCBIRModel(nn.Module):
    def __init__(self, model_name, embed_dim=256, dropout=0.2, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=IMAGE_SIZE
        )
        self.feature_dim = self.backbone.num_features
        self.projection_head = nn.Sequential(
            nn.Linear(self.feature_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, images):
        features = self.backbone.forward_features(images)
        cls_features = features[:, 0]
        embeddings = self.projection_head(cls_features)
        return F.normalize(embeddings, p=2, dim=1)

# Isi ID Google Drive file .pt Anda di sini (opsional jika ingin memuat bobot hasil training)
GDRIVE_IDS = {
    "best_dinov2_triplet.pt": "",  # Contoh: "1aBcDeFgHiJkLmNoPqRsTuVwXyZ"
    "best_dinov3_triplet.pt": ""   # Contoh: "9zYxWvUtSrQpOnMlKjIhGfEdCbA"
}

@st.cache_resource
def load_model(model_choice):
    if "DINOv2" in model_choice:
        model_name = "vit_base_patch14_dinov2"
        weight_path = "best_dinov2_triplet.pt"
    else:
        model_name = "vit_base_patch16_dinov3"
        weight_path = "best_dinov3_triplet.pt"

    file_id = GDRIVE_IDS.get(weight_path, "")
    if file_id and not os.path.exists(weight_path):
        gdown.download(id=file_id, output=weight_path, quiet=False)

    model = DINOCBIRModel(model_name=model_name, pretrained=True)
    if os.path.exists(weight_path):
        state_dict = torch.load(weight_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model

@st.cache_data
def build_gallery_index(_model, model_choice, gallery_dir="gallery"):
    gallery_path = Path(gallery_dir)
    image_paths, labels, embeddings_list = [], [], []

    if not gallery_path.exists():
        return [], [], np.array([])

    for class_name in ["NORMAL", "PNEUMONIA"]:
        class_dir = gallery_path / class_name
        if not class_dir.exists():
            continue
        for img_file in sorted(class_dir.iterdir()):
            if img_file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                img = Image.open(img_file).convert("RGB")
                tensor = eval_transform(img).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    emb = _model(tensor).cpu().numpy()[0]
                image_paths.append(str(img_file))
                labels.append(class_name)
                embeddings_list.append(emb)

    if len(embeddings_list) == 0:
        return [], [], np.array([])

    return image_paths, labels, np.vstack(embeddings_list)

st.title("🫁 Content-Based Image Retrieval (CBIR) Citra Chest X-Ray")
st.markdown(
    "Perbandingan Arsitektur **DINOv2 (ViT-B/14)** dan **DINOv3 (ViT-B/16)** "
    "Berbasis *Online Batch-Hard Triplet Loss*."
)

with st.sidebar:
    st.header("⚙️ Pengaturan Pencarian")
    model_choice = st.selectbox(
        "Pilih Model Backbone:",
        [
            "DINOv2 (ViT-B/14) + Triplet Loss",
            "DINOv3 (ViT-B/16) + Triplet Loss"
        ]
    )
    top_k = st.slider("Jumlah Citra Hasil (Top-K):", min_value=1, max_value=10, value=5)
    st.markdown("---")
    st.markdown("**Penulis:** Muhamad Irfan & Agus Eko Minarno")
    st.markdown("**Afiliasi:** Universitas Muhammadiyah Malang")

model = load_model(model_choice)
gallery_paths, gallery_labels, gallery_embs = build_gallery_index(model, model_choice)

uploaded_file = st.file_uploader(
    "Unggah Citra Query Chest X-Ray (JPG/JPEG/PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    query_img = Image.open(uploaded_file).convert("RGB")
    query_tensor = eval_transform(query_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        query_emb = model(query_tensor).cpu().numpy()[0]

    col_q, col_info = st.columns([1, 2])
    with col_q:
        st.subheader("Citra Query")
        st.image(query_img, use_container_width=True)

    if len(gallery_embs) == 0:
        st.warning("Folder `gallery/NORMAL` dan `gallery/PNEUMONIA` belum berisi citra.")
    else:
        similarities = np.dot(gallery_embs, query_emb)
        top_indices = np.argsort(similarities)[::-1][:top_k]

        top_labels = [gallery_labels[i] for i in top_indices]
        pred_class = max(set(top_labels), key=top_labels.count)

        with col_info:
            st.subheader("Ringkasan Hasil Retrieval")
            st.metric("Prediksi Mayoritas (Top-K)", pred_class)
            st.metric("Skor Kemiripan Tertinggi (Top-1)", f"{similarities[top_indices[0]]:.4f}")
            st.write(f"Total database gallery aktif: **{len(gallery_paths)} citra**")

        st.markdown("---")
        st.subheader(f"Top-{top_k} Citra Paling Mirip ({model_choice})")
        cols = st.columns(min(top_k, 5))
        for rank, idx in enumerate(top_indices):
            col = cols[rank % 5]
            with col:
                st.image(gallery_paths[idx], use_container_width=True)
                st.caption(
                    f"**Rank #{rank + 1}** | Kelas: **{gallery_labels[idx]}**\n\n"
                    f"Cosine Similarity: `{similarities[idx]:.4f}`"
                )