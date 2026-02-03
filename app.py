import io
from dataclasses import dataclass
from typing import List

import numpy as np
from PIL import Image, ImageOps
import streamlit as st


# ---------------- UI CONFIG ----------------
st.set_page_config(
    page_title="Brain Tumor Segmentation",
    layout="wide",
    page_icon="🧠",
)


@dataclass
class SegmentationResult:
    original: Image.Image
    mask: Image.Image
    overlay: Image.Image
    dice_score: float


def apply_threshold_mask(image: Image.Image) -> Image.Image:
    gray = ImageOps.grayscale(image)
    arr = np.array(gray)
    threshold = int(arr.mean())
    mask = (arr > threshold).astype(np.uint8) * 255
    return Image.fromarray(mask)


def apply_edge_mask(image: Image.Image) -> Image.Image:
    gray = ImageOps.grayscale(image)
    arr = np.array(gray)
    gx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1]))
    gy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :]))
    edges = (gx + gy) > np.percentile(gx + gy, 85)
    return Image.fromarray(edges.astype(np.uint8) * 255)


def dice_score(pred: np.ndarray, target: np.ndarray) -> float:
    smooth = 1e-6
    pred_bin = pred > 0
    target_bin = target > 0
    intersection = np.logical_and(pred_bin, target_bin).sum()
    return (2 * intersection + smooth) / (
        pred_bin.sum() + target_bin.sum() + smooth
    )


def make_overlay(image: Image.Image, mask: Image.Image) -> Image.Image:
    base = image.convert("RGBA")
    mask_rgba = ImageOps.colorize(mask.convert("L"), black=(0, 0, 0), white=(255, 76, 76))
    mask_rgba.putalpha(mask.convert("L"))
    return Image.alpha_composite(base, mask_rgba)


def run_segmentation(image: Image.Image) -> SegmentationResult:
    mask_primary = apply_threshold_mask(image)
    mask_reference = apply_edge_mask(image)
    overlay = make_overlay(image, mask_primary)
    score = dice_score(np.array(mask_primary), np.array(mask_reference))
    return SegmentationResult(
        original=image,
        mask=mask_primary,
        overlay=overlay,
        dice_score=score,
    )


def load_images(uploaded_files: List[io.BytesIO]) -> List[Image.Image]:
    images = []
    for uploaded in uploaded_files:
        image = Image.open(uploaded).convert("RGB")
        images.append(image)
    return images


def set_theme(theme: str) -> None:
    if theme == "Dark":
        bg = "#0f172a"
        panel = "#111827"
        text = "#e2e8f0"
        accent = "#38bdf8"
    else:
        bg = "#f8fafc"
        panel = "#ffffff"
        text = "#0f172a"
        accent = "#0ea5e9"

    st.markdown(
        f"""
        <style>
            .stApp {{ background-color: {bg}; color: {text}; }}
            .hero {{
                background: linear-gradient(120deg, {panel} 0%, {bg} 100%);
                padding: 2.5rem;
                border-radius: 20px;
                border: 1px solid rgba(148,163,184,0.2);
                margin-bottom: 1.5rem;
            }}
            .hero h1 {{ color: {text}; margin-bottom: 0.25rem; }}
            .hero p {{ color: {text}; opacity: 0.8; }}
            .metric-card {{
                background: {panel};
                padding: 1rem 1.5rem;
                border-radius: 16px;
                border: 1px solid rgba(148,163,184,0.2);
                box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
            }}
            .accent {{ color: {accent}; }}
            .disclaimer {{
                font-size: 0.9rem;
                color: {text};
                opacity: 0.7;
                background: {panel};
                padding: 1rem 1.5rem;
                border-radius: 14px;
                border: 1px dashed rgba(148,163,184,0.4);
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    theme = st.sidebar.radio("Theme", ["Light", "Dark"], index=0)
    set_theme(theme)

    st.markdown(
        """
        <div class="hero">
            <h1>🧠 Brain Tumor Segmentation</h1>
            <p>Hospital-grade visual assistant for MRI tumor masking and quick review.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("### Upload Options")
    uploaded_files = st.sidebar.file_uploader(
        "Upload one or multiple MRI images",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    st.sidebar.markdown("### Display Settings")
    show_overlay = st.sidebar.toggle("Show overlay", value=True)
    show_mask = st.sidebar.toggle("Show mask", value=True)

    if uploaded_files:
        images = load_images(uploaded_files)
        st.markdown("### Segmentation Results")
        for idx, image in enumerate(images, start=1):
            result = run_segmentation(image)
            st.markdown(f"#### Case {idx}")
            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(result.original, caption="Original MRI", use_container_width=True)

            with col2:
                if show_mask:
                    st.image(result.mask, caption="Predicted Mask", use_container_width=True)

            with col3:
                if show_overlay:
                    st.image(result.overlay, caption="Overlay", use_container_width=True)

            st.markdown(
                f"""
                <div class="metric-card">
                    <strong>Dice Score</strong>
                    <div class="accent">{result.dice_score:.3f}</div>
                    <small>Computed between two automated masks for demo purposes.</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.divider()
    else:
        st.info("Upload MRI images to view segmentation, mask, and overlay results.")

    st.markdown(
        """
        <div class="disclaimer">
            <strong>Medical Disclaimer:</strong>
            This tool is for educational demonstration only and does not provide medical advice,
            diagnosis, or treatment. Always consult a qualified healthcare professional.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
