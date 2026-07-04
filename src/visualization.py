"""Streamlit visualization helpers for pipeline stages."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
import streamlit as st


def _to_pil(img: np.ndarray) -> Image.Image:
    """Convert a 2-D uint8 numpy array to a PIL Image."""
    if img.dtype != np.uint8:
        arr = np.clip(img, 0, 255).astype(np.uint8)
    else:
        arr = img
    return Image.fromarray(arr, mode="L")


def render_pipeline_stages(result: Any) -> None:
    """Render the preprocessing pipeline stages using Streamlit columns.

    Parameters
    ----------
    result : object
        Expected to have attributes: raw_grayscale, thresholded, cropped,
        scaled, mnist_image, processing_time_ms, bounding_box, center_of_mass
    """
    # Top row: raw, thresholded, cropped
    c1, c2, c3 = st.columns(3)

    with c1:
        st.image(_to_pil(result.raw_grayscale), caption="raw_grayscale", use_container_width=True)
    with c2:
        st.image(_to_pil(result.thresholded), caption="thresholded", use_container_width=True)
    with c3:
        st.image(_to_pil(result.cropped), caption="cropped", use_container_width=True)

    # Second row: scaled and final MNIST image + diagnostics
    c4, c5 = st.columns([1, 1])
    with c4:
        st.image(_to_pil(result.scaled), caption="scaled", use_container_width=True)
    with c5:
        st.image(_to_pil(result.mnist_image), caption="mnist_image", use_container_width=True)

    # Diagnostics
    st.markdown("---")
    st.write(
        f"Processing time: **{getattr(result, 'processing_time_ms', 0):.1f} ms"
    )
    bbox = getattr(result, "bounding_box", None)
    com = getattr(result, "center_of_mass", None)
    st.write(f"Bounding box: **{bbox}**")
    st.write(f"Center of mass: **{com}**")
