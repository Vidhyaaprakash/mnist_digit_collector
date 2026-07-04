"""
src/preprocessing.py
====================
MNIST-standard preprocessing pipeline.

Converts a raw RGBA canvas drawing into a 28×28 uint8 grayscale image
that closely matches the original MNIST dataset characteristics:

  • White digit on black background
  • Aspect-ratio-preserving resize (largest dimension ≈ 20 px)
  • Center-of-mass centering inside 28×28 frame
  • Anti-aliased (INTER_AREA) downsampling
  • Final pixel range [0, 255]

Reference: LeCun et al., "Gradient-Based Learning Applied to Document
Recognition", Proc. IEEE, 1998 — Section II-A preprocessing notes.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

logger = logging.getLogger(__name__)


# ── Result Container ──────────────────────────────────────────────────────────

@dataclass
class PreprocessingResult:
    """Holds every intermediate stage of the pipeline for visualisation."""

    # Raw canvas as grayscale (H×W uint8)
    raw_grayscale: np.ndarray
    # After thresholding / denoising
    thresholded: np.ndarray
    # Tight bounding-box crop
    cropped: np.ndarray
    # Aspect-ratio preserved resize to ≈20 px max-dim
    scaled: np.ndarray
    # Final 28×28 MNIST image
    mnist_image: np.ndarray
    # Diagnostics
    processing_time_ms: float = 0.0
    bounding_box: tuple[int, int, int, int] = field(default_factory=lambda: (0, 0, 0, 0))
    center_of_mass: tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))


# ── Preprocessor ─────────────────────────────────────────────────────────────

class MNISTPreprocessor:
    """
    Full MNIST-compatible preprocessing pipeline.

    Parameters
    ----------
    target_size : int
        Final output image side length (default 28 for MNIST).
    digit_size : int
        Maximum dimension of the digit region inside the frame
        (MNIST uses ~20 px leaving a ~4 px border on each side).
    threshold_value : int
        Binary threshold to separate digit pixels from background.
        Applied *after* converting the canvas to grayscale.
    denoise : bool
        If True, apply a small Gaussian blur before thresholding to
        reduce single-pixel canvas noise.
    """

    def __init__(
        self,
        target_size: int = 28,
        digit_size: int = 20,
        threshold_value: int = 32,
        denoise: bool = True,
    ) -> None:
        self.target_size = target_size
        self.digit_size = digit_size
        self.threshold_value = threshold_value
        self.denoise = denoise

    # ── Public API ────────────────────────────────────────────────────────────

    def process(self, rgba_array: np.ndarray) -> PreprocessingResult:
        """
        Run the full pipeline on a raw RGBA canvas array.

        Parameters
        ----------
        rgba_array : np.ndarray
            Shape (H, W, 4), dtype uint8, RGBA values 0-255.

        Returns
        -------
        PreprocessingResult
        """
        t0 = time.perf_counter()

        gray = self._to_grayscale(rgba_array)
        thresholded = self._threshold(gray)
        bbox, cropped = self._extract_bounding_box(thresholded)
        scaled = self._scale_to_digit_size(cropped)
        mnist_img = self._center_on_canvas(scaled)
        mnist_img = self._finalize(mnist_img)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        com = self._center_of_mass(mnist_img)

        logger.debug(
            "Preprocessing complete in %.1f ms | bbox=%s | CoM=(%.1f,%.1f)",
            elapsed_ms,
            bbox,
            com[0],
            com[1],
        )

        return PreprocessingResult(
            raw_grayscale=gray,
            thresholded=thresholded,
            cropped=cropped,
            scaled=scaled,
            mnist_image=mnist_img,
            processing_time_ms=elapsed_ms,
            bounding_box=bbox,
            center_of_mass=com,
        )

    # ── Pipeline Steps ────────────────────────────────────────────────────────

    def _to_grayscale(self, rgba: np.ndarray) -> np.ndarray:
        """
        Convert RGBA canvas to grayscale.

        Extracts the RGB channels and converts to luminance using standard
        weights. The alpha channel is ignored to prevent opaque backgrounds
        (alpha=255) from forcing all pixels to maximum brightness.
        """
        if rgba.ndim == 2:
            return rgba.astype(np.uint8)

        # Extract RGB channels only (ignore alpha to avoid white-out)
        rgb = rgba[:, :, :3].astype(np.float32)
        # Standard luminance weights (ITU-R BT.601)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

        gray_uint8 = np.clip(gray, 0, 255).astype(np.uint8)

        # Debug logging
        logger.debug(
            "Grayscale conversion: shape=%s, dtype=%s, min=%d, max=%d",
            rgba.shape,
            rgba.dtype,
            gray_uint8.min(),
            gray_uint8.max(),
        )

        return gray_uint8

    def _threshold(self, gray: np.ndarray) -> np.ndarray:
        """
        Apply denoising + binary thresholding.

        A light Gaussian blur before thresholding smooths anti-aliased
        brush edges and removes salt-and-pepper noise.  The result is a
        binary (0 / 255) image — same convention as MNIST (white digit,
        black background).
        """
        if self.denoise:
            # Kernel 3×3, σ=0.8 — light blur to smooth aliasing
            blurred = cv2.GaussianBlur(gray, (3, 3), 0.8)
        else:
            blurred = gray

        _, binary = cv2.threshold(
            blurred,
            self.threshold_value,
            255,
            cv2.THRESH_BINARY,
        )

        # Optional: morphological closing to fill small gaps in strokes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        return closed

    def _extract_bounding_box(
        self, binary: np.ndarray
    ) -> tuple[tuple[int, int, int, int], np.ndarray]:
        """
        Find the tight bounding box around all non-zero pixels and crop.

        Returns
        -------
        bbox : (x_min, y_min, x_max, y_max)
        cropped : the cropped sub-image
        """
        rows = np.any(binary > 0, axis=1)
        cols = np.any(binary > 0, axis=0)

        if not rows.any():
            # Empty canvas — return a minimal placeholder
            h, w = binary.shape
            return (0, 0, w, h), binary

        r_min, r_max = np.where(rows)[0][[0, -1]]
        c_min, c_max = np.where(cols)[0][[0, -1]]

        # Add 1-pixel safety margin so we don't clip anti-aliased edges
        r_min = max(0, r_min - 1)
        r_max = min(binary.shape[0] - 1, r_max + 1)
        c_min = max(0, c_min - 1)
        c_max = min(binary.shape[1] - 1, c_max + 1)

        cropped = binary[r_min : r_max + 1, c_min : c_max + 1]
        bbox = (int(c_min), int(r_min), int(c_max), int(r_max))

        return bbox, cropped

    def _scale_to_digit_size(self, cropped: np.ndarray) -> np.ndarray:
        """
        Resize the digit so its largest dimension equals ``self.digit_size``
        while preserving the aspect ratio.

        MNIST digits occupy approximately 20×20 px inside the 28×28 frame.
        We use INTER_AREA for downsampling (anti-aliasing) and INTER_LINEAR
        for upsampling (sharper edges while maintaining smoothness).
        """
        h, w = cropped.shape

        if h == 0 or w == 0:
            return np.zeros((self.digit_size, self.digit_size), dtype=np.uint8)

        scale = self.digit_size / max(h, w)
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        scaled = cv2.resize(cropped, (new_w, new_h), interpolation=interp)

        # Normalize to [0, 255] after interpolation
        scaled = np.clip(scaled, 0, 255).astype(np.uint8)

        return scaled

    def _center_on_canvas(self, scaled: np.ndarray) -> np.ndarray:
        """
        Place the scaled digit on a ``target_size × target_size`` black canvas
        using center-of-mass (CoM) alignment — the same method used to
        generate the original MNIST dataset.

        Steps
        -----
        1. Compute CoM of the scaled digit.
        2. Compute the desired CoM position (canvas centre = 14, 14 for 28×28).
        3. Calculate the translation offset.
        4. Apply affine transformation to centre the digit.
        """
        canvas_centre = self.target_size / 2.0  # 14.0 for 28×28

        com_y, com_x = self._center_of_mass(scaled)

        # Calculate translation: target position minus current position
        # This moves the CoM directly to the canvas centre
        shift_x = canvas_centre - com_x
        shift_y = canvas_centre - com_y

        # Construct affine transformation matrix for translation
        warp_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])

        # Apply transformation to place digit on 28×28 canvas
        canvas = cv2.warpAffine(
            scaled,
            warp_matrix,
            (self.target_size, self.target_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        logger.debug(
            "CoM centering: current CoM=(%.1f, %.1f), target=(%.1f, %.1f), shift=(%.1f, %.1f)",
            com_x,
            com_y,
            canvas_centre,
            canvas_centre,
            shift_x,
            shift_y,
        )

        return canvas

    def _finalize(self, canvas: np.ndarray) -> np.ndarray:
        """
        Return the canvas as-is. The digit has already been anti-aliased by
        the interpolation method in _scale_to_digit_size() and by the
        blur-and-threshold in _threshold(). No additional smoothing is needed.
        """
        # No additional smoothing — preserve edge sharpness from interpolation
        return canvas

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _center_of_mass(img: np.ndarray) -> tuple[float, float]:
        """
        Return (row, col) centre of mass of pixel intensities.
        Falls back to geometric centre for blank images.
        """
        total = img.sum()
        if total == 0:
            h, w = img.shape
            return h / 2.0, w / 2.0

        rows = np.arange(img.shape[0], dtype=np.float64)
        cols = np.arange(img.shape[1], dtype=np.float64)
        com_row = float((rows[:, None] * img).sum() / total)
        com_col = float((cols[None, :] * img).sum() / total)
        return com_row, com_col
