"""Shared preprocessing module for training, evaluation, and Streamlit demo.

Supported modes:
    - "basic": Resize 224x224 + ImageNet Normalize
    - "basic_aug": "basic" + Augmentation (train split only)
    - "enhanced": Denoise (Bilateral/Gaussian) + CLAHE on L channel (LAB) + Resize + Normalize
    - "enhanced_aug": "enhanced" + Augmentation (train split only)

Input convention: BGR uint8 (OpenCV format). Always converts to 3-channel BGR,
applies spatial/color processing, and converts BGR -> RGB before ImageNet Normalize.
"""

from typing import Dict, Optional, Tuple
import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

VALID_MODES = ("basic", "basic_aug", "enhanced", "enhanced_aug")


def ensure_bgr_3ch(image: np.ndarray) -> np.ndarray:
    """Ensure input image is a 3-channel uint8 BGR array."""
    if image is None:
        raise ValueError("Input image is None.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3:
        if image.shape[2] == 1:
            return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if image.shape[2] == 3:
            return image
    raise ValueError(f"Unsupported image shape: {image.shape}")


def denoise_image(
    image_bgr: np.ndarray,
    method: str = "bilateral",
    d: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
    gaussian_ksize: Tuple[int, int] = (3, 3),
) -> np.ndarray:
    """Apply Bilateral or Gaussian denoising on a BGR image."""
    if method == "bilateral":
        return cv2.bilateralFilter(image_bgr, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    if method == "gaussian":
        return cv2.GaussianBlur(image_bgr, gaussian_ksize, 0)
    raise ValueError(f"Unknown denoise method: {method}. Choose 'bilateral' or 'gaussian'.")


def apply_clahe_lab(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE on the L (lightness) channel in LAB color space."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(l_ch)
    merged = cv2.merge((l_clahe, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def build_train_augmentation(img_size: int = 224):
    """Build Albumentations augmentation pipeline (Flip, Rotate, Brightness/Contrast)."""
    import albumentations as A

    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        ]
    )


def normalize_imagenet(image_rgb: np.ndarray) -> np.ndarray:
    """Scale uint8 RGB [0,255] to float32 [0,1] and normalize with ImageNet mean/std."""
    img = image_rgb.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img


def preprocess_with_steps(
    image_bgr: np.ndarray,
    img_size: int = 224,
    use_enhance: bool = True,
    denoise_method: str = "bilateral",
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> Dict[str, np.ndarray]:
    """Run preprocessing and return intermediate RGB uint8 images for visualization/demo.

    Returns dict with keys: "original", "denoised", "clahe", "resized".
    All returned images are 3-channel RGB uint8 arrays.
    """
    bgr = ensure_bgr_3ch(image_bgr)
    orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if use_enhance:
        denoised_bgr = denoise_image(bgr, method=denoise_method)
        clahe_bgr = apply_clahe_lab(
            denoised_bgr, clip_limit=clip_limit, tile_grid_size=tile_grid_size
        )
        resized_bgr = cv2.resize(clahe_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
        return {
            "original": orig_rgb,
            "denoised": cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2RGB),
            "clahe": cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB),
            "resized": cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB),
        }

    resized_bgr = cv2.resize(bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return {
        "original": orig_rgb,
        "denoised": orig_rgb.copy(),
        "clahe": orig_rgb.copy(),
        "resized": cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB),
    }


def preprocess_image(
    image_bgr: np.ndarray,
    mode: str = "enhanced",
    img_size: int = 224,
    is_train: bool = False,
    aug_pipeline: Optional[object] = None,
    denoise_method: str = "bilateral",
    return_chw: bool = True,
) -> np.ndarray:
    """Full preprocessing pipeline returning normalized float32 RGB array.

    Args:
        image_bgr: Input image in OpenCV BGR format (or grayscale/BGRA).
        mode: One of "basic", "basic_aug", "enhanced", "enhanced_aug".
        img_size: Output square resolution (default 224).
        is_train: Augmentation is applied ONLY when is_train=True and mode ends with "_aug".
        aug_pipeline: Optional pre-built Albumentations pipeline for efficiency.
        denoise_method: "bilateral" or "gaussian" (used when mode is enhanced/enhanced_aug).
        return_chw: If True, returns (3, H, W) tensor-ready numpy array; else (H, W, 3).
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Must be one of {VALID_MODES}.")

    use_enhance = mode.startswith("enhanced")
    use_aug = is_train and mode.endswith("_aug")

    bgr = ensure_bgr_3ch(image_bgr)

    if use_enhance:
        bgr = denoise_image(bgr, method=denoise_method)
        bgr = apply_clahe_lab(bgr)

    bgr = cv2.resize(bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if use_aug:
        if aug_pipeline is None:
            aug_pipeline = build_train_augmentation(img_size)
        rgb = aug_pipeline(image=rgb)["image"]

    norm = normalize_imagenet(rgb)
    if return_chw:
        return np.transpose(norm, (2, 0, 1)).astype(np.float32)
    return norm.astype(np.float32)


def preprocess_for_classical(
    image_bgr: np.ndarray,
    mode: str = "enhanced",
    img_size: int = 128,
    denoise_method: str = "bilateral",
) -> np.ndarray:
    """Return preprocessed uint8 BGR image (no ImageNet norm) for HOG + Color Histogram baseline."""
    if mode not in ("basic", "enhanced"):
        raise ValueError("Classical mode must be 'basic' or 'enhanced'.")
    bgr = ensure_bgr_3ch(image_bgr)
    if mode == "enhanced":
        bgr = denoise_image(bgr, method=denoise_method)
        bgr = apply_clahe_lab(bgr)
    return cv2.resize(bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
