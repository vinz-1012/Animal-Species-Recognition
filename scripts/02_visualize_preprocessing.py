"""Generate preprocessing and augmentation visualization figures (300 DPI)."""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import build_train_augmentation, ensure_bgr_3ch, preprocess_with_steps

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"


def pick_sample_rows(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    train_df = df[df["split"] == "train"]
    classes = sorted(train_df["label_it"].unique())[:n]
    rows = [train_df[train_df["label_it"] == c].iloc[0] for c in classes]
    return pd.DataFrame(rows)


def make_preprocessing_steps_fig(rows: pd.DataFrame, out_path: Path) -> None:
    col_titles = [
        ("original", "1. Ảnh gốc (RGB)"),
        ("denoised", "2. Khử nhiễu (Bilateral)"),
        ("clahe", "3. CLAHE kênh L (LAB)"),
        ("resized", "4. Resize 224×224"),
    ]
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 4, figsize=(13, 3.3 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for r_idx, (_, row) in enumerate(rows.iterrows()):
        img_bgr = cv2.imread(str(PROJECT_ROOT / row["filepath"]))
        steps = preprocess_with_steps(img_bgr, img_size=224, use_enhance=True)
        for c_idx, (key, title) in enumerate(col_titles):
            ax = axes[r_idx, c_idx]
            ax.imshow(steps[key])
            if r_idx == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{row['label_en']} ({row['label_vi']})", fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("Các bước tiền xử lý ảnh đầu vào (enhanced pipeline)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def make_augmentation_samples_fig(row: pd.Series, out_path: Path, n_samples: int = 7) -> None:
    img_bgr = cv2.imread(str(PROJECT_ROOT / row["filepath"]))
    img_bgr = ensure_bgr_3ch(img_bgr)
    steps = preprocess_with_steps(img_bgr, img_size=224, use_enhance=True)
    base_rgb = steps["resized"]

    aug = build_train_augmentation(img_size=224)
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.4))
    axes_flat = axes.flat

    axes_flat[0].imshow(base_rgb)
    axes_flat[0].set_title("Ảnh sau enhanced (Gốc)", fontsize=10, fontweight="bold")
    axes_flat[0].axis("off")

    for i in range(1, n_samples + 1):
        aug_rgb = aug(image=base_rgb)["image"]
        axes_flat[i].imshow(aug_rgb)
        axes_flat[i].set_title(f"Mẫu Augmentation #{i}", fontsize=10)
        axes_flat[i].axis("off")

    plt.suptitle(
        f"Minh họa Data Augmentation (Flip, Rotate ±15°, Brightness/Contrast) – Lớp: {row['label_en']} ({row['label_vi']})",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(
            f"{SPLITS_PATH} not found. Run scripts/01_eda_and_split.py first."
        )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SPLITS_PATH)
    rows = pick_sample_rows(df, n=3)

    out_steps = FIG_DIR / "fig_preprocessing_steps.png"
    out_aug = FIG_DIR / "fig_augmentation_samples.png"
    make_preprocessing_steps_fig(rows, out_steps)
    make_augmentation_samples_fig(rows.iloc[0], out_aug)

    print(f"Saved: {out_steps}")
    print(f"Saved: {out_aug}")


if __name__ == "__main__":
    main()
