"""EDA, data cleaning (corrupt + duplicate removal), and Stratified 70/15/15 split for Animals-10."""

import hashlib
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw-img"
SPLITS_PATH = PROJECT_ROOT / "data" / "splits.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Map 10 Italian class names -> (English, Vietnamese, description)
LABEL_MAP: Dict[str, Dict[str, str]] = {
    "cane": {
        "en": "dog",
        "vi": "Chó",
        "desc": "Động vật có vú thuần hóa thuộc họ Chó (Canidae), đa dạng giống loài và tư thế.",
    },
    "cavallo": {
        "en": "horse",
        "vi": "Ngựa",
        "desc": "Động vật guốc lẻ thân cao, bờm dài, thường chụp ngoài đồng cỏ hoặc trường đua.",
    },
    "elefante": {
        "en": "elephant",
        "vi": "Voi",
        "desc": "Động vật trên cạn lớn nhất, đặc trưng bởi vòi dài, ngà và đôi tai lớn.",
    },
    "farfalla": {
        "en": "butterfly",
        "vi": "Bướm",
        "desc": "Côn trùng có hai cặp cánh rộng nhiều họa tiết màu sắc, thường đậu trên hoa.",
    },
    "gallina": {
        "en": "chicken",
        "vi": "Gà",
        "desc": "Gia cầm có mào đỏ, mỏ ngắn, thân phủ lông vũ, hay xuất hiện ở sân vườn/nông trại.",
    },
    "gatto": {
        "en": "cat",
        "vi": "Mèo",
        "desc": "Động vật có vú nhỏ họ Mèo (Felidae), tai nhọn, mắt lớn, ria dài.",
    },
    "mucca": {
        "en": "cow",
        "vi": "Bò",
        "desc": "Gia súc lớn thân hình vạm vỡ, có sừng/đốm lông, thường ở bãi cỏ hoặc chuồng trại.",
    },
    "pecora": {
        "en": "sheep",
        "vi": "Cừu",
        "desc": "Động vật nhai lại có bộ lông len xoăn dày màu trắng, xám hoặc nâu nhạt.",
    },
    "ragno": {
        "en": "spider",
        "vi": "Nhện",
        "desc": "Động vật chân khớp có 8 chân, thường chụp cận cảnh trên mạng nhện hoặc nền lá.",
    },
    "scoiattolo": {
        "en": "squirrel",
        "vi": "Sóc",
        "desc": "Động vật gặm nhấm nhỏ, đuôi xù dài, thường bám trên cành cây hoặc thảm cỏ.",
    },
}

CLASS_ORDER = sorted(LABEL_MAP.keys())
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_ORDER)}


def file_md5(path: Path, chunk_size: int = 65536) -> str:
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def mode_to_channels(mode: str) -> int:
    mapping = {"1": 1, "L": 1, "LA": 2, "P": 1, "RGB": 3, "YCbCr": 3, "LAB": 3, "HSV": 3, "RGBA": 4, "CMYK": 4}
    return mapping.get(mode, len(mode))


def scan_and_clean() -> tuple[pd.DataFrame, dict]:
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {RAW_DIR}\n"
            "Please download Kaggle Animals-10 and extract 10 class folders into data/raw-img/."
        )

    records: List[dict] = []
    seen_hashes = set()
    n_total_scanned = 0
    n_corrupt = 0
    n_duplicate = 0
    n_unknown_class = 0
    duplicate_examples: List[str] = []
    corrupt_examples: List[str] = []

    for class_dir in sorted(RAW_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        label_it = class_dir.name.strip().lower()
        if label_it not in LABEL_MAP:
            n_unknown_class += 1
            print(f"[WARN] Skipping unknown folder: {class_dir.name}")
            continue

        class_files = [
            p for p in sorted(class_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        print(f"  [{label_it}] scanning {len(class_files)} files...", flush=True)

        for img_path in class_files:
            n_total_scanned += 1

            # Check duplicate by raw file MD5 hash first (fast)
            try:
                digest = file_md5(img_path)
            except OSError:
                n_corrupt += 1
                corrupt_examples.append(str(img_path.relative_to(PROJECT_ROOT)))
                continue

            if digest in seen_hashes:
                n_duplicate += 1
                if len(duplicate_examples) < 10:
                    duplicate_examples.append(str(img_path.relative_to(PROJECT_ROOT)))
                continue

            # Verify image integrity and extract metadata
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    im = ImageOps.exif_transpose(im)
                    width, height = im.size
                    channels = mode_to_channels(im.mode)
                    ext = img_path.suffix.lower().lstrip(".")
                if width <= 0 or height <= 0:
                    raise ValueError("Invalid image dimensions.")
            except Exception:
                n_corrupt += 1
                if len(corrupt_examples) < 10:
                    corrupt_examples.append(str(img_path.relative_to(PROJECT_ROOT)))
                continue

            seen_hashes.add(digest)
            info = LABEL_MAP[label_it]
            records.append(
                {
                    "filepath": img_path.relative_to(PROJECT_ROOT).as_posix(),
                    "ext": ext,
                    "width": int(width),
                    "height": int(height),
                    "channels": int(channels),
                    "label_it": label_it,
                    "label_en": info["en"],
                    "label_vi": info["vi"],
                    "class_id": CLASS_TO_ID[label_it],
                }
            )

    df = pd.DataFrame(records)
    cleaning_summary = {
        "source": "Kaggle Animals-10 (https://www.kaggle.com/datasets/alessiocorrado99/animals10)",
        "total_scanned": n_total_scanned,
        "corrupt_removed": n_corrupt,
        "duplicate_removed": n_duplicate,
        "unknown_class_dirs_skipped": n_unknown_class,
        "total_valid_unique": len(df),
        "corrupt_examples": corrupt_examples,
        "duplicate_examples": duplicate_examples,
    }
    return df, cleaning_summary


def stratified_split(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["class_id"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["class_id"], random_state=seed
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    out = pd.concat([train_df, val_df, test_df], ignore_index=True)
    return out[
        [
            "filepath",
            "ext",
            "width",
            "height",
            "channels",
            "label_it",
            "label_en",
            "label_vi",
            "class_id",
            "split",
        ]
    ]


def plot_dataset_samples(df: pd.DataFrame, out_path: Path, samples_per_class: int = 3) -> None:
    fig, axes = plt.subplots(len(CLASS_ORDER), samples_per_class, figsize=(samples_per_class * 2.8, len(CLASS_ORDER) * 2.0))
    for r, label_it in enumerate(CLASS_ORDER):
        sub = df[df["label_it"] == label_it].sample(
            n=min(samples_per_class, (df["label_it"] == label_it).sum()), random_state=42
        )
        info = LABEL_MAP[label_it]
        for c in range(samples_per_class):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(sub):
                fp = PROJECT_ROOT / sub.iloc[c]["filepath"]
                with Image.open(fp) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    ax.imshow(im)
            if c == 0:
                ax.set_title(f"{label_it} / {info['en']} ({info['vi']})", fontsize=9.5, loc="left", fontweight="bold")
    plt.suptitle("Mẫu ảnh đại diện 10 lớp trong bộ dữ liệu Animals-10", fontsize=13, fontweight="bold", y=1.002)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_class_distribution(df: pd.DataFrame, out_path: Path) -> None:
    counts = (
        df.groupby(["label_en", "label_vi", "split"])
        .size()
        .reset_index(name="count")
    )
    counts["label"] = counts["label_en"] + " (" + counts["label_vi"] + ")"
    pivot = counts.pivot(index="label", columns="split", values="count").fillna(0)
    for col in ["train", "val", "test"]:
        if col not in pivot.columns:
            pivot[col] = 0
    pivot = pivot[["train", "val", "test"]]
    pivot["total"] = pivot.sum(axis=1)
    pivot = pivot.sort_values("total", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(pivot))
    ax.barh(y, pivot["train"], color="#1f77b4", label="Train (70%)")
    ax.barh(y, pivot["val"], left=pivot["train"], color="#ff7f0e", label="Val (15%)")
    ax.barh(y, pivot["test"], left=pivot["train"] + pivot["val"], color="#2ca02c", label="Test (15%)")

    for i, total in enumerate(pivot["total"]):
        ax.text(total + 30, i, f"{int(total)}", va="center", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(pivot.index, fontsize=9.5)
    ax.set_xlabel("Số lượng ảnh", fontsize=10.5)
    ax.set_title("Phân bố số lượng ảnh theo 10 lớp và tập Train / Val / Test", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_image_sizes(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sample = df if len(df) <= 5000 else df.sample(5000, random_state=42)

    sns.scatterplot(data=sample, x="width", y="height", alpha=0.35, s=14, ax=axes[0], color="#1f77b4")
    axes[0].set_title("Phân bố kích thước Width x Height", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Height (px)")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    aspect = (df["width"] / df["height"]).clip(0, 4)
    sns.histplot(aspect, bins=40, kde=True, color="#2ca02c", ax=axes[1])
    axes[1].axvline(1.0, color="red", linestyle="--", linewidth=1.2, label="Tỷ lệ 1:1")
    axes[1].set_title("Phân bố tỷ lệ khung hình (Width / Height)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Aspect Ratio")
    axes[1].set_ylabel("Số lượng ảnh")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Scanning and cleaning dataset at:", RAW_DIR)
    df, summary = scan_and_clean()
    if df.empty:
        raise RuntimeError("No valid images found in data/raw-img/.")

    df_split = stratified_split(df, seed=42)
    df_split.to_csv(SPLITS_PATH, index=False, encoding="utf-8-sig")

    summary["label_map"] = LABEL_MAP
    summary["formats"] = df_split["ext"].value_counts().to_dict()
    summary["channels"] = {str(k): int(v) for k, v in df_split["channels"].value_counts().to_dict().items()}
    summary["width_stats"] = {
        "min": int(df_split["width"].min()),
        "median": float(df_split["width"].median()),
        "mean": round(float(df_split["width"].mean()), 2),
        "max": int(df_split["width"].max()),
    }
    summary["height_stats"] = {
        "min": int(df_split["height"].min()),
        "median": float(df_split["height"].median()),
        "mean": round(float(df_split["height"].mean()), 2),
        "max": int(df_split["height"].max()),
    }
    summary["per_class_counts"] = df_split["label_it"].value_counts().sort_index().to_dict()
    summary["split_counts"] = df_split["split"].value_counts().to_dict()

    with open(METRICS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_dataset_samples(df_split, FIG_DIR / "fig_dataset_samples.png")
    plot_class_distribution(df_split, FIG_DIR / "fig_class_distribution.png")
    plot_image_sizes(df_split, FIG_DIR / "fig_image_sizes.png")

    print("\n=== EDA SUMMARY ===")
    print(f"Total scanned     : {summary['total_scanned']}")
    print(f"Corrupt removed   : {summary['corrupt_removed']}")
    print(f"Duplicate removed : {summary['duplicate_removed']}")
    print(f"Valid & unique    : {summary['total_valid_unique']}")
    print(f"Split counts      : {summary['split_counts']}")
    print(f"Formats           : {summary['formats']}")
    print(f"Channels          : {summary['channels']}")
    print(f"Saved splits to   : {SPLITS_PATH}")
    print(f"Saved figures to  : {FIG_DIR}")


if __name__ == "__main__":
    main()
