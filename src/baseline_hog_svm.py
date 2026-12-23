"""Classical baseline: HOG + Color Histogram + SVM on Animals-10 (mode='enhanced').

Outputs:
    - models/hog_svm.joblib
    - outputs/metrics/hog_svm.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import preprocess_for_classical

SPLITS_PATH = PROJECT_ROOT / "data" / "splits.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "hog_svm.joblib"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics" / "hog_svm.json"


def extract_features(image_bgr: np.ndarray, mode: str = "enhanced", img_size: int = 128) -> np.ndarray:
    """Extract concatenated HOG (grayscale) + HSV color histogram features."""
    prep_bgr = preprocess_for_classical(image_bgr, mode=mode, img_size=img_size)

    gray = cv2.cvtColor(prep_bgr, cv2.COLOR_BGR2GRAY)
    hog_feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    )

    hsv = cv2.cvtColor(prep_bgr, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
    color_feat = np.concatenate([hist_h, hist_s, hist_v]).astype(np.float32)
    color_sum = color_feat.sum()
    if color_sum > 0:
        color_feat /= color_sum

    return np.concatenate([hog_feat.astype(np.float32), color_feat])


def build_feature_matrix(df: pd.DataFrame, mode: str = "enhanced", img_size: int = 128):
    features = []
    labels = []
    for i, (_, row) in enumerate(df.iterrows(), 1):
        img_bgr = cv2.imread(str(PROJECT_ROOT / row["filepath"]))
        if img_bgr is None:
            continue
        feat = extract_features(img_bgr, mode=mode, img_size=img_size)
        features.append(feat)
        labels.append(int(row["class_id"]))
        if i % 1000 == 0 or i == len(df):
            print(f"  Extracted {i}/{len(df)} images")
    return np.vstack(features), np.array(labels, dtype=np.int64)


def measure_inference_speed(pipeline, df_test: pd.DataFrame, mode: str, img_size: int, n_samples: int = 200):
    sample_df = df_test.iloc[: min(n_samples, len(df_test))]
    imgs = []
    for _, row in sample_df.iterrows():
        im = cv2.imread(str(PROJECT_ROOT / row["filepath"]))
        if im is not None:
            imgs.append(im)

    # Warm-up
    for im in imgs[: min(10, len(imgs))]:
        feat = extract_features(im, mode=mode, img_size=img_size).reshape(1, -1)
        _ = pipeline.predict(feat)

    t0 = time.perf_counter()
    for im in imgs:
        feat = extract_features(im, mode=mode, img_size=img_size).reshape(1, -1)
        _ = pipeline.predict(feat)
    elapsed = time.perf_counter() - t0

    ms_per_img = (elapsed / len(imgs)) * 1000.0
    fps = len(imgs) / elapsed if elapsed > 0 else 0.0
    return ms_per_img, fps, len(imgs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HOG + Color Histogram + SVM baseline.")
    parser.add_argument("--mode", type=str, default="enhanced", choices=["basic", "enhanced"])
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--C", type=float, default=0.1)
    parser.add_argument("--max-train", type=int, default=0, help="0 = use full train split")
    parser.add_argument("--speed-samples", type=int, default=200)
    args = parser.parse_args()

    if not SPLITS_PATH.exists():
        raise FileNotFoundError(f"{SPLITS_PATH} not found. Run scripts/01_eda_and_split.py first.")

    df = pd.read_csv(SPLITS_PATH)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    if args.max_train > 0 and args.max_train < len(df_train):
        df_train = df_train.sample(n=args.max_train, random_state=42).reset_index(drop=True)

    class_names = (
        df[["class_id", "label_it", "label_en", "label_vi"]]
        .drop_duplicates()
        .sort_values("class_id")
        .to_dict(orient="records")
    )

    print(f"Extracting train features ({len(df_train)} images, mode={args.mode})...")
    t_feat_start = time.perf_counter()
    X_train, y_train = build_feature_matrix(df_train, mode=args.mode, img_size=args.img_size)
    print(f"Extracting test features ({len(df_test)} images, mode={args.mode})...")
    X_test, y_test = build_feature_matrix(df_test, mode=args.mode, img_size=args.img_size)
    feat_time_s = time.perf_counter() - t_feat_start

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", LinearSVC(C=args.C, max_iter=3000, random_state=42)),
        ]
    )

    print(f"Training LinearSVC (feature dim = {X_train.shape[1]}, C = {args.C})...")
    t_train_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time_s = time.perf_counter() - t_train_start

    y_pred = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)

    print("Measuring end-to-end CPU inference speed (batch=1)...")
    ms_per_img, fps, n_speed = measure_inference_speed(
        pipeline, df_test, mode=args.mode, img_size=args.img_size, n_samples=args.speed_samples
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "pipeline": pipeline,
        "mode": args.mode,
        "img_size": args.img_size,
        "classes": class_names,
    }
    joblib.dump(artifact, MODEL_PATH)

    metrics = {
        "model_name": "HOG_ColorHist_LinearSVM",
        "prep_mode": args.mode,
        "img_size": args.img_size,
        "feature_dim": int(X_train.shape[1]),
        "svm_C": args.C,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "accuracy": round(acc, 6),
        "macro_precision": round(float(prec), 6),
        "macro_recall": round(float(rec), 6),
        "macro_f1": round(float(f1), 6),
        "ms_per_image": round(float(ms_per_img), 3),
        "fps": round(float(fps), 2),
        "speed_eval_samples": int(n_speed),
        "feature_extract_time_s": round(float(feat_time_s), 2),
        "train_time_s": round(float(train_time_s), 2),
        "device": "CPU",
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n=== HOG + COLOR HISTOGRAM + SVM RESULTS ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved model to   : {MODEL_PATH}")
    print(f"Saved metrics to : {METRICS_PATH}")


if __name__ == "__main__":
    main()
