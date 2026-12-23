"""Draw overall system pipeline diagram (300 DPI) saved to outputs/figures/fig_pipeline.png."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_PATH = PROJECT_ROOT / "outputs" / "figures" / "fig_pipeline.png"


def draw_box(ax, x, y, w, h, title, subtitle, facecolor, edgecolor):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        x + w / 2,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.2,
        color="#374151",
    )


def main() -> None:
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 4.4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    ax.text(
        7.0,
        3.95,
        "SƠ ĐỒ PIPELINE NHẬN DẠNG LOÀI ĐỘNG VẬT TRONG ẢNH (ANIMALS-10)",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )

    stages = [
        (
            0.35,
            "1. Ảnh đầu vào",
            "BGR / RGB (H×W×C)\n10 lớp Animals-10",
            "#DBEAFE",
            "#1D4ED8",
        ),
        (
            3.05,
            "2. Tiền xử lý",
            "Bilateral + CLAHE (LAB)\nResize 224×224 + Norm\n(+Aug khi train)",
            "#DCFCE7",
            "#15803D",
        ),
        (
            5.85,
            "3. Trích đặc trưng",
            "CNN / Transfer Learning\n(SimpleCNN, MobileNetV2,\nResNet50, Improved)",
            "#FEF3C7",
            "#B45309",
        ),
        (
            8.75,
            "4. Softmax",
            "Fully Connected (10 lớp)\nTính xác suất p(y | x)",
            "#FCE7F3",
            "#BE185D",
        ),
        (
            11.35,
            "5. Đầu ra",
            "Nhãn loài (EN / VI)\n& Độ tin cậy Top-3\n(ngưỡng 'Không chắc chắn')",
            "#E0E7FF",
            "#4338CA",
        ),
    ]

    w_list = [2.15, 2.25, 2.35, 2.05, 2.30]
    y_box = 1.45
    h_box = 1.75

    for (x, title, sub, fc, ec), w in zip(stages, w_list):
        draw_box(ax, x, y_box, w, h_box, title, sub, fc, ec)

    for i in range(len(stages) - 1):
        x_start = stages[i][0] + w_list[i] + 0.04
        x_end = stages[i + 1][0] - 0.04
        arrow = FancyArrowPatch(
            (x_start, y_box + h_box / 2),
            (x_end, y_box + h_box / 2),
            arrowstyle="-|>,head_length=8,head_width=5",
            color="#334155",
            linewidth=2.0,
        )
        ax.add_patch(arrow)

    # Bottom branch: Baseline comparison note
    ax.text(
        7.0,
        0.72,
        "Nhánh đối chứng (Baseline truyền thống):  Ảnh đầu vào  →  Tiền xử lý (enhanced)  →  HOG + Color Histogram  →  SVM (models/hog_svm.joblib)",
        ha="center",
        va="center",
        fontsize=9.0,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.2),
    )

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIG_PATH}")


if __name__ == "__main__":
    main()
