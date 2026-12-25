"""Plot histories on a shared scale: one point per fitted candidate."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

COLORS = {"de": "#1665a7", "grid": "#cf7a29", "random": "#27856b"}


def plot_results(results, out_path):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for r in results:
        ax.plot(np.arange(1, len(r["history"])+1), r["history"], label=r["method"].upper(),
                color=COLORS[r["method"]], linewidth=2)
    ax.set(xlabel="Количество обученных моделей при подборе", ylabel="Лучший validation Average Precision",
           title="Credit Card Fraud: сходимость при одинаковом бюджете")
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_test_curves(y_test, probabilities, out_path):
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for method, probability in probabilities.items():
        precision, recall, _ = precision_recall_curve(y_test, probability)
        ax.plot(recall, precision, label=method.upper(), color=COLORS[method])
    ax.axhline(float(y_test.mean()), linestyle="--", color="gray", label="Доля fraud на тесте")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–Recall на независимом тесте", xlim=(0, 1), ylim=(0, 1.03))
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_metrics(results, out_path):
    rows = [[r["method"].upper(), str(r["evaluations"]), f'{r["score"]:.4f}',
             f'{r["test_metrics"]["ap"]:.4f}', f'{r["test_metrics"]["roc_auc"]:.4f}',
             f'{r["test_metrics"]["recall"]:.4f}', f'{r["search_seconds"]:.1f}'] for r in results]
    fig, ax = plt.subplots(figsize=(10, 2.8), layout="constrained")
    ax.axis("off")
    ax.set_title("Результаты выполненного запуска Credit Card Fraud", pad=15)
    table = ax.table(cellText=rows, colLabels=["Метод", "Наборов", "Val AP", "Test AP", "Test ROC AUC", "Recall @0.5", "Поиск, с"], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d9e0e8")
        if row == 0:
            cell.set_facecolor("#203b59")
            cell.get_text().set_color("white")
        elif row % 2:
            cell.set_facecolor("#eef3f8")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
