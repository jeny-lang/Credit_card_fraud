from pathlib import Path
import json
import logging
import platform
import joblib
import lightgbm
import pandas as pd
import sklearn
import yaml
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


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def save_results(payload, predictions, best_model, output):
    results = payload["results"]
    payload["environment"] = dict(
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        lightgbm=lightgbm.__version__, sklearn=sklearn.__version__,
        matplotlib=matplotlib.__version__, yaml=yaml.__version__)
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=json_default)
    (output / "results.json").write_text(text, encoding="utf-8")
    text = yaml.safe_dump(payload["config"], allow_unicode=True, sort_keys=False)
    (output / "config_used.yaml").write_text(text, encoding="utf-8")
    predictions.to_csv(output / "predictions.csv", index=False)
    rows = []
    for result in results:
        row = dict(method=result["method"], validation_ap=result["score"])
        row.update(result["test_metrics"])
        row.update(evaluations=result["evaluations"], search_seconds=result["search_seconds"])
        rows.append(row)
        logging_line = f"{result['method']}: validation AP {result['score']:.6f}; test {result['test_metrics']}"
        logging.info(logging_line)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "metrics.csv", index=False)
    joblib.dump(best_model, output / "best_model.joblib")
    probabilities = {result["method"]: predictions[result["method"]].to_numpy() for result in results}
    plot_results(results, output / "convergence.png")
    plot_test_curves(predictions["actual"], probabilities, output / "precision_recall.png")
    plot_metrics(results, output / "metrics.png")
    print("\nSelected using validation:", payload["selected_on_validation"])
    print(metrics.to_string(index=False))
    print("Artifacts:", output)
