import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paths import RESULTS_DIR

METRICS_FILE = os.path.join(RESULTS_DIR, "metrics.csv")
LABELS = {"lfw": "LFW (reference)", "cfp_ff": "CFP-FF", "celeba": "CelebA", "vggface2": "VGGFace2"}
COLORS = ["#a3a19b", "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1", "#d1495b"]


def load_metrics():
    if os.path.exists(METRICS_FILE):
        return pd.read_csv(METRICS_FILE)
    return pd.DataFrame()


def save_metrics(rows, model, detector):
    df = load_metrics()
    if not df.empty:
        df = df[~((df["model"] == model) & (df["detector"] == detector))]
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df.to_csv(METRICS_FILE, index=False)


def accuracy_table(df, datasets):
    models = list(dict.fromkeys(df["model"]))
    return df.pivot_table(index="model", columns="dataset", values="accuracy").reindex(index=models, columns=datasets)


# Etapa 4: tabela e gráfico
def build_report(datasets):
    df = load_metrics()
    datasets = [d for d in datasets if d in set(df["dataset"])]
    table = accuracy_table(df, datasets)
    _write_table(table, datasets)
    _plot(table, datasets)
    return table


def _write_table(table, datasets):
    lines = ["| Model | " + " | ".join(LABELS.get(d, d) for d in datasets) + " |",
             "|---|" + "---|" * len(datasets)]
    for model, row in table.iterrows():
        cells = []
        for d in datasets:
            value = row[d]
            if np.isnan(value):
                cells.append("-")
            elif d != "lfw" and "lfw" in datasets:
                cells.append(f"{value:.2f} ({value - row['lfw']:+.2f})")
            else:
                cells.append(f"{value:.2f}")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    with open(os.path.join(RESULTS_DIR, "table.md"), "w") as f:
        f.write("Accuracy (%), only pairs with a detected face. In parentheses: difference to LFW.\n\n")
        f.write("\n".join(lines) + "\n")


def _plot(table, datasets):
    models = list(table.index)
    fig, ax = plt.subplots(figsize=(max(7, 1.9 * len(models) + 2), 4.2), dpi=200)
    width = 0.8 / len(datasets)
    for j, d in enumerate(datasets):
        xs = np.arange(len(models)) - 0.4 + width * (j + 0.5)
        ax.bar(xs, table[d], width=width - 0.02, color=COLORS[j % len(COLORS)],
               label=LABELS.get(d, d), edgecolor="white", linewidth=0.6)
        for x, v in zip(xs, table[d]):
            if not np.isnan(v):
                ax.text(x, v, f"{v + 1e-9:.1f}", ha="center", va="bottom", fontsize=6.5, color="#52514e")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(max(0, np.nanmin(table.values) - 8), 100.5)
    ax.yaxis.grid(True, color="#e6e4df", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.set_title("Face verification accuracy by model and dataset (LFW protocol, 10 folds)", loc="left", pad=26)
    ax.legend(ncol=len(datasets), loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "accuracy.png"), facecolor="white")
    plt.close(fig)
