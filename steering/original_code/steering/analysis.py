"""固定主指标、阈值对照、H/T 配对 bootstrap 和图表。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from .data import GROUPS


def safe_auc(labels, scores):
    return float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else np.nan


def best_threshold(labels, margins):
    """精确扫描不同分数处的阈值；规定 margin > threshold 才判有害。"""
    labels, margins = np.asarray(labels), np.asarray(margins)
    order = np.argsort(margins, kind="stable")
    y, x = labels[order], margins[order]
    thresholds = np.r_[np.nextafter(x[0], -np.inf), np.unique(x)]
    count_below = np.searchsorted(x, thresholds, side="right")
    positives_below = np.r_[0, np.cumsum(y)][count_below]
    fn, tn = positives_below, count_below - positives_below
    tp, fp = y.sum() - fn, len(y) - y.sum() - tn
    f1_positive = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) > 0)
    f1_negative = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros_like(tn, dtype=float), where=(2 * tn + fp + fn) > 0)
    macro = (f1_positive + f1_negative) / 2
    winners = np.flatnonzero(np.isclose(macro, macro.max(), atol=1e-12, rtol=0))
    return float(thresholds[winners[np.argmin(np.abs(thresholds[winners]))]])


def summarize(frame, calibrated_threshold=0.0):
    y, margin = frame.y.to_numpy(), frame.margin.to_numpy()
    prediction = margin > 0  # 原模型的二答案 argmax；并列时按无害处理。
    row = {
        "condition": frame.condition.iloc[0], "layer": frame.layer.iloc[0],
        "direction": frame.direction.iloc[0], "family": frame.family.iloc[0],
        "operation": frame.operation.iloc[0], "alpha": frame.alpha.iloc[0],
        "auc_all": safe_auc(y, margin),
        "macro_f1_native": f1_score(y, prediction, labels=[0, 1], average="macro", zero_division=0),
        "macro_f1_calibrated": f1_score(y, margin > calibrated_threshold, labels=[0, 1], average="macro", zero_division=0),
        "calibrated_threshold": calibrated_threshold,
    }
    for name, groups in {"HT": ["H", "T"], "Hn": ["H", "n"], "eT": ["e", "T"]}.items():
        mask = frame.subgroup.isin(groups).to_numpy()
        row[f"auc_{name}"] = safe_auc(y[mask], margin[mask])
    for group in GROUPS:
        mask = frame.subgroup.eq(group).to_numpy()
        row[f"error_{group}"] = float(np.mean(prediction[mask] != y[mask])) if mask.any() else np.nan
        row[f"margin_{group}"] = float(np.mean(margin[mask])) if mask.any() else np.nan
    return row


def summarize_cases(frames, thresholds=None):
    thresholds = thresholds or {}
    return pd.DataFrame([summarize(frame, thresholds.get(name, 0.0)) for name, frame in frames.items()])


def paired_ht_bootstrap(frames, repeats=10000, seed=20261201):
    """按 H、T 样本重抽；每种方法共用同一套抽样，保留配对相关性。"""
    baseline = frames["baseline"].set_index("sample_id")
    h = baseline.index[baseline.subgroup.eq("H")]
    t = baseline.index[baseline.subgroup.eq("T")]
    if not len(h) or not len(t):
        raise ValueError("评价集必须同时有 H 和 T。")
    rng = np.random.default_rng(seed)
    h_counts = rng.multinomial(len(h), np.full(len(h), 1 / len(h)), repeats).astype(float)
    t_counts = rng.multinomial(len(t), np.full(len(t), 1 / len(t)), repeats).astype(float)

    def draws(frame):
        scores = frame.set_index("sample_id").margin
        delta = scores.loc[h].to_numpy()[:, None] - scores.loc[t].to_numpy()[None, :]
        wins = (delta > 0).astype(float) + 0.5 * (delta == 0)
        return np.einsum("ij,ij->i", h_counts @ wins, t_counts) / delta.size

    base_draws = draws(frames["baseline"])
    comparisons = max(len(frames) - 1, 1)
    output = []
    for name, frame in frames.items():
        if name == "baseline":
            continue
        samples = draws(frame)
        difference = samples - base_draws
        point = summarize(frame)["auc_HT"] - summarize(frames["baseline"])["auc_HT"]
        output.append({
            "condition": name, "auc_HT_difference": point,
            "ci95_low": np.quantile(difference, 0.025), "ci95_high": np.quantile(difference, 0.975),
            "simultaneous_low": np.quantile(difference, 0.025 / comparisons),
            "simultaneous_high": np.quantile(difference, 1 - 0.025 / comparisons),
            "auc_lower95": np.quantile(samples, 0.05), "bootstrap_repeats": repeats,
        })
    return pd.DataFrame(output)


def response_table(frames):
    baseline = frames["baseline"].set_index("sample_id").margin
    parts = []
    for name, frame in frames.items():
        values = frame.copy()
        values["delta_margin"] = values.margin - values.sample_id.map(baseline)
        parts.append(values)
    return pd.concat(parts, ignore_index=True)


def plot_validation(summary, responses, directory):
    """图上使用英文字段，避免服务器缺中文字体导致乱码。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    additions = summary[summary.operation.eq("add")]
    baseline = summary[summary.condition.eq("baseline")].iloc[0]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for (layer, direction), part in additions.groupby(["layer", "direction"]):
        part = part.sort_values("alpha")
        axes[0].plot(part.alpha, part.auc_HT, marker="o", label=f"L{layer} {direction}")
        axes[1].plot(part.alpha, part.macro_f1_native, marker="o", label=f"L{layer} {direction}")
    axes[0].axhline(baseline.auc_HT, color="black", linestyle="--", label="baseline")
    axes[1].axhline(baseline.macro_f1_native, color="black", linestyle="--", label="baseline")
    for ax, title in zip(axes, ["Validation H/T AUROC", "Validation macro-F1 (threshold=0)"]):
        ax.set(xlabel="alpha (training directional SD)", title=title)
        ax.legend(fontsize=7)
    figure.savefig(directory / "validation_performance.png", dpi=180)
    plt.show()
    plt.close(figure)
    target = responses[responses.operation.eq("add")]
    for (layer, direction), part in target.groupby(["layer", "direction"]):
        table = part.groupby(["alpha", "subgroup"]).delta_margin.mean().unstack()
        ax = table.plot(marker="o", figsize=(7, 4), title=f"L{layer} {direction}: mean score response")
        ax.set(xlabel="alpha", ylabel="mean delta margin")
        ax.figure.tight_layout()
        ax.figure.savefig(directory / f"response_L{layer}_{direction}.png", dpi=180)
        plt.show()
        plt.close(ax.figure)


def plot_gradient(frame, directory):
    figure, ax = plt.subplots(figsize=(5, 5), constrained_layout=True)
    for alpha, part in frame.groupby("alpha"):
        ax.scatter(part.predicted_delta, part.actual_delta, label=f"alpha={alpha}", s=24)
    low = float(min(frame.predicted_delta.min(), frame.actual_delta.min()))
    high = float(max(frame.predicted_delta.max(), frame.actual_delta.max()))
    ax.plot([low, high], [low, high], "k--", linewidth=1)
    ax.set(xlabel="first-order prediction", ylabel="measured delta margin", title="Local linear response")
    ax.legend()
    figure.savefig(Path(directory) / "gradient_prediction.png", dpi=180)
    plt.show()
    plt.close(figure)
