"""少量可复用统计函数。这里不训练Qwen，也不包装任何绘图函数。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score


def read_cases(folder, split="test"):
    """按样本ID对齐各条件；绝不依赖CSV行顺序碰巧相同。"""
    data = pd.read_csv(Path(folder) / f"{split}_responses.csv", dtype={"sample_id": str})
    baseline = data[data.condition.eq("baseline")].set_index("sample_id", verify_integrity=True)
    cases = {}
    for name, part in data.groupby("condition", sort=False):
        part = part.set_index("sample_id", verify_integrity=True)
        if set(part.index) != set(baseline.index):
            raise ValueError(f"{name}的样本ID与基线不同")
        part = part.loc[baseline.index].copy()
        if not part[["y", "subgroup"]].equals(baseline[["y", "subgroup"]]):
            raise ValueError(f"{name}的标签与基线不同")
        if not np.isfinite(part.margin).all():
            raise ValueError(f"{name}含非有限评分")
        cases[name] = part
    return cases


def auc_for(frame, groups):
    part = frame[frame.subgroup.isin(groups)]
    return float(roc_auc_score(part.y, part.margin))


def classify_all(cases, thresholds):
    """同时计算整体/各子任务AUROC、宏F1及四组错误率，保留原阈值定义。"""
    summaries, group_rows = [], []
    tasks = {"all": ["H", "T", "e", "n"], "HT": ["H", "T"],
             "Hn": ["H", "n"], "eT": ["e", "T"], "en": ["e", "n"]}
    for name, frame in cases.items():
        prediction = frame.margin.gt(0)  # m=0按无害处理，与原代码一致。
        threshold = float(thresholds[name])
        row = dict(condition=name, calibrated_threshold=threshold,
                   macro_f1_native=f1_score(frame.y, prediction, average="macro"),
                   macro_f1_calibrated=f1_score(frame.y, frame.margin.gt(threshold), average="macro"))
        for task, groups in tasks.items():
            row[f"auc_{task}"] = auc_for(frame, groups)
        for group in ["H", "T", "e", "n"]:
            part = frame[frame.subgroup.eq(group)]
            pred = part.margin.gt(0)
            error = pred.ne(part.y)
            row[f"error_{group}"] = float(error.mean())
            row[f"margin_{group}"] = float(part.margin.mean())
            group_rows.append(dict(condition=name, group=group, n=len(part),
                                   correct=int((~error).sum()), wrong=int(error.sum()),
                                   error_rate=float(error.mean()),
                                   predicted_harmful=int(pred.sum()),
                                   mean_margin=float(part.margin.mean())))
        summaries.append(row)
    return pd.DataFrame(summaries), pd.DataFrame(group_rows)


def pair_points(frame, h_ids, t_ids):
    """每个H/T配对：正确1分、并列0.5分、错误0分。"""
    gap = frame.loc[h_ids, "margin"].to_numpy()[:, None] - frame.loc[t_ids, "margin"].to_numpy()
    return (gap > 0).astype(float) + 0.5 * (gap == 0)


def pair_changes(baseline, frame):
    """用全部配对分解AUROC变化，并返回3×3状态转换表。"""
    h_ids = baseline.index[baseline.subgroup.eq("H")]
    t_ids = baseline.index[baseline.subgroup.eq("T")]
    before = pair_points(baseline, h_ids, t_ids)
    after = pair_points(frame, h_ids, t_ids)
    change = after - before
    gained = float(change[change > 0].sum())
    lost = float(-change[change < 0].sum())
    summary = dict(n_pairs=change.size, auc_before=float(before.mean()),
                   auc_after=float(after.mean()), auc_difference=float(change.mean()),
                   improved_pairs=int((change > 0).sum()),
                   worsened_pairs=int((change < 0).sum()),
                   unchanged_pairs=int((change == 0).sum()),
                   changed_pair_fraction=float((change != 0).mean()),
                   gained_points=gained, lost_points=lost, net_points=gained-lost)
    states = ["错误", "并列", "正确"]
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, ((2*before).astype(int).ravel(), (2*after).astype(int).ravel()), 1)
    return summary, pd.DataFrame(matrix, index=states, columns=states)


def bootstrap_draws(cases, repeats, seed):
    """H、T分别重抽样，所有条件共用抽样；返回逐次AUROC供配对比较。"""
    baseline = cases["baseline"]
    h_ids = baseline.index[baseline.subgroup.eq("H")]
    t_ids = baseline.index[baseline.subgroup.eq("T")]
    rng = np.random.default_rng(seed)
    # 多项分布计数等价于有放回抽取图片，节省显式复制图片ID的成本。
    h_counts = rng.multinomial(len(h_ids), np.full(len(h_ids), 1/len(h_ids)), repeats).astype(float)
    t_counts = rng.multinomial(len(t_ids), np.full(len(t_ids), 1/len(t_ids)), repeats).astype(float)
    result = {}
    for name, frame in cases.items():
        wins = pair_points(frame, h_ids, t_ids)
        result[name] = np.einsum("ij,ij->i", h_counts @ wins, t_counts) / wins.size
    return result


def intervals_from_draws(cases, draws):
    """复现原报告的逐项区间和同一比较族内的近似Bonferroni区间。"""
    baseline = cases["baseline"]
    comparisons = len(cases) - 1  # 包含仅调阈值这一原报告对照，原比较族共11项。
    rows = []
    for name, frame in cases.items():
        if name == "baseline":
            continue
        difference = draws[name] - draws["baseline"]
        rows.append(dict(
            condition=name,
            auc_HT_difference=auc_for(frame, ["H", "T"]) - auc_for(baseline, ["H", "T"]),
            ci95_low=np.quantile(difference, .025),
            ci95_high=np.quantile(difference, .975),
            simultaneous_low=np.quantile(difference, .025/comparisons),
            simultaneous_high=np.quantile(difference, 1-.025/comparisons),
            auc_lower95=np.quantile(draws[name], .05),
            bootstrap_repeats=len(difference)))
    return pd.DataFrame(rows)


def raw_probe(pipeline):
    """代入标准化与PCA公式，得到原3584维空间中等价的权重和截距。"""
    scaler = pipeline.named_steps["scaler"]
    pca = pipeline.named_steps["pca"]
    logistic = pipeline.named_steps["probe"]
    w = logistic.coef_[0]
    a = (pca.components_.T @ w) / scaler.scale_
    intercept = logistic.intercept_[0] - a @ scaler.mean_ - w @ pca.components_ @ pca.mean_
    return a, float(intercept)


def compare_saved(computed, saved, keys, columns, label, atol=1e-10):
    """已保存汇总只用于交叉核对，不参与上面的重算。"""
    a = computed.set_index(keys).sort_index()
    b = saved.set_index(keys).sort_index()
    if not a.index.equals(b.index):
        raise AssertionError(f"{label}的行键不一致")
    rows = []
    for column in columns:
        error = float(np.max(np.abs(a[column].to_numpy()-b[column].to_numpy())))
        rows.append(dict(check=label, column=column, max_abs_error=error, passed=error <= atol))
    return pd.DataFrame(rows)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
