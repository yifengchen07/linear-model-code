"""仅用方向拟合部分建立 scaler、PCA、探针和操控向量。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class Direction:
    name: str
    layer: int
    unit: np.ndarray  # 原始 3584 维空间中的单位位移方向。
    mean: np.ndarray  # 拟合数据均值；投影擦除以它为中心。
    scale: float      # 沿此方向的拟合样本标准差，只用于定义位移长度。


def unit_vector(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("方向长度为零或含非有限数，不能用于干预。")
    return np.asarray(vector / norm, dtype=np.float32)


def fit_directions(meta, hidden_dir, fit_ids, layers, pca_dim=128, seed=20261201):
    """CV 折内重拟合 scaler/PCA，避免预处理偷看验证折。"""
    indices = meta.set_index("sample_id").index.get_indexer(fit_ids)
    if np.any(indices < 0) or not meta.iloc[indices].split.eq("dev").all():
        raise ValueError("方向只能由 dev 内指定的样本拟合。")
    rows = meta.iloc[indices]
    hard = rows.subgroup.isin(["H", "T"]).to_numpy()
    labels = rows.y.to_numpy()[hard]
    if np.bincount(labels, minlength=2).min() < 5:
        raise ValueError("H/T 数量不足以进行五折交叉验证。")
    result, models, diagnostics = {}, {}, []
    for layer in layers:
        source = np.load(Path(hidden_dir) / f"L{layer}.npy", mmap_mode="r")
        if source.ndim != 2 or len(source) != len(meta):
            raise ValueError(f"L{layer}.npy 与 meta.csv 行数不一致。")
        x = np.asarray(source[indices], dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("隐状态含 NaN/Inf。")
        min_cv_train = int(len(labels) * 0.8) - 1
        if not 1 <= pca_dim <= min(min_cv_train, x.shape[1]):
            raise ValueError("PCA 维数超过折内训练样本数；请显式减小 pca_dim。")
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_dim, svd_solver="randomized", random_state=seed)),
            ("probe", LogisticRegression(max_iter=3000, random_state=seed)),
        ])
        search = GridSearchCV(
            pipe, {"probe__C": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]},
            scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=seed),
            n_jobs=1, error_score="raise",  # 不用并发复制大矩阵，错误直接显示。
        )
        search.fit(x[hard], labels)
        fitted = search.best_estimator_
        scaler = fitted.named_steps["scaler"]
        pca = fitted.named_steps["pca"]
        probe = fitted.named_steps["probe"]
        w = probe.coef_[0]
        raw_weight = (pca.components_.T @ w) / scaler.scale_
        raw_bias = (
            probe.intercept_[0] - raw_weight @ scaler.mean_
            - w @ (pca.components_ @ pca.mean_)
        )
        np.testing.assert_allclose(
            fitted.decision_function(x), x @ raw_weight + raw_bias,
            rtol=1e-6, atol=1e-6,  # 检查写回原空间后，评分规则完全相同。
        )
        vectors = {
            "mean_difference": x[rows.subgroup.eq("H")].mean(0) - x[rows.subgroup.eq("T")].mean(0),
            "probe_gradient": raw_weight,  # 原空间欧氏度量下，使探针分数上升的方向。
            "probe_pca_push": (pca.components_.T @ w) * scaler.scale_,
        }  # 第三个候选是把 PCA 位移映回原空间，作为可选扩展。
        for name, vector in vectors.items():
            unit = unit_vector(vector)
            scale = float(np.std(x @ unit, ddof=1))
            if scale <= 0:
                raise ValueError("方向上的标准差为零。")
            result[(layer, name)] = Direction(name, layer, unit, x.mean(0).astype(np.float32), scale)
        models[layer] = fitted
        diagnostics.append({
            "layer": layer, "fit_all": len(x), "fit_H": int((labels == 1).sum()),
            "fit_T": int((labels == 0).sum()), "selected_C": search.best_params_["probe__C"],
            "cv_auc": search.best_score_, "pca_dim": pca_dim,
            "mean_probe_cosine": float(
                result[(layer, "mean_difference")].unit @ result[(layer, "probe_gradient")].unit
            ),
        })
    return result, models, diagnostics


def random_controls(direction, count=3, seed=20261201):
    """共用目标方向的 scale，保证相同 alpha 下欧氏位移长度相同。"""
    rng = np.random.default_rng(seed + direction.layer)
    return [
        Direction(
            f"random_{i}", direction.layer, unit_vector(rng.normal(size=len(direction.unit))),
            direction.mean.copy(), direction.scale,
        )
        for i in range(count)
    ]
