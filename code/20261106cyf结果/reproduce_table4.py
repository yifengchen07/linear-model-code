"""Reproduce the original pooled probes from the reordered course arrays."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

LAYERS = (4, 8, 12, 16, 20, 24, 28)
CS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def project(train, target, d):
    scaler = StandardScaler()
    pca = PCA(n_components=d, random_state=0)
    fitted = pca.fit_transform(scaler.fit_transform(train))
    return fitted, pca.transform(scaler.transform(target))


def select_c(y, folds):
    predictions = np.empty((len(CS), len(y)))
    for i, c in enumerate(CS):
        for fit, validation, xf, xv in folds:
            clf = LogisticRegression(C=c, max_iter=3000).fit(xf, y[fit])
            predictions[i, validation] = clf.decision_function(xv)
    return max(zip(CS, predictions), key=lambda row: roc_auc_score(y, row[1]))[0]


def fit_original(train, y, test, d=128):
    splits = StratifiedKFold(5, shuffle=True, random_state=0).split(train, y)
    folds = []
    for fit, validation in splits:
        xf, xv = project(train[fit], train[validation], d)
        folds.append((fit, validation, xf, xv))
    c = select_c(y, folds)
    xf, xt = project(train, test, d)
    clf = LogisticRegression(C=c, max_iter=3000).fit(xf, y)
    return clf.decision_function(xt), c


def auc(score, positive, negative):
    keep = positive | negative
    return roc_auc_score(positive[keep], score[keep])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=here.parent)
    parser.add_argument("--out", type=Path, default=here / "Table4_复现.csv")
    args = parser.parse_args()

    hidden = args.data / "outputs_hidden" if (args.data / "outputs_hidden").is_dir() else args.data
    meta = pd.read_csv(args.data / "meta.csv", dtype={"sample_id": str})
    meta = meta.assign(row=np.arange(len(meta))).set_index("sample_id", verify_integrity=True)
    order = pd.read_csv(here / "原始导出顺序.csv", dtype={"sample_id": str})
    if set(order.sample_id) != set(meta.index) or not order.sample_id.is_unique:
        raise ValueError("原始导出顺序与 meta.csv 的样本 ID 不一致")
    ordered = meta.loc[order.sample_id]
    if not np.array_equal(ordered.y, order.label) or not np.array_equal(ordered.split, order.split):
        raise ValueError("原始导出顺序与 meta.csv 的标签或划分不一致")
    dev, test = (ordered.loc[ordered.split == split] for split in ("dev", "test"))
    expected = pd.read_csv(here / "Table4_原始参考.csv")
    rows = []
    for ref in expected.itertuples(index=False):
        x = np.load(hidden / ref.model / f"L{ref.layer}.npy", mmap_mode="r")
        score, c = fit_original(x[dev.row].astype(np.float32), dev.y.to_numpy(),
                                x[test.row].astype(np.float32))
        value = auc(score, test.subgroup.to_numpy() == "H", test.subgroup.to_numpy() == "T")
        rows.append((ref.model, ref.seed, ref.layer, value, ref.reference_auc,
                     value - ref.reference_auc, c, ref.reference_C))
        print(ref.model, ref.layer, f"{value:.6f} vs {ref.reference_auc:.6f}", c, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["model", "seed", "layer", "auc", "reference_auc", "difference",
                                "C", "reference_C"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
