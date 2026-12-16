"""Run the course's H-versus-T probes on the exported hidden states."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, eigh, solve, solve_triangular
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from reproduce_table4 import LAYERS, auc, select_c

SEED = 20261106


def pooled_c(x, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    folds = [(fit, validation, x[fit], x[validation]) for fit, validation in cv.split(x, y)]
    return select_c(y, folds)


def fit_score(x, y, test):
    c = pooled_c(x, y)
    fit = LogisticRegression(C=c, max_iter=3000).fit(x, y)
    return fit.decision_function(test), c


def scatter(x):
    centered = x - x.mean(axis=0)
    return centered.T @ centered


def bootstrap_counts(rng, count, repeats):
    return rng.multinomial(count, np.full(count, 1 / count), size=repeats)


def auc_draws(score, h_test, t_test, h_counts, t_counts):
    delta = score[h_test, None] - score[None, t_test]
    wins = (delta > 0).astype(float) + 0.5 * (delta == 0)
    return np.einsum("ij,ij->i", h_counts @ wins, t_counts) / delta.size


def permuted_weights(groups, splits, repeats):
    rng = np.random.default_rng(SEED)
    n_h, n_t = groups.sum(), (~groups).sum()
    weights = np.full((repeats, len(groups)), -1.0 / n_t)
    for split in np.unique(splits):
        indices = np.flatnonzero(splits == split)
        count = groups[indices].sum()
        choices = np.argpartition(rng.random((repeats, len(indices))), count - 1, axis=1)[:, :count]
        np.put_along_axis(weights, indices[choices], 1.0 / n_h, axis=1)
    return weights


def fisher_diagnostics(z, groups, permutation):
    x = {g: z[groups == g] for g in ("e", "H", "n", "T")}
    means = {g: a.mean(axis=0) for g, a in x.items()}
    v = means["H"] - means["T"]
    delta1 = means["e"] - means["H"]
    delta0 = means["n"] - means["T"]
    nu = len(x["H"]) + len(x["T"]) - 2
    s_w = (scatter(x["H"]) + scatter(x["T"])) / nu

    directions = np.column_stack((v, delta1, delta0))
    squared = np.sum(directions * solve(s_w, directions, assume_a="pos"), axis=0)
    j, delta1_sq, delta0_sq = squared

    # J is strictly increasing in eta at fixed group sizes by Sherman-Morrison.
    ht = z[np.isin(groups, ("H", "T"))]
    chol = cholesky(scatter(ht), lower=True)
    projected = solve_triangular(chol, (ht - ht.mean(axis=0)).T, lower=True).T
    eta = np.linalg.norm(solve_triangular(chol, v, lower=True)) ** 2
    shuffled = permutation @ projected
    eta_null = np.einsum("ij,ij->i", shuffled, shuffled)
    p = (1 + np.count_nonzero(eta_null >= eta - 1e-12)) / (len(permutation) + 1)

    harm = np.isin(groups, ("H", "e"))
    # Denominator N for both terms gives the exact within-class decomposition.
    s_cls = (scatter(z[harm]) + scatter(z[~harm])) / len(z)
    s_sub = sum(scatter(a) for a in x.values()) / len(z)
    m = s_cls - s_sub
    eigen_m = eigh(m, s_w, eigvals_only=True)
    eigen_cls = eigh(s_cls, s_w, eigvals_only=True)
    return {
        "J": j, "p_perm": p, "delta1_sq": delta1_sq, "delta0_sq": delta0_sq,
        "delta1_over_J": delta1_sq / j,
        "M_relative_op": eigen_m[-1], "Scls_relative_op_error": np.max(np.abs(eigen_cls - 1)),
        "Scls_relative_min": eigen_cls[0], "Scls_relative_max": eigen_cls[-1],
    }


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def classification(p, lower):
    return np.select(
        [(p <= 0.05) & (lower > 0.5), p <= 0.05, lower > 0.5],
        ["置换检出且下界高于0.5", "仅置换检出", "仅排序下界高于0.5"],
        default="未检出",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=here.parent)
    parser.add_argument("--out", type=Path, default=here)
    parser.add_argument("--lora", default="Lora_seed42")
    parser.add_argument("--permutations", type=int, default=9999)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()

    meta = pd.read_csv(args.data / "meta.csv", dtype={"sample_id": str})
    hidden = args.data / "outputs_hidden" if (args.data / "outputs_hidden").is_dir() else args.data
    groups, split, y = (meta[col].to_numpy() for col in ("subgroup", "split", "y"))
    dev, test = split == "dev", split == "test"
    ht = np.isin(groups, ("H", "T"))
    h_test, t_test = groups[test] == "H", groups[test] == "T"
    rng = np.random.default_rng(SEED)
    hc = bootstrap_counts(rng, h_test.sum(), args.bootstrap)
    tc = bootstrap_counts(rng, t_test.sum(), args.bootstrap)
    permutation = permuted_weights(groups[ht] == "H", split[ht], args.permutations)
    rows = []

    for model in ("U", args.lora):
        head = np.load(hidden / model / "prob_1.npy")[test].astype(float)
        head_auc = auc(head, h_test, t_test)
        head_draws = auc_draws(head, h_test, t_test, hc, tc)
        for layer in LAYERS:
            x = np.load(hidden / model / f"L{layer}.npy").astype(np.float32)
            for d in (64, 128):
                for fit_on in ("all", "dev"):
                    fit_rows = np.ones(len(x), dtype=bool) if fit_on == "all" else dev
                    scaler = StandardScaler().fit(x[fit_rows])
                    pca = PCA(n_components=d, random_state=0)
                    x_scaled = scaler.transform(x)
                    z = np.empty((len(x), d), dtype=np.float64)
                    z[fit_rows] = pca.fit_transform(x_scaled[fit_rows])
                    if fit_on == "dev":
                        z[test] = pca.transform(x_scaled[test])
                    pool_score, pool_c = fit_score(z[dev], y[dev], z[test])
                    direct_score, direct_c = fit_score(z[dev & ht], y[dev & ht], z[test])
                    pool_auc = auc(pool_score, h_test, t_test)
                    direct_auc = auc(direct_score, h_test, t_test)
                    draws_pool = auc_draws(pool_score, h_test, t_test, hc, tc)
                    draws_direct = auc_draws(direct_score, h_test, t_test, hc, tc)
                    pool_ci = np.quantile(draws_direct - draws_pool, [0.025, 0.975])
                    head_ci = np.quantile(draws_direct - head_draws, [0.025, 0.975])
                    row = dict(
                        model=model, layer=layer, d=d, pca_fit=fit_on, A_pool=pool_auc, C_pool=pool_c,
                        A_ho=direct_auc, C_ho=direct_c, L95=np.quantile(draws_direct, 0.05),
                        L95_bonferroni=np.quantile(draws_direct, 0.05 / (4 * len(LAYERS))),
                        A_head=head_auc, diff_vs_pool=direct_auc - pool_auc,
                        diff_vs_pool_lo=pool_ci[0], diff_vs_pool_hi=pool_ci[1],
                        diff_vs_head=direct_auc - head_auc,
                        diff_vs_head_lo=head_ci[0], diff_vs_head_hi=head_ci[1],
                    )
                    if fit_on == "all":
                        row.update(fisher_diagnostics(z, groups, permutation))
                    rows.append(row)
                print(model, layer, d, f"AUC all/dev {rows[-2]['A_ho']:.4f}/{rows[-1]['A_ho']:.4f}",
                      f"p={rows[-2]['p_perm']:.4f}", flush=True)

    results = pd.DataFrame(rows)
    main = results.loc[results.pca_fit == "all"].drop(columns="pca_fit").copy()
    main["p_holm"] = holm(main.p_perm.to_numpy())
    main["classification"] = classification(main.p_perm, main.L95)
    sensitivity = results.loc[results.pca_fit == "dev"].dropna(axis=1, how="all")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    main.to_csv(out / "逐层结果.csv", index=False)
    sensitivity.to_csv(out / "仅dev拟合PCA_敏感性.csv", index=False)
    for split_name in ("dev", "test"):
        selected = split == split_name
        print(split_name, "AUC(-lex_score) on H/T:",
              auc(-meta.lex_score.to_numpy(), selected & (groups == "H"), selected & (groups == "T")))


if __name__ == "__main__":
    main()
