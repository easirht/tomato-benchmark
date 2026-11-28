"""Image-level analysis of the main benchmark from the collected small files (CPU only, about 1-2 minutes).

    python scripts/analyze_benchmark.py --collected /kaggle/working/collected --out /kaggle/working/analysis

Outputs (CSV + printed summary)
  table_models.csv        mean +/- std and 95% CI (t, n = number of seeds) of test macro-F1, accuracy, balanced accuracy,
                          test errors, params, size, epochs, minutes per run (macro-F1 is recomputed from the saved
                          predictions and cross-checked against final_record.json)
  pairwise_tests.csv      all model pairs: seed-averaged macro-F1 difference, paired bootstrap over TEST IMAGES (95% CI, p),
                          Wilcoxon signed-rank on per-image mean error rate, both Holm-adjusted
  per_class_f1.csv        mean per-class F1 per model
  top_confusions.csv      most frequent (true -> predicted) errors, averaged over all runs
  hard_images.csv         images misclassified by many runs (candidates for label noise / ambiguous images)
  leakage_bins.csv        error rate vs max_sim_train (similarity of a test image to the closest TRAIN image)
  clean_subset.csv        macro-F1 on all test images vs on the subset with low max_sim_train
Honest limits: bootstrap resamples the 2,751 test images (captures test-sample variance); seed-to-seed variance is shown by the
std/CI and by the seed-level tests in PROJECT_PLAN 6j. Both views are needed. Nothing here is tuned on the test set.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------------- helpers
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m, run, adj = len(p), 0.0, np.empty(len(p))
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def confusion(y, p, k):
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def f1_from_conf(c):
    tp = np.diagonal(c, axis1=-2, axis2=-1).astype(float)
    fp, fn = c.sum(-2) - tp, c.sum(-1) - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)           # per-class F1 (last axis)


def boot_f1(y, p, idx, k):
    """Macro-F1 of every bootstrap resample (rows of idx)."""
    b = idx.shape[0]
    key = np.arange(b)[:, None] * k * k + y[idx] * k + p[idx]
    conf = np.bincount(key.ravel(), minlength=b * k * k).reshape(b, k, k)
    return f1_from_conf(conf).mean(1)


def load_runs(collected: Path):
    runs = []
    for d in sorted((collected / "runs").iterdir()):
        fr, tp = d / "final_record.json", d / "test_predictions.csv"
        if not (fr.exists() and tp.exists()):
            continue
        rec = json.loads(fr.read_text())
        if rec.get("exp_name") != "main_benchmark":
            continue
        t = pd.read_csv(tp, usecols=["image_id", "y_true", "y_pred"]).sort_values("image_id")
        runs.append({"model": rec["model"], "seed": int(rec["seed"]), "rec": rec, "ids": t.image_id.values,
                     "y": t.y_true.values.astype(int), "p": t.y_pred.values.astype(int)})
    assert runs, "no main_benchmark runs with test_predictions.csv found"
    for r in runs[1:]:
        assert np.array_equal(r["ids"], runs[0]["ids"]) and np.array_equal(r["y"], runs[0]["y"]), \
            "runs disagree on the test images/labels: they must all use the frozen split"
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collected", default="/kaggle/working/collected")
    ap.add_argument("--out", default="/kaggle/working/analysis")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345, help="seed of the bootstrap resampling only")
    a = ap.parse_args()
    col, out = Path(a.collected), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs(col)
    split = pd.read_csv(col / "split_v2.csv")
    names = split.drop_duplicates("label").sort_values("label").class_name.tolist()
    K = len(names)
    y = runs[0]["y"]
    ids = runs[0]["ids"]
    N = len(y)
    models = sorted({r["model"] for r in runs})
    by_model = {m: [r for r in runs if r["model"] == m] for m in models}
    print(f"{len(runs)} main_benchmark runs, {len(models)} models, {N} test images, {K} classes")
    print("seeds per model:", {m: len(v) for m, v in by_model.items()})

    # ---- per-run metrics recomputed from predictions + consistency check against the recorded value
    for r in runs:
        c = confusion(r["y"], r["p"], K)
        r["conf"] = c
        r["f1c"] = f1_from_conf(c)
        r["macro_f1"] = float(r["f1c"].mean())
        r["acc"] = float(np.trace(c) / c.sum())
        r["bal"] = float(np.mean(np.diagonal(c) / np.maximum(c.sum(1), 1)))
        r["err"] = (r["p"] != r["y"]).astype(float)
    worst = max(abs(r["macro_f1"] - float(r["rec"]["test_macro_f1"])) for r in runs)
    print(f"max |recomputed - recorded| test macro-F1 over all runs: {worst:.2e}  (should be ~1e-9)")

    # ---- table_models
    rows, tcrit = [], {}
    for m in models:
        rs = by_model[m]
        n = len(rs)
        f = np.array([r["macro_f1"] for r in rs])
        tc = stats.t.ppf(0.975, max(n - 1, 1))
        h = tc * f.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        rec = [r["rec"] for r in rs]
        rows.append({"model": m, "family": rec[0].get("family"), "n_seeds": n,
                     "test_macro_f1_mean": f.mean(), "test_macro_f1_std": f.std(ddof=1) if n > 1 else np.nan,
                     "ci95_low": f.mean() - h, "ci95_high": f.mean() + h,
                     "test_acc": np.mean([r["acc"] for r in rs]), "test_bal_acc": np.mean([r["bal"] for r in rs]),
                     "test_errors": np.mean([(1 - r["acc"]) * N for r in rs]),
                     "val_macro_f1": np.mean([float(x["best_val_macro_f1"]) for x in rec]),
                     "params_M": float(rec[0]["n_params_m"]), "size_MB": float(rec[0]["model_mb"]),
                     "epochs_run": np.mean([float(x["epochs_run"]) for x in rec]),
                     "min_per_run": np.mean([float(x["train_seconds"]) for x in rec]) / 60})
    T = pd.DataFrame(rows).sort_values("test_macro_f1_mean", ascending=False)
    T.round(5).to_csv(out / "table_models.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== models (test set, mean over seeds) ===")
    print(T.round(4).to_string(index=False))

    # ---- paired bootstrap over test images + Wilcoxon on per-image error rate
    rng = np.random.default_rng(a.seed)
    idx = rng.integers(0, N, size=(a.boot, N), dtype=np.int32)
    bf = {m: np.mean([boot_f1(r["y"], r["p"], idx, K) for r in by_model[m]], axis=0) for m in models}
    ef = {m: np.mean([r["err"] for r in by_model[m]], axis=0) for m in models}
    pf = {m: np.mean([r["macro_f1"] for r in by_model[m]]) for m in models}
    prow = []
    for m1, m2 in combinations(T.model.tolist(), 2):            # ordered by mean F1: m1 is the nominally better model
        d = bf[m1] - bf[m2]
        p_boot = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (a.boot + 1))
        try:
            p_w = float(stats.wilcoxon(ef[m1], ef[m2], zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:                                     # identical per-image error rates
            p_w = 1.0
        prow.append({"model_better_nominal": m1, "model_other": m2, "diff_macro_f1": pf[m1] - pf[m2],
                     "boot_ci95_low": np.percentile(d, 2.5), "boot_ci95_high": np.percentile(d, 97.5),
                     "p_boot": p_boot, "p_wilcoxon": p_w})
    P = pd.DataFrame(prow)
    P["p_boot_holm"] = holm(P.p_boot)
    P["p_wilcoxon_holm"] = holm(P.p_wilcoxon)
    P.round(5).to_csv(out / "pairwise_tests.csv", index=False)
    print(f"\n=== pairwise tests (paired bootstrap over test images, B={a.boot}; Holm over {len(P)} pairs) ===")
    print(f"(smallest possible bootstrap p = 2/(B+1) = {2 / (a.boot + 1):.4f}; after Holm over {len(P)} pairs the smallest adjusted p is "
          f"{len(P) * 2 / (a.boot + 1):.3f}: use --boot 5000 or more if that is not clearly below 0.05)")
    print(P.round(4).to_string(index=False))

    # ---- per-class F1, top confusions
    PC = pd.DataFrame({m: np.mean([r["f1c"] for r in by_model[m]], axis=0) for m in models}, index=names).T
    PC.round(5).to_csv(out / "per_class_f1.csv")
    print("\n=== per-class F1 (mean over seeds) ===")
    print(PC.round(4).to_string())
    tot = sum(r["conf"] for r in runs).astype(float) / len(runs)
    conf_rows = [{"true": names[i], "predicted": names[j], "mean_errors_per_run": tot[i, j]}
                 for i in range(K) for j in range(K) if i != j and tot[i, j] > 0]
    C = pd.DataFrame(conf_rows).sort_values("mean_errors_per_run", ascending=False).head(15)
    C.round(3).to_csv(out / "top_confusions.csv", index=False)
    print("\n=== most frequent errors (average per run) ===")
    print(C.round(2).to_string(index=False))

    # ---- hard images
    ef_all = np.mean([r["err"] for r in runs], axis=0)
    wrong_cls = []
    for i in range(N):
        w = [r["p"][i] for r in runs if r["p"][i] != y[i]]
        wrong_cls.append(names[int(np.bincount(w, minlength=K).argmax())] if w else "")
    S = split.set_index("image_id")
    H = pd.DataFrame({"image_id": ids, "true_class": [names[v] for v in y], "most_common_wrong_class": wrong_cls,
                      "error_freq_over_runs": ef_all})
    H["filename"] = S.reindex(ids).filename.values if "filename" in S.columns else ""
    H["max_sim_train"] = S.reindex(ids).max_sim_train.values
    H = H[H.error_freq_over_runs > 0].sort_values("error_freq_over_runs", ascending=False)
    H.head(40).round(4).to_csv(out / "hard_images.csv", index=False)
    print(f"\n=== images misclassified by at least one run: {len(H)} of {N}; by >=50% of runs: "
          f"{int((H.error_freq_over_runs >= 0.5).sum())}; by ALL runs: {int((H.error_freq_over_runs >= 0.999).sum())} ===")
    print(H.head(10).round(3).to_string(index=False))

    # ---- leakage sensitivity: error vs similarity to the closest train image
    ms = S.reindex(ids).max_sim_train.values
    edges = [0.0, 0.84, 0.86, 0.88, 0.90]
    lab = [f"[{edges[i]:.2f},{edges[i + 1]:.2f})" for i in range(len(edges) - 1)]
    binid = np.digitize(ms, edges[1:-1])                        # 0..3
    rows = []
    for b in range(len(lab)):
        sel = np.where(binid == b)[0]
        if len(sel) == 0:
            continue
        bs = [ef_all[rng.choice(sel, len(sel))].mean() for _ in range(a.boot)]
        r_ = {"bin_max_sim_train": lab[b], "n_images": len(sel), "pct_of_test": 100 * len(sel) / N,
              "mean_error_rate_all_models": ef_all[sel].mean(),
              "ci95_low": np.percentile(bs, 2.5), "ci95_high": np.percentile(bs, 97.5)}
        for m in models:
            r_[f"err_{m}"] = ef[m][sel].mean()
        rows.append(r_)
    L = pd.DataFrame(rows)
    L.round(5).to_csv(out / "leakage_bins.csv", index=False)
    rho, prho = stats.spearmanr(ms, ef_all)
    print("\n=== error rate vs max_sim_train (similarity of a test image to its closest TRAIN image) ===")
    print(L[["bin_max_sim_train", "n_images", "pct_of_test", "mean_error_rate_all_models", "ci95_low", "ci95_high"]].round(5).to_string(index=False))
    print(f"Spearman rho(max_sim_train, error frequency) = {rho:.4f} (p = {prho:.3g}). "
          "Few errors per bin: read with care; bootstrap is over images.")

    clean = ms < 0.86
    rows = []
    for m in models:
        full = np.mean([r["macro_f1"] for r in by_model[m]])
        sub = np.mean([f1_from_conf(confusion(r["y"][clean], r["p"][clean], K)).mean() for r in by_model[m]])
        rows.append({"model": m, "macro_f1_all_test": full, "macro_f1_clean_subset(max_sim<0.86)": sub,
                     "n_clean": int(clean.sum())})
    CS = pd.DataFrame(rows)
    CS.round(5).to_csv(out / "clean_subset.csv", index=False)
    print("\n=== macro-F1 on all test images vs on the low-similarity subset ===")
    print(CS.round(4).to_string(index=False))
    print(f"\nfiles written to {out}")


if __name__ == "__main__":
    main()
