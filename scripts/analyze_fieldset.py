"""Lab-to-field analysis (RQ5): PlantDoc tomato test set, all 30 benchmark runs. CPU only, about 1 minute.

    python scripts/analyze_fieldset.py --fieldset-dir /kaggle/working/fieldset_out --out /kaggle/working/fieldset_analysis

PROTOCOL (fixed before any result; see PROJECT_PLAN 6n)
  * Test set = all PlantDoc tomato images (never used for training or tuning). The 2 spider_mites images are excluded from all
    metrics and reported separately; our class target_spot has no PlantDoc counterpart.
  * PRIMARY (strict): the model predicts among all 10 classes; a prediction of target_spot / spider_mites is an error.
    Macro-F1 = mean F1 over the 8 classes that exist in PlantDoc (predictions of the other 2 classes still count as errors).
  * SECONDARY (restricted): prediction = argmax over the 8 PlantDoc-present classes only (shows what is lost to the label-space mismatch).
  * SENSITIVITY: PlantDoc's own test/ folder only (small), and per-class results.
  * Gap = in-distribution test macro-F1 (PlantVillage, from final_record.json) minus PlantDoc strict macro-F1. Bootstrap CIs resample the
    PlantDoc images (the in-distribution value is treated as fixed).
Honest limits: PlantDoc images are web-scraped crops with their own label noise; 'Tomato leaf' is mapped to healthy; images of one
plant may appear several times; one dataset is not "the field".
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from analyze_benchmark import confusion, f1_from_conf, holm  # noqa: E402
from tomatobench.config import load_config  # noqa: E402
from tomatobench.fieldsets import EXCLUDED_FROM_METRICS, PLANTDOC_MAP  # noqa: E402


def boot_macro(y, p, idx, k, cls):
    b = idx.shape[0]
    key = np.arange(b)[:, None] * k * k + y[idx] * k + p[idx]
    conf = np.bincount(key.ravel(), minlength=b * k * k).reshape(b, k, k)
    return f1_from_conf(conf)[:, cls].mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fieldset-dir", default="/kaggle/working/fieldset_out")
    ap.add_argument("--out", default="/kaggle/working/fieldset_analysis")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    fd, out = Path(a.fieldset_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(HERE.parent / "configs", platform="local", repo_root=HERE.parent)
    names = cfg["data"]["class_names"]
    K = len(names)
    idx_ = pd.read_csv(fd / "inference_index.csv")
    lst = pd.read_csv(fd / "plantdoc_list.csv")
    present = [c for c in dict.fromkeys(PLANTDOC_MAP.values()) if c not in EXCLUDED_FROM_METRICS]
    pres = [names.index(c) for c in present]
    spider = names.index("spider_mites")
    E = ~lst.class_name.isin(EXCLUDED_FROM_METRICS).values
    y_all = lst.label.values.astype(int)
    y = y_all[E]
    nE = int(E.sum())
    off = (lst.source_split.values[E] == "test")
    print(f"{len(idx_)} runs; PlantDoc images used: {nE} (excluded: {int((~E).sum())} spider_mites); classes in the macro average: {present}")
    print(f"images per class: {pd.Series(lst.class_name.values[E]).value_counts().to_dict()}; official test/ folder: {int(off.sum())}")

    runs = []
    for r in idx_.itertuples():
        lg = np.load(fd / f"{r.run_id}_logits.npy")
        strict = lg.argmax(1)
        masked = np.full_like(lg, -np.inf)
        masked[:, pres] = lg[:, pres]
        restr = masked.argmax(1)
        d = {"model": r.model, "seed": r.seed, "in_dist": r.in_dist_test_macro_f1}
        for tag, p in (("strict", strict), ("restr", restr)):
            c = confusion(y, p[E], K)
            f1c = f1_from_conf(c)
            d[f"f1_{tag}"] = float(f1c[pres].mean())
            d[f"acc_{tag}"] = float(np.trace(c) / c.sum())
            d[f"f1c_{tag}"] = f1c
            d[f"rec_{tag}"] = np.diagonal(c) / np.maximum(c.sum(1), 1)
            d[f"p_{tag}"] = p[E]
        d["conf_strict"] = confusion(y, strict[E], K)
        d["pred_nonpresent"] = float(np.isin(strict[E], [i for i in range(K) if i not in pres]).mean())
        d["f1_official_test"] = float(f1_from_conf(confusion(y[off], strict[E][off], K))[pres].mean())
        d["spider_correct"] = int((strict[~E] == spider).sum())
        runs.append(d)
    models = sorted({d["model"] for d in runs})
    by = {m: [d for d in runs if d["model"] == m] for m in models}

    # ---- bootstrap over PlantDoc images
    rng = np.random.default_rng(a.seed)
    bidx = rng.integers(0, nE, size=(a.boot, nE), dtype=np.int32)
    bs = {m: np.mean([boot_macro(y, d["p_strict"], bidx, K, pres) for d in by[m]], axis=0) for m in models}
    br = {m: np.mean([boot_macro(y, d["p_restr"], bidx, K, pres) for d in by[m]], axis=0) for m in models}

    rows = []
    for m in models:
        rs = by[m]
        n = len(rs)
        f = np.array([d["f1_strict"] for d in rs])
        tc = stats.t.ppf(0.975, max(n - 1, 1))
        indist = float(np.mean([d["in_dist"] for d in rs]))
        rows.append({"model": m, "n_seeds": n,
                     "plantdoc_f1_strict": f.mean(), "std_over_seeds": f.std(ddof=1) if n > 1 else np.nan,
                     "seed_ci95_low": f.mean() - tc * f.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                     "seed_ci95_high": f.mean() + tc * f.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                     "image_boot_ci95_low": np.percentile(bs[m], 2.5), "image_boot_ci95_high": np.percentile(bs[m], 97.5),
                     "plantdoc_f1_restricted": np.mean([d["f1_restr"] for d in rs]),
                     "restr_boot_ci95_low": np.percentile(br[m], 2.5), "restr_boot_ci95_high": np.percentile(br[m], 97.5),
                     "acc_strict": np.mean([d["acc_strict"] for d in rs]), "acc_restricted": np.mean([d["acc_restr"] for d in rs]),
                     "in_dist_f1": indist, "gap_pp_strict": 100 * (indist - f.mean()),
                     "gap_boot_ci95_low_pp": 100 * (indist - np.percentile(bs[m], 97.5)),
                     "gap_boot_ci95_high_pp": 100 * (indist - np.percentile(bs[m], 2.5)),
                     "pct_predicted_target_or_spider": 100 * np.mean([d["pred_nonpresent"] for d in rs]),
                     "f1_official_test_folder_only": np.mean([d["f1_official_test"] for d in rs]),
                     "spider_mites_correct_of_2": np.mean([d["spider_correct"] for d in rs])})
    T = pd.DataFrame(rows).sort_values("plantdoc_f1_strict", ascending=False)
    T.round(5).to_csv(out / "fieldset_table_models.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\n=== PlantDoc (field) vs PlantVillage (lab): macro-F1, mean over seeds ===")
    print(T[["model", "plantdoc_f1_strict", "std_over_seeds", "image_boot_ci95_low", "image_boot_ci95_high", "plantdoc_f1_restricted",
             "in_dist_f1", "gap_pp_strict", "gap_boot_ci95_low_pp", "gap_boot_ci95_high_pp"]].round(4).to_string(index=False))
    print("\n=== accuracy, label-space effect, small official test folder ===")
    print(T[["model", "acc_strict", "acc_restricted", "pct_predicted_target_or_spider", "f1_official_test_folder_only",
             "spider_mites_correct_of_2"]].round(4).to_string(index=False))

    # ---- pairwise (strict, paired bootstrap over images, Holm)
    pf = {m: np.mean([d["f1_strict"] for d in by[m]]) for m in models}
    prow = []
    for m1, m2 in combinations(T.model.tolist(), 2):
        dd = bs[m1] - bs[m2]
        p = min(1.0, 2 * (min((dd <= 0).sum(), (dd >= 0).sum()) + 1) / (a.boot + 1))
        prow.append({"model_better_nominal": m1, "model_other": m2, "diff_f1": pf[m1] - pf[m2],
                     "ci95_low": np.percentile(dd, 2.5), "ci95_high": np.percentile(dd, 97.5), "p_boot": p})
    P = pd.DataFrame(prow)
    P["p_boot_holm"] = holm(P.p_boot)
    P.round(5).to_csv(out / "fieldset_pairwise.csv", index=False)
    print(f"\n=== pairwise (PlantDoc strict macro-F1, paired bootstrap over images, B={a.boot}, Holm over {len(P)}) ===")
    print(f"(smallest possible p = 2/(B+1) = {2 / (a.boot + 1):.4f}; Holm-adjusted minimum {len(P) * 2 / (a.boot + 1):.3f})")
    print(P.round(4).to_string(index=False))

    # ---- per class and confusions
    pc = []
    for m in models:
        for j in pres:
            pc.append({"model": m, "class": names[j], "n_images": int((y == j).sum()),
                       "recall_strict": np.mean([d["rec_strict"][j] for d in by[m]]), "f1_strict": np.mean([d["f1c_strict"][j] for d in by[m]]),
                       "recall_restricted": np.mean([d["rec_restr"][j] for d in by[m]]), "f1_restricted": np.mean([d["f1c_restr"][j] for d in by[m]])})
    PC = pd.DataFrame(pc)
    PC.round(4).to_csv(out / "fieldset_per_class.csv", index=False)
    print("\n=== per-class recall (strict, mean over seeds) ===")
    print(PC.pivot(index="model", columns="class", values="recall_strict")[present].round(3).to_string())
    tot = sum(d["conf_strict"] for d in runs).astype(float) / len(runs)
    conf = [{"true": names[i], "predicted": names[j], "mean_images_per_run": tot[i, j],
             "pct_of_true_class": 100 * tot[i, j] / max(tot[i].sum(), 1)}
            for i in pres for j in range(K) if i != j and tot[i, j] > 0]
    C = pd.DataFrame(conf).sort_values("mean_images_per_run", ascending=False).head(15)
    C.round(3).to_csv(out / "fieldset_confusions.csv", index=False)
    print("\n=== most frequent errors on PlantDoc (average per run) ===")
    print(C.round(2).to_string(index=False))
    print(f"\nfiles written to {out}")


if __name__ == "__main__":
    main()
