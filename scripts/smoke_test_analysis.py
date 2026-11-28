"""CPU self-test for collect_runs.py + analyze_benchmark.py on synthetic data (about 20 seconds).

    python scripts/smoke_test_analysis.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tomatobench.config import load_config  # noqa: E402


def main():
    tmp = Path(tempfile.mkdtemp(prefix="tb_an_"))
    rng = np.random.default_rng(0)
    names = load_config(REPO / "configs", platform="local", repo_root=REPO)["data"]["class_names"]
    K, N = len(names), 600
    ids = np.arange(1000, 1000 + N)
    y = rng.integers(0, K, N)
    ms = rng.uniform(0.80, 0.9, N)
    difficulty = rng.uniform(size=N)                                   # shared "hard image" latent
    pd.DataFrame({"image_id": ids, "rel_path": [f"x/{i}.jpg" for i in ids], "filename": [f"{i}.jpg" for i in ids],
                  "class_name": [names[v] for v in y], "label": y, "split": "test", "max_sim_train": ms}) \
        .to_csv(tmp / "split_all.csv", index=False)
    # error probability per model; resnet50 is clearly worse, convnext/efficientnet almost identical
    base = {"efficientnet_b0": 0.010, "convnext_tiny": 0.011, "swin_tiny": 0.012, "mobilevit_s": 0.02,
            "resnet50": 0.04, "deit_small": 0.04}
    versions = {"A": ["efficientnet_b0", "resnet50", "deit_small"], "B": ["convnext_tiny", "mobilevit_s", "swin_tiny"]}
    for v, mlist in versions.items():
        root = tmp / f"ver{v}"
        (root / "tomato-benchmark" / "splits").mkdir(parents=True)
        (tmp / "split_all.csv").replace(root / "tomato-benchmark" / "splits" / "split_v2.csv") if v == "A" else \
            pd.read_csv(tmp / "ver" "A" / "tomato-benchmark" / "splits" / "split_v2.csv").to_csv(
                root / "tomato-benchmark" / "splits" / "split_v2.csv", index=False)
        for m in mlist:
            for seed in range(42, 47):
                # errors concentrated on hard images and (slightly) on images similar to train
                pe = np.clip(base[m] * (0.3 + 1.7 * difficulty) * (1 + 3 * (ms - 0.80) / 0.1), 0, 1)
                wrong = rng.uniform(size=N) < pe
                pred = np.where(wrong, (y + rng.integers(1, K, N)) % K, y)
                rid = f"main_benchmark__{m}__s{seed}__abc"
                rd = root / "runs" / rid
                rd.mkdir(parents=True)
                pd.DataFrame({"image_id": ids, "y_true": y, "y_pred": pred}).sample(frac=1, random_state=seed) \
                    .to_csv(rd / "test_predictions.csv", index=False)           # shuffled on purpose: the script must align by image_id
                f1 = f1_score(y, pred, average="macro", labels=list(range(K)), zero_division=0)
                rec = {"run_id": rid, "exp_name": "main_benchmark", "model": m, "family": "cnn", "seed": seed,
                       "test_macro_f1": f1, "best_val_macro_f1": f1 + 0.001, "n_params_m": 10.0, "model_mb": 40.0,
                       "epochs_run": 30, "train_seconds": 1500.0}
                (rd / "final_record.json").write_text(json.dumps(rec))
                np.save(rd / "test_logits.npy", np.zeros((N, K), np.float32))
                (rd / "best.pt").write_bytes(b"x" * 1000)                       # must NOT be copied
        (root / "results").mkdir()
        pd.DataFrame({"a": [1]}).to_csv(root / "results" / "runs.csv", index=False)

    col, out = tmp / "collected", tmp / "analysis"
    r1 = subprocess.run([sys.executable, str(REPO / "scripts" / "collect_runs.py"), "--local", str(tmp / "verA"),
                         str(tmp / "verB"), "--out", str(col)], capture_output=True, text=True)
    print(r1.stdout.strip().splitlines()[-4:] if r1.returncode == 0 else r1.stderr[-800:])
    ok = r1.returncode == 0 and not list((col / "runs").glob("*/best.pt")) and (col / "split_v2.csv").exists()
    ok &= len(list((col / "runs").iterdir())) == 30
    print(f"[1] collect: 30 run folders, no best.pt, split file present: {'PASS' if ok else 'FAIL'}")

    r2 = subprocess.run([sys.executable, str(REPO / "scripts" / "analyze_benchmark.py"), "--collected", str(col),
                         "--out", str(out), "--boot", "2000"], capture_output=True, text=True)
    if r2.returncode != 0:
        print(r2.stderr[-1500:])
    files = ["table_models.csv", "pairwise_tests.csv", "per_class_f1.csv", "top_confusions.csv", "hard_images.csv",
             "leakage_bins.csv", "clean_subset.csv"]
    have = all((out / f).exists() for f in files)
    print(f"[2] analysis ran and wrote all 7 files: {'PASS' if r2.returncode == 0 and have else 'FAIL'}")
    ok &= r2.returncode == 0 and have
    if r2.returncode == 0:
        worst = float([ln for ln in r2.stdout.splitlines() if "recomputed - recorded" in ln][0].split(":")[1].split()[0])
        print(f"[3] macro-F1 recomputed from predictions == recorded (shuffled rows aligned by image_id), max diff {worst:.1e}: "
              f"{'PASS' if worst < 1e-9 else 'FAIL'}")
        ok &= worst < 1e-9
        P = pd.read_csv(out / "pairwise_tests.csv")

        def row(a, b):
            m = P[((P.model_better_nominal == a) & (P.model_other == b)) | ((P.model_better_nominal == b) & (P.model_other == a))]
            return m.iloc[0]
        worse = row("efficientnet_b0", "resnet50")
        same = row("efficientnet_b0", "convnext_tiny")
        res = worse.p_boot_holm < 0.05 and same.p_boot_holm > 0.05
        print(f"[4] bootstrap test: clearly worse model detected (Holm p={worse.p_boot_holm:.3f}), near-identical pair not "
              f"(Holm p={same.p_boot_holm:.3f}): {'PASS' if res else 'FAIL'}")
        ok &= bool(res)
        L = pd.read_csv(out / "leakage_bins.csv")
        trend = L.mean_error_rate_all_models.iloc[-1] > L.mean_error_rate_all_models.iloc[0]
        print(f"[5] leakage bins: error rate rises with similarity to train in this synthetic data "
              f"({L.mean_error_rate_all_models.iloc[0]:.4f} -> {L.mean_error_rate_all_models.iloc[-1]:.4f}): {'PASS' if trend else 'FAIL'}")
        ok &= bool(trend)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
