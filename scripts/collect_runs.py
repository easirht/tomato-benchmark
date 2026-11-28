"""Collect the SMALL result files of several Kaggle notebook-output versions into one folder (CPU only).

Why: the main benchmark lives in two versions of one notebook (Version 6 = efficientnet_b0/resnet50/deit_small + bg_test,
Version 7 = convnext_tiny/mobilevit_s/swin_tiny). kagglehub mounts every version at the SAME path, so only one version is
visible at a time. This script attaches the versions one after the other and copies, for every run, only the small files
(predictions, logits, json, history; about 1 MB per run). best.pt (weights, ~100 MB) is NOT copied.

    python scripts/collect_runs.py                                   # Kaggle: versions 6 and 7 of the benchmark notebook
    python scripts/collect_runs.py --versions 6 7 --handle easirrahatkabbo/plantvillage-dataset
    python scripts/collect_runs.py --local DIR_A DIR_B               # tests: use local folders instead of kagglehub
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

SMALL = ["final_record.json", "DONE.json", "metrics_test.json", "metrics_val.json", "history.csv",
         "test_predictions.csv", "val_predictions.csv", "test_logits.npy", "val_logits.npy"]


def find_runs_dir(root: Path) -> Path:
    if (root / "runs").is_dir():
        return root / "runs"
    hits = list(root.glob("**/runs"))
    if not hits:
        sys.exit(f"[ERROR] no runs/ folder under {root}")
    return hits[0]


def copy_version(root: Path, out: Path, tag: str) -> int:
    n = 0
    mb = 0.0
    for rd in sorted(p for p in find_runs_dir(root).iterdir() if p.is_dir()):
        dst = out / "runs" / rd.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in SMALL:
            if (rd / f).exists():
                shutil.copy2(rd / f, dst / f)
                mb += (rd / f).stat().st_size / 1e6
        n += 1
    csv = root / "results" / "runs.csv"
    if csv.exists():
        shutil.copy2(csv, out / f"runs_{tag}.csv")
    print(f"  {tag}: copied {n} run folders ({mb:.1f} MB, best.pt skipped)")
    return n


def get_split_file(roots, out: Path):
    dst = out / "split_v2.csv"
    for r in roots:
        for cand in (r / "tomato-benchmark" / "splits" / "split_v2.csv", r / "splits" / "split_v2.csv"):
            if cand.exists():
                shutil.copy2(cand, dst)
                print(f"  split file copied from {cand}")
                return
    print("  split_v2.csv not found inside the outputs; cloning the GitHub repo (needs Internet on)")
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/easirht/tomato-benchmark.git", "/tmp/tb_clone"], check=True)
    shutil.copy2("/tmp/tb_clone/splits/split_v2.csv", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handle", default="easirrahatkabbo/plantvillage-dataset")
    ap.add_argument("--versions", type=int, nargs="+", default=[6, 7])
    ap.add_argument("--out", default="/kaggle/working/collected")
    ap.add_argument("--local", nargs="+", default=None, help="folders that already contain runs/ (tests)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    roots, total = [], 0
    if a.local:
        for i, d in enumerate(a.local):
            roots.append(Path(d))
            total += copy_version(Path(d), out, f"local{i}")
    else:
        import kagglehub
        for v in a.versions:
            print(f"attaching version {v} ...")
            root = Path(kagglehub.notebook_output_download(f"{a.handle}/versions/{v}"))
            roots.append(root)
            total += copy_version(root, out, f"v{v}")      # must finish BEFORE the next version is attached
            get_split_file([root], out) if not (out / "split_v2.csv").exists() else None
    if not (out / "split_v2.csv").exists():
        get_split_file(roots, out)
    names = sorted(p.name for p in (out / "runs").iterdir())
    print(f"\ntotal run folders collected: {total} (unique names: {len(set(names))})")
    for exp in ("main_benchmark", "bg_test", "lr_check", "speed_check"):
        print(f"  {exp}: {sum(n.startswith(exp + '__') for n in names)}")
    print(f"output: {out}")


if __name__ == "__main__":
    main()
