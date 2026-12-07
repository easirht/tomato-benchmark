"""CPU self-test for the lab-to-field scripts on synthetic data (about 30 seconds).

    python scripts/smoke_test_fieldset.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tomatobench.config import load_config  # noqa: E402
from tomatobench.fieldsets import EXCLUDED_FROM_METRICS, PLANTDOC_MAP, build_plantdoc_list  # noqa: E402
from tomatobench.train import TinyCNN  # noqa: E402


def make_plantdoc(root: Path, extra_unmapped=False):
    rng = np.random.default_rng(0)
    for k, folder in enumerate(PLANTDOC_MAP):
        for split, n in (("train", 12 if "spider" not in folder else 2), ("test", 3 if "spider" not in folder else 0)):
            d = root / split / folder
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                arr = np.clip(np.array([20 + 22 * k, 230 - 22 * k, 60]) + rng.normal(0, 10, (64, 64, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(d / f"{i}.jpg")
    (root / "train" / "Apple leaf").mkdir(parents=True, exist_ok=True)               # not tomato: must be ignored
    if extra_unmapped:
        (root / "test" / "Tomato leaf curl").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(root / "test" / "Tomato leaf curl" / "0.jpg")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="tb_field_"))
    cfg = load_config(REPO / "configs", platform="local", repo_root=REPO)
    names = cfg["data"]["class_names"]
    K = len(names)
    ok = True

    # ---- 1. list builder
    make_plantdoc(tmp / "pd")
    df = build_plantdoc_list(tmp / "pd", names)
    good = len(df) == 8 * 15 + 2 and set(df.class_name) == set(PLANTDOC_MAP.values()) and "target_spot" not in set(df.class_name)
    print(f"[1] PlantDoc list: {len(df)} images, 9 mapped classes, no target_spot, Apple folder ignored: {'PASS' if good else 'FAIL'}")
    ok &= good
    make_plantdoc(tmp / "pd_bad", extra_unmapped=True)
    try:
        build_plantdoc_list(tmp / "pd_bad", names)
        print("[2] unmapped tomato folder is refused: FAIL"); ok = False
    except AssertionError:
        print("[2] unmapped tomato folder is refused: PASS")

    # ---- 3. inference script on two fake 'versions' with tiny_cnn weights (bg_test run must be skipped)
    torch.manual_seed(0)
    for v, seeds in (("A", (1, 2, 3)), ("B", (4, 5, 6))):
        for seed in list(seeds) + ([999] if v == "A" else []):
            exp = "bg_test" if seed == 999 else "main_benchmark"
            rd = tmp / f"ver{v}" / "runs" / f"{exp}__tiny_cnn__s{seed}__x"
            rd.mkdir(parents=True)
            torch.save({"model": TinyCNN(K).state_dict(), "epoch": 1}, rd / "best.pt")
            (rd / "final_record.json").write_text(json.dumps({"run_id": rd.name, "exp_name": exp, "model": "tiny_cnn", "seed": seed,
                                                              "test_macro_f1": 0.99, "test_accuracy": 0.99}))
    outs = []
    for k in (1, 2):
        o = tmp / f"fo{k}"
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "eval_fieldset.py"), "--local", str(tmp / "verA"), str(tmp / "verB"),
                            "--root", str(tmp / "pd"), "--out", str(o), "--image-size", "64", "--workers", "0", "--platform", "local"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-1200:])
        outs.append(o)
    idx = pd.read_csv(outs[0] / "inference_index.csv")
    lg = [np.load(outs[0] / f"{rid}_logits.npy") for rid in idx.run_id]
    shapes = all(x.shape == (len(df), K) for x in lg)
    det = all(np.array_equal(np.load(outs[0] / f"{rid}_logits.npy"), np.load(outs[1] / f"{rid}_logits.npy")) for rid in idx.run_id)
    res = len(idx) == 6 and shapes and det and not any("bg_test" in r for r in idx.run_id)
    print(f"[3] eval_fieldset: 6 main runs evaluated (bg_test skipped), logits shape ok, repeatable: {'PASS' if res else 'FAIL'}")
    ok &= res

    # ---- 4. analysis with CONTROLLED logits (known error rates) and an independent metric check
    ctrl = tmp / "ctrl"
    ctrl.mkdir()
    pd.read_csv(outs[0] / "plantdoc_list.csv").to_csv(ctrl / "plantdoc_list.csv", index=False)
    y = df.label.values
    N = len(y)
    pres = [names.index(c) for c in dict.fromkeys(PLANTDOC_MAP.values()) if c not in EXCLUDED_FROM_METRICS]
    Em = ~df.class_name.isin(EXCLUDED_FROM_METRICS).values
    rng = np.random.default_rng(1)
    err = {"A": 0.05, "B": 0.40, "C": 0.05}
    rows, expect = [], {}
    for m, q in err.items():
        f1s = []
        for seed in (1, 2, 3):
            lgt = rng.normal(0, 0.1, (N, K)).astype(np.float32)
            wrong = rng.uniform(size=N) < q
            pred = np.where(wrong, rng.integers(0, K, N), y)
            lgt[np.arange(N), pred] = 5.0
            lgt[np.arange(N), y] = np.where(wrong, 2.0, 5.0)                  # true class is 2nd best when the model is wrong
            rid = f"main_benchmark__{m}__s{seed}__x"
            np.save(ctrl / f"{rid}_logits.npy", lgt)
            rows.append({"run_id": rid, "model": m, "seed": seed, "version": "t", "in_dist_test_macro_f1": 0.99, "in_dist_test_acc": 0.99})
            p = lgt.argmax(1)
            f1s.append(f1_score(y[Em], p[Em], labels=pres, average="macro", zero_division=0))
        expect[m] = float(np.mean(f1s))
    pd.DataFrame(rows).to_csv(ctrl / "inference_index.csv", index=False)
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "analyze_fieldset.py"), "--fieldset-dir", str(ctrl), "--out", str(tmp / "an"),
                        "--boot", "2000"], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-1500:])
    T = pd.read_csv(tmp / "an" / "fieldset_table_models.csv").set_index("model")
    match = all(abs(T.loc[m, "plantdoc_f1_strict"] - expect[m]) < 1e-4 for m in err)       # csv is rounded to 5 d.p.
    restr = all(T.loc[m, "plantdoc_f1_restricted"] >= T.loc[m, "plantdoc_f1_strict"] - 1e-9 for m in err)
    print(f"[4] strict macro-F1 from the script equals an independent sklearn computation: {'PASS' if match else 'FAIL'}; "
          f"restricted >= strict: {'PASS' if restr else 'FAIL'}")
    ok &= bool(match and restr and r.returncode == 0)
    P = pd.read_csv(tmp / "an" / "fieldset_pairwise.csv")
    pr = lambda a_, b_: P[((P.model_better_nominal == a_) & (P.model_other == b_)) | ((P.model_better_nominal == b_) & (P.model_other == a_))].iloc[0]
    bad, same = pr("A", "B").p_boot_holm, pr("A", "C").p_boot_holm
    t5 = bad < 0.05 and same > 0.05
    print(f"[5] pairwise: 5% vs 40% error detected (Holm p={bad:.4f}), equal error rates not (Holm p={same:.3f}): {'PASS' if t5 else 'FAIL'}")
    ok &= bool(t5)
    # ---- 6. positive-control mode on a fake 'PlantVillage' (recorded accuracy set to what the weights really give)
    pv = tmp / "inp" / "datasets" / "someone" / "plantvillage-dataset" / "color"
    rows = []
    rng2 = np.random.default_rng(3)
    for i in range(60):
        c = i % K
        d = pv / f"Tomato___{names[c]}"
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(np.array([20 + 22 * c, 230 - 22 * c, 60]) + rng2.normal(0, 10, (64, 64, 3)), 0, 255).astype(np.uint8)).save(d / f"{i}.JPG")
        rows.append({"image_id": 500 + i, "rel_path": f"Tomato___{names[c]}/{i}.JPG", "class_name": names[c], "label": c, "split": "test"})
    pd.DataFrame(rows).to_csv(tmp / "fake_split.csv", index=False)
    r1 = subprocess.run([sys.executable, str(REPO / "scripts" / "eval_fieldset.py"), "--dataset", "plantvillage_test", "--local", str(tmp / "verA"),
                         "--pv-root", "/does/not/exist", "--input-root", str(tmp / "inp"), "--split-file", str(tmp / "fake_split.csv"), "--out", str(tmp / "ctl1"), "--image-size", "64",
                         "--workers", "0", "--platform", "local"], capture_output=True, text=True)
    idx2 = pd.read_csv(tmp / "ctl1" / "inference_index.csv")
    ysplit = pd.read_csv(tmp / "fake_split.csv").label.values
    for rid in idx2.run_id:                                  # pretend training recorded exactly this accuracy
        acc = float((np.load(tmp / "ctl1" / f"{rid}_logits.npy").argmax(1) == ysplit).mean())
        fr = tmp / "verA" / "runs" / rid / "final_record.json"
        rec = json.loads(fr.read_text())
        rec["test_accuracy"] = acc
        fr.write_text(json.dumps(rec))
    r2 = subprocess.run([sys.executable, str(REPO / "scripts" / "eval_fieldset.py"), "--dataset", "plantvillage_test", "--local", str(tmp / "verA"),
                         "--pv-root", "/does/not/exist", "--input-root", str(tmp / "inp"), "--split-file", str(tmp / "fake_split.csv"), "--out", str(tmp / "ctl2"), "--image-size", "64",
                         "--workers", "0", "--platform", "local"], capture_output=True, text=True)
    c_ok = r1.returncode == 0 and r2.returncode == 0 and "CONTROL RESULT" in r2.stdout and r2.stdout.strip().endswith("PASS")
    print(f"[6] positive-control mode runs and reports PASS when accuracy matches the recorded one: {'PASS' if c_ok else 'FAIL'}")
    if not c_ok:
        print(r2.stdout[-600:], r2.stderr[-600:])
    ok &= bool(c_ok)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
