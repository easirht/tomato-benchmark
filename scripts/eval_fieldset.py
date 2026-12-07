"""Inference of all benchmark weights on a field test set (PlantDoc tomato). TEST ONLY, nothing is trained.

    python scripts/eval_fieldset.py                     # Kaggle: versions 6 and 7 of the benchmark notebook, one after the other
    python scripts/eval_fieldset.py --local DIR_A DIR_B # tests: folders that contain runs/<run_id>/best.pt

Versions are processed sequentially (kagglehub mounts all versions at the same path). For every main_benchmark run it loads best.pt
(the best-VALIDATION weights), runs the frozen eval transform (resize to 224x224, model-specific normalisation) and saves the logits.
bg_test runs are skipped. GPU is optional (a few minutes on CPU is enough for ~750 images x 30 models; GPU is faster).

POSITIVE CONTROL (--dataset plantvillage_test): the same weights and the same code path are run on the PlantVillage TEST images of the frozen
split and the accuracy must equal the accuracy recorded during training. If it does, a poor field score is not a loading/preprocessing bug.
    python scripts/eval_fieldset.py --dataset plantvillage_test --pv-root /kaggle/input/plantvillage-dataset/color --out /kaggle/working/control_out
"""
import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tomatobench.config import load_config, set_by_path  # noqa: E402
from tomatobench.data import LeafDataset, make_loader  # noqa: E402
from tomatobench.fieldsets import build_plantdoc_list  # noqa: E402
from tomatobench.train import build_model, predict  # noqa: E402


def version_roots(a):
    if a.local:
        for i, d in enumerate(a.local):
            yield f"local{i}", Path(d)
    else:
        import kagglehub
        for v in a.versions:
            print(f"attaching version {v} ...", flush=True)
            yield f"v{v}", Path(kagglehub.notebook_output_download(f"{a.handle}/versions/{v}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/kaggle/working/PlantDoc", help="PlantDoc clone (cloned automatically if missing)")
    ap.add_argument("--out", default="/kaggle/working/fieldset_out")
    ap.add_argument("--handle", default="easirrahatkabbo/plantvillage-dataset")
    ap.add_argument("--versions", type=int, nargs="+", default=[6, 7])
    ap.add_argument("--local", nargs="+", default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--platform", default=None)
    ap.add_argument("--dataset", choices=["plantdoc", "plantvillage_test"], default="plantdoc")
    ap.add_argument("--pv-root", default="/kaggle/input/plantvillage-dataset/color", help="PlantVillage 'color' folder (control only)")
    ap.add_argument("--split-file", default=str(REPO / "splits" / "split_v2.csv"))
    ap.add_argument("--input-root", default="/kaggle/input", help="searched for the PlantVillage color folder if --pv-root does not exist")
    a = ap.parse_args()

    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    control = a.dataset == "plantvillage_test"
    if control:
        root = Path(a.pv_root)
    elif not root.is_dir():
        print("cloning PlantDoc (needs Internet on) ...")
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/pratikkayal/PlantDoc-Dataset.git", str(root)], check=True)

    cfg = load_config(REPO / "configs", exp="main_benchmark", platform=a.platform, repo_root=REPO)
    class_names = cfg["data"]["class_names"]
    tags = {m["name"]: m.get("tag") for m in cfg["protocol"]["models_main"]}
    if control:
        sp = pd.read_csv(a.split_file)
        df = sp[sp.split == "test"][["image_id", "rel_path", "label", "class_name"]].reset_index(drop=True)
        if not (root / df.rel_path.iloc[0]).exists():          # Kaggle mounts datasets at /kaggle/input/datasets/<owner>/<name>/ in newer containers
            from tomatobench.data import find_color_root
            found = find_color_root(a.input_root)
            print(f"[warn] {root} does not contain the images; using {found} instead")
            root = found
        print(f"CONTROL: PlantVillage test images of the frozen split: {len(df)} (root {root})")
    else:
        df = build_plantdoc_list(root, class_names)
        df.to_csv(out / "plantdoc_list.csv", index=False)
        print(f"PlantDoc tomato list: {len(df)} images; per class:\n{df.groupby('class_name').size().to_string()}")

    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    ds = LeafDataset(df, root, train=False, size=a.image_size)
    loader = make_loader(ds, a.batch, False, a.workers, 0, cuda)
    print(f"device: {device}")

    rows, diffs, agrees = [], [], []
    for tag_v, vroot in version_roots(a):
        rd = vroot / "runs"
        if not rd.is_dir():
            rd = next(vroot.glob("**/runs"))
        n = 0
        for d in sorted(p for p in rd.iterdir() if p.is_dir()):
            fr = d / "final_record.json"
            if not (fr.exists() and (d / "best.pt").exists()):
                continue
            rec = json.loads(fr.read_text())
            if rec.get("exp_name") != "main_benchmark":
                continue
            c = copy.deepcopy(cfg)
            set_by_path(c, "model.name", rec["model"])
            set_by_path(c, "model.tag", tags.get(rec["model"]))
            set_by_path(c, "model.pretrained", False)                       # weights come from best.pt, no download
            model, mean, std = build_model(c)
            state = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            model = model.to(device).eval()
            if cuda:
                model = model.to(memory_format=torch.channels_last)
            mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
            std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
            logits, y, ids = predict(model, loader, mean_t, std_t, cuda, True)
            assert np.array_equal(ids, df.image_id.values) and np.array_equal(y, df.label.values)
            np.save(out / f"{rec['run_id']}_logits.npy", logits.astype(np.float32))
            rows.append({"run_id": rec["run_id"], "model": rec["model"], "seed": int(rec["seed"]), "version": tag_v,
                         "in_dist_test_macro_f1": float(rec["test_macro_f1"]), "in_dist_test_acc": float(rec["test_accuracy"])})
            n += 1
            note = ""
            if control:
                acc = float((logits.argmax(1) == y).mean())
                diffs.append(abs(acc - float(rec["test_accuracy"])))
                note = f"  acc now {acc:.4f} vs recorded {float(rec['test_accuracy']):.4f}"
                tp = d / "test_predictions.csv"
                if tp.exists():                                    # per-image agreement with the predictions saved at training time
                    rp = pd.read_csv(tp, usecols=["image_id", "y_pred"]).set_index("image_id").y_pred
                    agree = float((logits.argmax(1) == rp.reindex(ids).values).mean())
                    agrees.append(agree)
                    note += f", per-image agreement {agree:.4f}"
            print(f"  {tag_v} {rec['model']:30s} seed {rec['seed']}: done ({n}){note}", flush=True)
            del model
            if cuda:
                torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out / "inference_index.csv", index=False)       # saved after every version
    print(f"\n{len(rows)} runs evaluated; logits + inference_index.csv in {out}")
    if control:
        worst = max(diffs) if diffs else float("nan")
        low = min(agrees) if agrees else 1.0
        verdict = "PASS" if diffs and worst < 0.002 and low >= 0.995 else "FAIL"
        print(f"CONTROL RESULT: max |accuracy now - accuracy recorded in training| over {len(diffs)} runs = {worst:.5f}; "
              f"lowest per-image agreement with the saved predictions = {low:.4f} "
              f"(PASS if accuracy differs by < 0.002 and agreement >= 0.995; tiny differences are fp16/batch effects): {verdict}")


if __name__ == "__main__":
    main()
