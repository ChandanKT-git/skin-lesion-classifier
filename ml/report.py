"""Aggregate fold results: 5-fold mean +/- std, gamma ablation (validation), pooled-OOF paired bootstrap,
Table-2-style per-class recall. Paper numbers appear only in separate 'paper-reported' sections.
Usage: python -m ml.report --out runs"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.config import CLASSES, PAPER_NAMES, PAPER_TABLE1, PAPER_TABLE2
from ml.metrics import paired_bootstrap, summary

METRICS = ("bma", "f1", "sensitivity", "specificity")


def load_folds(out: Path) -> list[dict]:
    """Latest results.json per fold directory."""
    res = []
    for fd in sorted(out.glob("fold*")):
        files = sorted(fd.glob("cls_*/results.json"), key=lambda p: p.stat().st_mtime)
        if files:
            res.append(json.loads(files[-1].read_text()))
    return res


def rows(folds: list[dict]) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Config name -> per-fold (y_test, pred)."""
    pick = {"baseline (gamma=0)": lambda f: "0.0", "gamma=1 (no filtering)": lambda f: "1.0",
            "selected gamma (val)": lambda f: str(f["selected_gamma"])}
    return {n: [(np.array(f["y_test"]), np.array(f["gammas"][p(f)]["test_pred"])) for f in folds]
            for n, p in pick.items()}


def fmt(vals: list[float]) -> str:
    return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"


def build(out: Path, iters: int) -> str:
    folds = load_folds(out)
    if not folds:
        raise FileNotFoundError(f"no fold results under {out}")
    names = [PAPER_NAMES.get(c, c) for c in CLASSES]
    r = rows(folds)
    md = [f"# Results ({len(folds)} fold(s); test folds, mean ± std over folds)\n",
          "| config | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for n, fl in r.items():
        s = [summary(y, p) for y, p in fl]
        md.append(f"| {n} | " + " | ".join(fmt([x[m] for x in s]) for m in METRICS) + " |")
    md += ["\n## Per-class recall (Table 2 style, our runs)\n", "| config | " + " | ".join(names) + " |",
           "|---" * (len(names) + 1) + "|"]
    for n, fl in r.items():
        s = [summary(y, p) for y, p in fl]
        md.append(f"| {n} | " + " | ".join(fmt([x[f"recall_{c}"] for x in s]) for c in CLASSES) + " |")
    md += ["\n## Gamma ablation (validation BMA, mean ± std over folds)\n", "| gamma | val BMA | val F1 | n_syn |",
           "|---|---|---|---|"]
    for gamma in folds[0]["gammas"]:
        vals = [f["gammas"][gamma]["val"] for f in folds]
        nsyn = int(np.mean([sum(f["gammas"][gamma]["n_syn"]) for f in folds]))
        md.append(f"| {gamma} | {fmt([x['bma'] for x in vals])} | {fmt([x['f1'] for x in vals])} | {nsyn} |")
    md.append(f"\nSelected gamma per fold: {[f['selected_gamma'] for f in folds]}\n")
    base = r["baseline (gamma=0)"]
    y = np.concatenate([a for a, _ in base])
    for n in ("gamma=1 (no filtering)", "selected gamma (val)"):
        b = paired_bootstrap(y, np.concatenate([p for _, p in base]), np.concatenate([p for _, p in r[n]]), iters)
        md += [f"\n## Paired bootstrap, pooled out-of-fold: {n} − baseline ({iters} iters, 95% CI)\n",
               "| class | n | Δ recall | 95% CI | verdict | |", "|---|---|---|---|---|---|"]
        for c, v in b.items():
            md.append(f"| {PAPER_NAMES.get(c, c)} | {v['n']} | {v['delta']:+.3f} | [{v['ci_lo']:+.3f}, "
                      f"{v['ci_hi']:+.3f}] | {v['verdict']} | {v['warning']} |")
    md += ["\n## FID / KID per class (train real vs synthetic)\n", "| class@gamma | FID | KID | n_real | n_fake |",
           "|---|---|---|---|---|"]
    for i, f in enumerate(folds):
        for key, v in f["fid_kid"].items():
            md.append(f"| fold{i} {key} | {v['fid']:.1f} | {v['kid_mean']:.4f} ± {v['kid_std']:.4f} | "
                      f"{v['n_real']} | {v['n_fake']} |")
    md += ["\n## Paper-reported (reference only, NOT our results)\n", "| row | " + " | ".join(METRICS) + " |",
           "|---" * (len(METRICS) + 1) + "|"]
    md += [f"| {n} | " + " | ".join(f"{v[m]:.3f}" for m in METRICS) + " |" for n, v in PAPER_TABLE1.items()]
    md += ["", "| row | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    md += [f"| {n} | " + " | ".join(f"{v[c]:.3f}" for c in CLASSES) + " |" for n, v in PAPER_TABLE2.items()]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--iters", type=int, default=10000)
    a = ap.parse_args()
    text = build(a.out, a.iters)
    (a.out / "report.md").write_text(text, encoding="utf-8")
    print(text)
