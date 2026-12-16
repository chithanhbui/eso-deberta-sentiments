#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired significance tests between a reference variant and one or more proposed variants.

Reads <runs>/<variant>/seed_<s>/predictions.csv written by train_eval_eso.py
(columns: label, pred, prob_<Class>...). Reports, per comparison:
  * per-seed  Delta macro-F1 and paired-bootstrap p-value (10k resamples of test items)
  * across seeds: mean +/- std Delta, paired t-test, Wilcoxon signed-rank (needs >= 6 seeds
    for p < 0.05 two-sided), share of seeds where B > A
  * seed-ensemble (mean probabilities) : exact McNemar test + 95% bootstrap CI of Delta F1
  * Holm-Bonferroni correction over all proposed variants
Usage:
  python significance.py --runs runs/sst2 --ref baseline --cand raw_gate raw_gate_cons_rule
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_rel, wilcoxon
from sklearn.metrics import f1_score


PRED_FILE = "predictions.csv"


def ensemble(runs: Dict[int, pd.DataFrame], seeds) -> np.ndarray:
    """Seed ensemble = majority vote of the FINAL predictions (so post-hoc rule refinements count),
    ties broken by the mean predicted probabilities when available."""
    K = int(max(max(runs[s].label.max(), runs[s].pred.max()) for s in seeds)) + 1
    votes = np.mean([np.eye(K)[runs[s].pred.values.astype(int)] for s in seeds], 0)
    pcols = [c for c in runs[seeds[0]].columns if c.startswith("prob_")]
    if len(pcols) == K:
        votes = votes + 1e-3 * np.mean([runs[s][pcols].values for s in seeds], 0)
    return votes.argmax(1)


def load(runs: Path, variant: str) -> Dict[int, pd.DataFrame]:
    out = {}
    for d in sorted((runs / variant).glob("seed_*")):
        f = d / PRED_FILE
        if f.exists():
            out[int(d.name.split("_")[1])] = pd.read_csv(f)
    return out


def f1(y, p):
    return f1_score(y, p, average="macro")


def _boot_macro_f1(y, p, idx, K):
    """Macro-F1 of every bootstrap resample (rows of idx) at once: per-class TP/FP/FN from gathered indicators."""
    out = np.zeros(len(idx))
    for k in range(K):
        tp = ((y == k) & (p == k)).astype(np.int32)[idx].sum(1)
        pk = (p == k).astype(np.int32)[idx].sum(1)
        yk = (y == k).astype(np.int32)[idx].sum(1)
        den = pk + yk                                  # = 2TP + FP + FN
        out += np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return out / K


def paired_bootstrap(y, pa, pb, n=10000, seed=0):
    y, pa, pb = (np.asarray(a).astype(int) for a in (y, pa, pb))
    K = int(max(y.max(), pa.max(), pb.max())) + 1
    rng = np.random.default_rng(seed)
    obs = f1(y, pb) - f1(y, pa)
    chunk = max(1, int(2e7 // max(1, len(y))))        # bound memory (~160 MB of indices per chunk)
    deltas = []
    for start in range(0, n, chunk):
        idx = rng.integers(0, len(y), size=(min(chunk, n - start), len(y)))
        deltas.append(_boot_macro_f1(y, pb, idx, K) - _boot_macro_f1(y, pa, idx, K))
    deltas = np.concatenate(deltas)
    p = float(((deltas - deltas.mean()) >= obs).mean()) if obs > 0 else float(((deltas - deltas.mean()) <= obs).mean())
    return obs, min(1.0, 2 * p), np.percentile(deltas, [2.5, 97.5]).tolist()


def mcnemar(y, pa, pb):
    b = int(((pa == y) & (pb != y)).sum()); c = int(((pa != y) & (pb == y)).sum())
    return b, c, (float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0)


def holm(pvals: List[float]) -> List[float]:
    order = np.argsort(pvals); m = len(pvals); adj = [0.0] * m; run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i])); adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", nargs="+", required=True); ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cand_runs", default=None, help="load candidates from another runs dir (e.g. no-crossfit ablation)")
    ap.add_argument("--pred_file", default="predictions.csv", help="e.g. predictions_extra_imdb.csv for cross-domain tests")
    a = ap.parse_args(); runs = Path(a.runs); cand_runs = Path(a.cand_runs) if a.cand_runs else runs
    global PRED_FILE
    PRED_FILE = a.pred_file
    A = load(runs, a.ref); report = {}
    for cand in a.cand:
        B = load(cand_runs, cand); seeds = sorted(set(A) & set(B))
        if not seeds:
            print(f"[skip] no common seeds for {cand}"); continue
        bad = [s for s in seeds if len(A[s]) != len(B[s]) or not np.array_equal(A[s].label.values, B[s].label.values)]
        if bad:      # e.g. different test subsets: a paired test would be meaningless
            print(f"[skip] {cand}: test items/labels differ from the reference for seeds {bad}"); continue
        per_seed = []
        for s in seeds:
            y = A[s].label.values; pa = A[s].pred.values; pb = B[s].pred.values
            d, p, ci = paired_bootstrap(y, pa, pb, a.n_boot, s)
            per_seed.append(dict(seed=s, f1_ref=f1(y, pa), f1_cand=f1(y, pb), delta=d, p_boot=p))
        ps = pd.DataFrame(per_seed)
        res = dict(seeds=seeds, mean_delta_f1=float(ps.delta.mean()), std_delta_f1=float(ps.delta.std(ddof=1)) if len(ps) > 1 else 0.0,
                   wins=int((ps.delta > 0).sum()), per_seed=per_seed)
        if len(ps) >= 2:
            res["paired_t_p"] = float(ttest_rel(ps.f1_cand, ps.f1_ref).pvalue)
        if len(ps) >= 5:
            res["wilcoxon_p"] = float(wilcoxon(ps.f1_cand, ps.f1_ref).pvalue)
            if len(ps) < 6:
                res["wilcoxon_note"] = "with 5 seeds the smallest attainable two-sided p is 0.0625"
        y = A[seeds[0]].label.values
        ea, eb = ensemble(A, seeds), ensemble(B, seeds)
        b, c, p_mc = mcnemar(y, ea, eb)
        d, p_bt, ci = paired_bootstrap(y, ea, eb, a.n_boot, 0)
        res["ensemble"] = dict(f1_ref=f1(y, ea), f1_cand=f1(y, eb), delta=d, ci95=ci, p_boot=p_bt,
                               mcnemar_b=b, mcnemar_c=c, mcnemar_p=p_mc)
        report[cand] = res
    keys = list(report)
    for k, adj in zip(keys, holm([report[k]["ensemble"]["mcnemar_p"] for k in keys])):
        report[k]["ensemble"]["mcnemar_p_holm"] = adj
    for k in keys:
        r = report[k]; e = r["ensemble"]
        print(f"{a.ref} -> {k}: mean dF1={r['mean_delta_f1']*100:+.2f} pts (sd {r['std_delta_f1']*100:.2f}), wins {r['wins']}/{len(r['seeds'])}, "
              f"t-test p={r.get('paired_t_p', float('nan')):.4f} | ensemble dF1={e['delta']*100:+.2f} CI95=[{e['ci95'][0]*100:+.2f},{e['ci95'][1]*100:+.2f}] "
              f"McNemar b={e['mcnemar_b']} c={e['mcnemar_c']} p={e['mcnemar_p']:.4f} (Holm {e['mcnemar_p_holm']:.4f})")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
