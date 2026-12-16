#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NumPy/SciPy-only helpers shared by training and analysis (unit-testable without torch).

* ontology_prior            : analytic ontology posterior pi_i (Eq. 11, revised)
* conservative_refinement   : Eq. (14) generalised to binary and 3-class tasks
* tune_refinement           : grid-search tau1/tau2 on DEV only
* classification_metrics    : Acc, macro-F1, AUC, ECE, per-class report
* slice_metrics             : ontology-defined linguistic slices (negation, contrast, ...)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)


def ontology_prior(pos: np.ndarray, neg: np.ndarray, neu: Optional[np.ndarray], num_labels: int,
                   label_order: Sequence[str], eps: float = 0.5) -> np.ndarray:
    """pi_c proportional to (eps + evidence mass of class c).  No learned parameters, so the
    ontology acts as a fixed weak teacher instead of a co-adapted head.

    label_order gives the class name for each logit index, e.g. ["Negative","Positive"] or
    ["Negative","Neutral","Positive"]."""
    mass = {"Positive": pos, "Negative": neg, "Neutral": neu if neu is not None else np.zeros_like(pos)}
    m = np.stack([mass[name] for name in label_order], axis=1).astype(np.float64) + eps
    return (m / m.sum(axis=1, keepdims=True)).astype(np.float32)


def conservative_refinement(probs: np.ndarray, margin: np.ndarray, n_evidence: np.ndarray,
                            reliability: np.ndarray, label_order: Sequence[str], tau1: float,
                            tau2: float, rho: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Generalised Eq. (14).

    y~ = o_i  if  p_max < tau1  and  |margin_i| >= tau2  and  r_i >= rho  and  o_i != y^
         y^   otherwise
    where o_i = Positive if margin_i > 0 else Negative (ontology polarity) and
    margin_i = (Pol+ - Pol-)/(Pol+ + Pol-).  For 3-class tasks this subsumes the original
    rule (y^ = Neutral and strong polar evidence) and also lets the ontology overturn an
    uncertain polar prediction.  Returns (refined_predictions, fired_mask)."""
    preds = probs.argmax(axis=1)
    pmax = probs.max(axis=1)
    pos_idx = list(label_order).index("Positive")
    neg_idx = list(label_order).index("Negative")
    onto = np.where(margin > 0, pos_idx, neg_idx)
    fire = (pmax < tau1) & (np.abs(margin) >= tau2) & (n_evidence > 0) & (reliability >= rho) & (onto != preds)
    refined = preds.copy()
    refined[fire] = onto[fire]
    return refined, fire


def tune_refinement(probs: np.ndarray, y: np.ndarray, margin: np.ndarray, n_evidence: np.ndarray,
                    reliability: np.ndarray, label_order: Sequence[str],
                    tau1_grid: Sequence[float] = (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9),
                    tau2_grid: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 0.95),
                    min_fixed_ratio: float = 0.5) -> Dict[str, float]:
    """Pick (tau1, tau2) maximising DEV macro-F1, subject to: among the predictions the rule
    changes, at least `min_fixed_ratio` must be corrections.  Falls back to 'rule off'."""
    base = f1_score(y, probs.argmax(1), average="macro")
    best = dict(tau1=0.0, tau2=1.0, dev_f1=float(base), dev_gain=0.0, fired=0, fixed=0, broken=0)
    for t1 in tau1_grid:
        for t2 in tau2_grid:
            ref, fire = conservative_refinement(probs, margin, n_evidence, reliability, label_order, t1, t2)
            if fire.sum() == 0:
                continue
            fixed = int(((ref == y) & fire).sum()); broken = int(((probs.argmax(1) == y) & fire).sum())
            if fixed / max(1, fixed + broken) < min_fixed_ratio:
                continue
            f1 = f1_score(y, ref, average="macro")
            if f1 > best["dev_f1"] + 1e-9:
                best = dict(tau1=t1, tau2=t2, dev_f1=float(f1), dev_gain=float(f1 - base),
                            fired=int(fire.sum()), fixed=fixed, broken=broken)
    return best


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1); ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def classification_metrics(y: np.ndarray, preds: np.ndarray, probs: Optional[np.ndarray],
                           label_names: Sequence[str]) -> Dict[str, object]:
    out: Dict[str, object] = {
        "Accuracy": float(accuracy_score(y, preds)),
        "F1-Macro": float(f1_score(y, preds, average="macro", zero_division=0)),
    }
    k = len(label_names)
    if k == 3:   # TweetEval official metric = macro-averaged recall
        out["Recall-Macro"] = float(np.mean([((preds == c) & (y == c)).sum() / max(1, (y == c).sum())
                                             for c in range(k)]))
        pos, neg = label_names.index("Positive"), label_names.index("Negative")
        out["F1-PN"] = float(np.mean(f1_score(y, preds, labels=[pos, neg], average=None, zero_division=0)))
    if probs is not None and np.isfinite(probs).all():
        try:
            out["AUC"] = float(roc_auc_score(y, probs[:, 1]) if k == 2 else
                               roc_auc_score(np.eye(k)[y], probs, average="macro", multi_class="ovr"))
        except ValueError:
            pass
        out["ECE"] = expected_calibration_error(probs, y)
    out["report"] = classification_report(y, preds, labels=list(range(k)), target_names=list(label_names),
                                          output_dict=True, zero_division=0)
    out["confusion"] = confusion_matrix(y, preds, labels=list(range(k))).tolist()
    return out


def slice_metrics(y: np.ndarray, preds: np.ndarray, slices: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    res = {}
    for name, mask in slices.items():
        mask = np.asarray(mask, bool)
        if mask.sum() == 0:
            continue
        res[name] = dict(n=int(mask.sum()), accuracy=float((preds[mask] == y[mask]).mean()),
                         f1_macro=float(f1_score(y[mask], preds[mask], average="macro", zero_division=0)))
    return res


if __name__ == "__main__":     # tiny self-test
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    logits = rng.normal(0, 1, (400, 2)); logits[np.arange(400), y] += 0.8
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    margin = np.where(rng.random(400) < 0.8, np.where(y == 1, 0.7, -0.7), np.where(y == 1, -0.7, 0.7))
    nev = np.ones(400); rel = np.full(400, 0.9)
    order = ["Negative", "Positive"]
    best = tune_refinement(probs, y, margin, nev, rel, order)
    ref, fire = conservative_refinement(probs, margin, nev, rel, order, best["tau1"], best["tau2"])
    print("base F1", round(f1_score(y, probs.argmax(1), average='macro'), 4), "tuned", best,
          "refined F1", round(f1_score(y, ref, average='macro'), 4))
    print("prior", ontology_prior(np.array([2.0, 0.0]), np.array([0.0, 1.0]), None, 2, order))
    print({k: v for k, v in classification_metrics(y, ref, probs, order).items() if k not in ("report",)})
