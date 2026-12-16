#!/usr/bin/env python3
"""Select the lexicon threshold q_min on the DEV split (never on test).

Criterion: dev accuracy of a logistic regression trained on the 16 ESO features alone.
Usage: python select_qmin.py --data_dir data/tweeteval --labels 0:Negative,1:Neutral,2:Positive
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eso_ontology import build_lexicon, SentimentOntologyV2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True); ap.add_argument("--labels", default="0:Negative,1:Positive")
ap.add_argument("--grid", type=float, nargs="+", default=[0.60, 0.65, 0.70, 0.75, 0.80])
ap.add_argument("--max_train", type=int, default=0, help="subsample train for speed (0 = all)")
ap.add_argument("--out", default=None)
a = ap.parse_args()
names = {int(k): v for k, v in (x.split(":") for x in a.labels.split(","))}
def read(split):
    df = pd.read_csv(os.path.join(a.data_dir, f"{split}.csv"))
    t = next(c for c in df.columns if c.lower() in {"text", "sentence", "review", "tweet"})
    return df[t].astype(str).tolist(), df["label"].astype(int).values
Xtr_t, ytr = read("train"); Xdv_t, ydv = read("dev")
if a.max_train and len(Xtr_t) > a.max_train:
    idx = np.random.default_rng(13).choice(len(Xtr_t), a.max_train, replace=False)
    Xtr_t = [Xtr_t[i] for i in idx]; ytr = ytr[idx]
res = {}
for q in a.grid:
    t0 = time.time()
    lex, rep = build_lexicon(Xtr_t, ytr.tolist(), names, "SEL", "SEL", min_df=0, q_min=q)
    o = SentimentOntologyV2.from_lexicon(lex)
    f = lambda texts: np.vstack([o.analyse(t)[0] for t in texts])
    Ftr, Fdv = f(Xtr_t), f(Xdv_t); sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=3000).fit(sc.transform(Ftr), ytr); p = clf.predict(sc.transform(Fdv))
    res[q] = dict(entries=rep["kept"], dev_acc=round(float((p == ydv).mean()), 4),
                  dev_f1=round(float(f1_score(ydv, p, average="macro")), 4), dev_coverage=round(float((Fdv[:, 11] > 0).mean()), 4))
    print(q, res[q], f"{time.time() - t0:.0f}s", flush=True)
best = max(res, key=lambda q: (res[q]["dev_f1"], -abs(q - 0.70)))
print("BEST_Q_MIN", best)
if a.out:
    json.dump(dict(results=res, best=best), open(a.out, "w"), indent=2)
