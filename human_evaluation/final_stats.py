"""Statistics of the rating study reported in Section V-G and Fig. 8 (writes final_stats.json).

Usage:  python human_evaluation/final_stats.py   (any working directory)
"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import pandas as pd, numpy as np, json
from analyze_heval import load_rater, qwk, kripp_alpha, cohen, boot_ci
from scipy.stats import mannwhitneyu
key = pd.read_csv("rating_key.csv", encoding="utf-8-sig").set_index("id")
key["control"] = key.control.astype(str).str.lower().eq("true"); key["ok"] = key.prediction_correct.astype(str).str.lower().eq("true")
A = load_rater("ratings_rater_A_human.xlsx", "Người chấm A").reindex(key.index); B = load_rater("ratings_rater_B_llm.xlsx", "Người chấm B").reindex(key.index)
ALIGNED = [f"E{i:03d}" for i in range(1, 75) if i != 63]          # rows whose ratings verifiably belong to their item
A.loc[~A.index.isin(ALIGNED)] = np.nan
real, ctrl = ~key.control, key.control
S = {}
def block(R, mask_real, mask_ctrl, k):
    v = R.loc[mask_real, k].dropna(); lo, hi = boot_ci(v)
    c = R.loc[mask_ctrl, k].dropna()
    return dict(n=int(len(v)), mean=v.mean(), sd=v.std(), lo=lo, hi=hi,
                sst=R.loc[mask_real & (key.dataset == "SST-2"), k].mean(), tw=R.loc[mask_real & (key.dataset == "TweetEval"), k].mean(),
                ok=R.loc[mask_real & key.ok, k].mean(), wrong=R.loc[mask_real & ~key.ok, k].mean(),
                ctrl=c.mean(), n_ctrl=int(len(c)), p_ctrl=mannwhitneyu(c, v, alternative="less").pvalue,
                p_ds=mannwhitneyu(R.loc[mask_real & (key.dataset == "SST-2"), k].dropna(), R.loc[mask_real & (key.dataset == "TweetEval"), k].dropna()).pvalue,
                ge4=(v >= 4).mean(), le2=(v <= 2).mean())
inA = key.index.isin(ALIGNED)
for k in ("C1", "C2", "C3", "C5"):
    S[k] = {"A": block(A, real & inA, ctrl & inA, k), "B": block(B, real, ctrl, k), "B_sub": block(B, real & inA, ctrl & inA, k)}
    a, b = A.loc[real & inA, k].to_numpy(float), B.loc[real & inA, k].to_numpy(float)
    S[k]["agree"] = dict(qwk=qwk(a, b), alpha=kripp_alpha(a, b), within1=np.mean(np.abs(a - b) <= 1), exact=np.mean(a == b), diff=np.mean(a - b))
for who, R, m in (("A", A, real & inA), ("B", B, real)):
    s = R.loc[m, "C4"].dropna(); app = s.isin(["Đúng", "Sai"])
    S[f"C4_{who}"] = dict(n=int(len(s)), applicable=int(app.sum()), correct=int((s[app] == "Đúng").sum()), share=(s[app] == "Đúng").mean())
    l = R.loc[m, "label"].dropna()
    S[f"lab_{who}"] = dict(n=int(len(l)), acc=(l == key.gold[l.index]).mean(),
                           acc_sst=(l == key.gold[l.index])[key.dataset[l.index] == "SST-2"].mean(),
                           acc_tw=(l == key.gold[l.index])[key.dataset[l.index] == "TweetEval"].mean(),
                           agree_model=(l == key.prediction[l.index]).mean())
m = real & inA
S["C4_agree"] = dict(exact=(A.loc[m, "C4"] == B.loc[m, "C4"]).mean(), kappa=cohen(A.loc[m, "C4"], B.loc[m, "C4"]))
S["lab_agree"] = dict(exact=(A.loc[m, "label"] == B.loc[m, "label"]).mean(), kappa=cohen(A.loc[m, "label"], B.loc[m, "label"]))
S["subset"] = dict(n_aligned=len(ALIGNED), real=int(m.sum()), ctrl=int((ctrl & inA).sum()), sst=int((m & (key.dataset == "SST-2")).sum()),
                   tw=int((m & (key.dataset == "TweetEval")).sum()), wrong=int((m & ~key.ok).sum()), model_acc_sample=key.loc[real, "ok"].mean())
json.dump(S, open("final_stats.json", "w"), indent=1, default=float, ensure_ascii=False)
for k, v in S.items(): print(k, json.dumps(v, default=lambda x: round(float(x), 3), ensure_ascii=False))
