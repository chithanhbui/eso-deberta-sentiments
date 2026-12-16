#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeBERTaV3 + English Sentiment Ontology (ESO v2): training / evaluation / XAI metrics.

Rewritten from train_eval_sentiment_ontology_debuggable.py. Fixes:
  F1  NaN collapse: DeBERTa-v3 + fp16 autocast -> NaN loss -> all-"negative" predictions.
      Default precision is now bf16 (if supported) else fp32; non-finite loss/grad steps are
      skipped and counted; the run aborts if they persist.
  F2  num_labels follows the dataset (SST-2/IMDb = 2, TweetEval = 3). No phantom Neutral class.
  F3  Rule refinement (Eq. 14) generalised to binary tasks; tau1/tau2 tuned on DEV only;
      activation / fixed / broken counts reported on TEST.
  F4  Ontology prior pi is analytic (no learned U), applied only to samples with evidence and
      weighted by reliability r_i; KL uses log_softmax (no log(0)).
  F5  Ontology features: compositional negation / intensifier / downtoner / contrast, log-scaled
      and standardised on TRAIN statistics; optional K-fold cross-fitting on TRAIN.
  F6  Full-document ontology features for long texts (IMDb) even when the transformer
      truncates (head+tail truncation option).
  F7  Stale-result protection: a run is skipped only if its saved config hash matches.
  F8  Outputs for the paper: probabilities, AUC/ECE, per-class report, ontology-defined slices,
      rule statistics, ontology-reliance test, ERASER-style faithfulness, explanation traces,
      parameter / runtime overhead.

Variants:  baseline | raw_concat | raw_gate | dense_concat | dense_gate
           optional suffixes: +cons (Eq. 13 consistency) and +rule (Eq. 14 refinement)
           e.g.  baseline  baseline+rule  raw_gate  raw_gate+cons  raw_gate+cons+rule

NOTE: written and statically checked without a GPU; run the smoke test first:
  python train_eval_eso.py --dataset_dir Dataset --ontology_path ESO_v2_sst2.owl \
     --output_dir runs/smoke --variants baseline raw_gate+cons+rule --seeds 42 \
     --epochs 1 --max_train 512 --max_dev 256 --max_test 256
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer
try:
    from transformers import get_linear_schedule_with_warmup
except ImportError:                                   # very new/old transformers
    def get_linear_schedule_with_warmup(opt, warm, total):
        f = lambda s: s / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm))
        return torch.optim.lr_scheduler.LambdaLR(opt, f)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eso_ontology as eso          # noqa: E402
import eso_eval_utils as eu         # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")
    tcol = next(c for c in df.columns if c.lower() in {"text", "sentence", "review", "tweet"})
    lcol = next(c for c in df.columns if c.lower() in {"label", "sentiment", "class"})
    return df.rename(columns={tcol: "text", lcol: "label"})[["text", "label"]].dropna()


def load_splits(args) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    if args.dataset_dir:
        d = Path(args.dataset_dir)
        train, dev, test = (_read(next(p for p in [d / f"{s}.csv", d / f"{s}.tsv"] if p.exists()))
                            for s in ("train", "dev", "test"))
    else:
        from datasets import load_dataset
        name = args.dataset_name.lower()
        if name == "imdb":
            ds = load_dataset("stanfordnlp/imdb")
            full = ds["train"].to_pandas()[["text", "label"]]
            dev = full.groupby("label", group_keys=False).sample(frac=0.1, random_state=42)
            train = full.drop(dev.index); test = ds["test"].to_pandas()[["text", "label"]]
        elif name == "tweeteval":
            ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
            train, dev, test = (ds[s].to_pandas()[["text", "label"]] for s in ("train", "validation", "test"))
        else:
            raise ValueError("--dataset_name must be imdb or tweeteval (SST-2: use --dataset_dir)")
    labels = sorted(set(train.label.astype(int)) | set(dev.label.astype(int)) | set(test.label.astype(int)))
    if labels == [0, 1]:
        order = ["Negative", "Positive"]
    elif labels == [0, 1, 2]:
        order = ["Negative", "Neutral", "Positive"]          # TweetEval convention
    else:
        raise ValueError(f"Unsupported labels {labels}")
    out = []
    for df, cap in ((train, args.max_train), (dev, args.max_dev), (test, args.max_test)):
        df = df.reset_index(drop=True); df["label"] = df.label.astype(int); df["text"] = df.text.astype(str)
        if cap and len(df) > cap:
            df = df.groupby("label", group_keys=False).sample(frac=cap / len(df), random_state=13).reset_index(drop=True)
        out.append(df)
    train, dev, test = out
    if args.train_fraction < 1.0:
        train = train.groupby("label", group_keys=False).sample(frac=args.train_fraction,
                                                                random_state=args.subsample_seed).reset_index(drop=True)
    return train, dev, test, order


# ---------------------------------------------------------------------------
# Ontology features
# ---------------------------------------------------------------------------

STD_CLIP = 10.0


def standardise(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.clip((X - mu) / sd, -STD_CLIP, STD_CLIP).astype(np.float32)


class OntoFeats:
    """Per-split ontology feature matrix + auxiliary evidence arrays (+ hint texts)."""

    def __init__(self, X, pos, neg, neu, margin, nev, rel, evidence, hints=None):
        self.X, self.pos, self.neg, self.neu = X, pos, neg, neu
        self.margin, self.nev, self.rel, self.evidence = margin, nev, rel, evidence
        self.hints = hints


def compute_feats(onto: eso.SentimentOntologyV2, texts: Sequence[str], keep_evidence: bool,
                  want_hints: bool = False, hint_items: int = 5) -> OntoFeats:
    X, pos, neg, neu, mar, nev, rel, ev, hints = [], [], [], [], [], [], [], [], []
    for t in texts:
        v, e, aux = onto.analyse(t)
        X.append(v); pos.append(aux["pos"]); neg.append(aux["neg"]); neu.append(float(np.expm1(v[2])))
        mar.append(aux["margin"]); nev.append(aux["n_evidence"]); rel.append(aux["reliability"])
        ev.append(e if keep_evidence else None)
        if want_hints:
            hints.append(eso.evidence_to_hint(e, aux, hint_items))
    a = lambda z: np.asarray(z, dtype=np.float32)
    return OntoFeats(np.vstack(X).astype(np.float32), a(pos), a(neg), a(neu), a(mar), a(nev), a(rel), ev,
                     hints if want_hints else None)


def load_external(args) -> Dict[str, "eso.LexEntry"]:
    """Label-independent lexicons (e.g. VADER) merged into every ontology build (full and folds)."""
    ext: Dict = {}
    for spec in args.external_lexicon:
        path, source = spec.rsplit(":", 1)
        if not os.path.exists(path):
            raise FileNotFoundError(f"external lexicon not found: {path}")
        part = eso.load_external_lexicon(path, source)
        log(f"[ONTO] external lexicon {source}: {len(part)} entries")
        ext = eso.merge_lexicons(ext, part)          # earlier specs keep precedence (frequency 0 = always kept)
    return ext


def build_ontologies(args, train: pd.DataFrame, order: List[str], ext: Dict):
    names = {i: n for i, n in enumerate(order)}
    rebuild = args.rebuild_ontology or args.train_fraction < 1.0
    if rebuild:
        log("[ONTO] Rebuilding lexicon from the (sub-sampled) TRAIN split only")
        lex, rep = eso.build_lexicon(train.text.tolist(), train.label.tolist(), names, args.onto_tag,
                                     args.onto_domain, min_df=args.onto_min_df, q_min=args.onto_q_min)
        induced = rep["kept"]
    else:
        loaded = eso.SentimentOntologyV2(args.ontology_path)
        lex = {" ".join(k): v for k, v in loaded.lex.items()}; induced = len(lex)
        rep = dict(kept=induced, source_file=os.path.basename(args.ontology_path))
        log(f"[ONTO] loaded {induced} lexicon entries from {args.ontology_path}")
    if ext:
        lex = eso.merge_lexicons(lex, ext)          # dataset-induced entries take precedence
        rep["external_entries"] = len(ext); rep["kept_total_after_merge"] = len(lex)
    full = eso.SentimentOntologyV2.from_lexicon(lex)
    n_ext = sum(1 for k, e in lex.items() if k in ext and e is ext[k])
    rep["entries_from_external"] = n_ext
    log(f"[ONTO] lexicon: {len(lex)} entries ({len(lex) - n_ext} induced from train, {n_ext} from external lexicons)")
    if args.save_ontology:
        Path(args.save_ontology).parent.mkdir(parents=True, exist_ok=True)
        eso.write_owl(args.save_ontology, lex, eso.curated_cues(), rep,
                      title=f"English Sentiment Ontology (ESO) - {args.onto_tag}")
        log(f"[ONTO] saved {args.save_ontology}")
    return full, names


def train_features(args, full, train: pd.DataFrame, names, ext: Dict, want_hints: bool) -> OntoFeats:
    if args.crossfit_k <= 1:
        return compute_feats(full, train.text.tolist(), False, want_hints, args.hint_items)
    from sklearn.model_selection import StratifiedKFold
    log(f"[ONTO] {args.crossfit_k}-fold cross-fitted TRAIN features" + (" and hints" if want_hints else ""))
    parts: Dict[int, OntoFeats] = {}
    order_idx = []
    for k, (a, b) in enumerate(StratifiedKFold(args.crossfit_k, shuffle=True, random_state=42)
                               .split(train.text, train.label)):
        lex, _ = eso.build_lexicon(train.text.iloc[a].tolist(), train.label.iloc[a].tolist(), names,
                                   args.onto_tag, args.onto_domain, min_df=args.onto_min_df, q_min=args.onto_q_min)
        if ext:
            lex = eso.merge_lexicons(lex, ext)
        parts[k] = compute_feats(eso.SentimentOntologyV2.from_lexicon(lex), train.text.iloc[b].tolist(), False,
                                 want_hints, args.hint_items)
        order_idx.append(b)
    n = len(train); D = eso.SentimentOntologyV2.DIM
    X = np.zeros((n, D), np.float32); arrs = {k: np.zeros(n, np.float32) for k in ("pos", "neg", "neu", "margin", "nev", "rel")}
    hints = [""] * n if want_hints else None
    for k, b in enumerate(order_idx):
        X[b] = parts[k].X
        for name in arrs:
            arrs[name][b] = getattr(parts[k], name)
        if want_hints:
            for j, i in enumerate(b):
                hints[i] = parts[k].hints[j]
    return OntoFeats(X, arrs["pos"], arrs["neg"], arrs["neu"], arrs["margin"], arrs["nev"], arrs["rel"], [None] * n, hints)


# ---------------------------------------------------------------------------
# Torch dataset with dynamic padding, head+tail truncation and optional ontology hint segment
# ---------------------------------------------------------------------------

def build_ids(tok, texts: Sequence[str], hints: Optional[Sequence[str]], max_len: int, head: int, hint_max: int) -> List[List[int]]:
    """[CLS] text [SEP]  or  [CLS] text [SEP] ontology-hint [SEP]; the text is truncated (head+tail) to fit."""
    enc = tok(list(texts), add_special_tokens=False, truncation=False)["input_ids"]
    henc = (tok(list(hints), add_special_tokens=False, truncation=True, max_length=hint_max)["input_ids"]
            if hints is not None else None)
    out = []
    for i, ids in enumerate(enc):
        h = henc[i] if henc is not None else []
        body = max_len - 2 - (len(h) + 1 if h else 0)
        if len(ids) > body:
            ids = ids[:body] if head <= 0 or head >= body else ids[:head] + ids[-(body - head):]
        out.append([tok.cls_token_id] + ids + [tok.sep_token_id] + (h + [tok.sep_token_id] if h else []))
    return out


class TextDS(Dataset):
    def __init__(self, df, feats: OntoFeats, Xstd: np.ndarray, prior: np.ndarray, tok, max_len, head,
                 use_hints: bool = False, hint_max: int = 32):
        self.ids = build_ids(tok, df.text.tolist(), feats.hints if use_hints else None, max_len, head, hint_max)
        self.y = df.label.values.astype(np.int64)
        self.X = Xstd.astype(np.float32); self.rel = feats.rel; self.nev = feats.nev; self.prior = prior
        self.pad = tok.pad_token_id

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return i

    def collate(self, idx: List[int]):
        L = max(len(self.ids[i]) for i in idx)
        ids = torch.full((len(idx), L), self.pad, dtype=torch.long); att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            s = self.ids[i]; ids[r, :len(s)] = torch.tensor(s); att[r, :len(s)] = 1
        t = lambda a: torch.as_tensor(a[idx])
        return dict(input_ids=ids, attention_mask=att, onto=t(self.X), rel=t(self.rel), nev=t(self.nev),
                    prior=t(self.prior), labels=t(self.y), index=torch.as_tensor(idx))


# ---------------------------------------------------------------------------
# Model (Eq. 4-10)
# ---------------------------------------------------------------------------

class ESOModel(nn.Module):
    def __init__(self, backbone: str, num_labels: int, onto_dim: int, fusion: str, proj: str,
                 fusion_dim: int, pooling: str, dropout: float):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone).float()   # FP32 master weights (autocast handles bf16/fp16)
        H = self.backbone.config.hidden_size
        self.fusion, self.proj, self.pooling = fusion, proj, pooling
        self.drop = nn.Dropout(dropout)
        d_o = 0
        if fusion != "none":
            if proj == "dense":
                self.onto_proj = nn.Sequential(nn.Linear(onto_dim, fusion_dim), nn.ReLU())      # Eq. (6)
                d_o = fusion_dim
            else:
                self.onto_proj = nn.Identity(); d_o = onto_dim
            if fusion == "gate":                                                               # Eq. (8)
                self.W_h = nn.Linear(H, d_o, bias=False)
                self.W_f = nn.Linear(d_o, d_o, bias=False)
                self.w_r = nn.Parameter(torch.zeros(d_o))
                self.b_g = nn.Parameter(torch.zeros(d_o))
        self.classifier = nn.Linear(H + d_o, num_labels)                                        # Eq. (10)

    def pool(self, hidden, att):
        if self.pooling == "mean":
            m = att.unsqueeze(-1).float()
            return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)
        return hidden[:, 0]

    def forward(self, input_ids, attention_mask, onto, rel):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = self.pool(out.last_hidden_state, attention_mask).float()
        gate = None
        # the small fusion head runs in fp32 even under fp16 autocast (numerical safety, negligible cost)
        with torch.autocast(device_type=h.device.type, enabled=False):
            if self.fusion == "none":
                z = h
            else:
                o = self.onto_proj(onto.float())
                if self.fusion == "gate":
                    gate = torch.sigmoid(self.W_h(h) + self.W_f(o) + rel.float().unsqueeze(1) * self.w_r + self.b_g)
                    o = gate * o                                                                # Eq. (9)
                z = torch.cat([h, o], dim=1)
            logits = self.classifier(self.drop(z))
        return logits, gate


def parse_variant(v: str) -> Dict[str, object]:
    core, *mods = v.split("+")
    if core == "baseline":
        fusion, proj = "none", "raw"
    else:
        proj, fusion = core.split("_")            # raw_gate -> ("raw","gate")
        assert proj in {"raw", "dense"} and fusion in {"concat", "gate"}, v
    return dict(core=core, fusion=fusion, proj=proj, cons="cons" in mods, rule="rule" in mods, hint="hint" in mods)


def loss_fn(logits, labels, prior, rel, nev, gate, lam, beta):
    ce = F.cross_entropy(logits, labels)
    total, kl_val = ce, torch.zeros((), device=logits.device)
    if lam > 0:
        logp = F.log_softmax(logits.float(), dim=1)
        kl = (prior * (prior.clamp_min(1e-8).log() - logp)).sum(1)                             # KL(pi || y^)
        w = rel.float() * (nev > 0).float()                                                     # reliability-weighted, evidence only
        kl_val = (w * kl).sum() / w.sum().clamp_min(1.0)
        total = total + lam * kl_val
    if gate is not None and beta > 0:
        total = total + beta * gate.abs().mean()
    return total, ce.detach(), kl_val.detach()


# ---------------------------------------------------------------------------
# Train / predict
# ---------------------------------------------------------------------------

def amp_ctx(device, precision):
    if device.type == "cuda" and precision in {"bf16", "fp16"}:
        return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
    return torch.autocast("cpu", enabled=False)


@torch.no_grad()
def predict(model, loader, device, precision, onto_override: Optional[float] = None):
    model.eval(); P, G, I = [], [], []
    for b in loader:
        onto = b["onto"].to(device)
        rel = b["rel"].to(device)
        if onto_override is not None:
            onto = torch.full_like(onto, onto_override); rel = torch.zeros_like(rel)
        with amp_ctx(device, precision):
            logits, gate = model(b["input_ids"].to(device), b["attention_mask"].to(device), onto, rel)
        P.append(torch.softmax(logits.float(), 1).cpu()); I.append(b["index"])
        G.append(gate.float().mean(1).cpu() if gate is not None else torch.full((len(b["index"]),), float("nan")))
    order = torch.cat(I).argsort()
    return torch.cat(P)[order].numpy(), torch.cat(G)[order].numpy()


class DeadlineReached(Exception):
    """Raised to stop cleanly before the Kaggle quota/session runs out (progress is checkpointed)."""


def save_ckpt(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)                     # atomic: a kill during saving never leaves a corrupt checkpoint
    json.dump(dict(stage=payload.get("stage"), epoch=payload.get("epoch"), group_hash=payload.get("group_hash"),
                   saved=time.strftime("%Y-%m-%d %H:%M:%S")), open(path.with_suffix(".json"), "w"))
    log(f"[CKPT] saved {path} ({path.stat().st_size / 1e9:.2f} GB)")


def load_ckpt(path: Path) -> Dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                          # older torch without weights_only
        return torch.load(path, map_location="cpu")


def rng_state() -> Dict:
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(st: Dict) -> None:
    random.setstate(st["py"]); np.random.set_state(st["np"]); torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def padded_tokens(ds, batch_size: int, seed: int = 0) -> float:
    """Tokens processed per epoch with dynamic padding (one random batch order)."""
    L = np.array([len(x) for x in ds.ids]); perm = np.random.default_rng(seed).permutation(len(L))
    return float(sum(L[perm[i:i + batch_size]].max() * len(perm[i:i + batch_size]) for i in range(0, len(L), batch_size)))


def speed_reference(root: Optional[str], precision: str, long_seq: bool) -> Optional[float]:
    """Median seconds per padded training token measured in earlier runs (smoke or completed runs)."""
    if not root or not Path(root).exists():
        return None
    vals = []
    for f in Path(root).rglob("metrics.json"):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        m, st = d.get("metrics", {}), d.get("setting", {})
        v = m.get("sec_per_padded_token")
        if v and st.get("precision") == precision:
            ref_long = (st.get("max_length") or 128) > 256
            vals.append(v * (1.3 if long_seq and not ref_long else 1 / 1.3 if ref_long and not long_seq else 1.0))
    return float(np.median(vals)) if vals else None


class NumericalCollapse(RuntimeError):
    """fp16 numerical failure of one model; the caller retrains that model in fp32."""


def train_variant(args, spec, data, device, seed, order, ckpt: Path, group_hash: str, timing: Dict):
    """Train one (core, cons) model. Resumes from `ckpt` if it exists; checkpoints and raises
    DeadlineReached when the next epoch would not finish before args.deadline."""
    seed_everything(seed)
    tr_ds, dv_ds = data["train_ds"], data["dev_ds"]
    model = ESOModel(args.model_name, len(order), eso.SentimentOntologyV2.DIM, spec["fusion"], spec["proj"],
                     args.fusion_dim, args.pooling, args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_added = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("backbone."))
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "norm")
    groups = [
        dict(params=[p for n, p in model.named_parameters() if n.startswith("backbone.") and not any(k in n for k in no_decay)],
             lr=args.lr, weight_decay=args.weight_decay),
        dict(params=[p for n, p in model.named_parameters() if n.startswith("backbone.") and any(k in n for k in no_decay)],
             lr=args.lr, weight_decay=0.0),
        dict(params=[p for n, p in model.named_parameters() if not n.startswith("backbone.")],
             lr=args.head_lr, weight_decay=0.0),
    ]
    opt = torch.optim.AdamW(groups)
    g = torch.Generator(); g.manual_seed(seed)
    tl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, generator=g, collate_fn=tr_ds.collate,
                    num_workers=args.num_workers)
    dl = DataLoader(dv_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=dv_ds.collate)
    steps = math.ceil(len(tl) / args.grad_accum) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(args.warmup_ratio * steps), steps)
    use_scaler = args.precision == "fp16" and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    lam = args.lambda_cons if spec["cons"] else 0.0
    beta = args.beta_sparse if spec["fusion"] == "gate" else 0.0
    base_info = dict(n_params=n_params, n_added_params=n_added)

    start_ep, best_f1, best_state, history, bad_steps, patience, prev_time, resumed = 1, -1.0, None, [], 0, 0, 0.0, 0
    if ckpt.exists():
        st = load_ckpt(ckpt)
        if st.get("group_hash") != group_hash:
            log(f"[RESUME] {ckpt.name}: configuration changed -> checkpoint ignored")
        elif st["stage"] == "trained":                          # training finished, evaluation was cut off
            model.load_state_dict(st["best_state"]); log(f"[RESUME] {ckpt.name}: trained model loaded, evaluating")
            return model, st["info"]
        else:
            model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
            if use_scaler and st.get("scaler"):
                scaler.load_state_dict(st["scaler"])
            g.set_state(st["gen"]); set_rng_state(st["rng"])
            start_ep = st["epoch"] + 1; best_f1 = st["best_f1"]; history = st["history"]; bad_steps = st["bad_steps"]
            patience = st["patience"]; prev_time = st["train_time"]; resumed = st["epoch"]
            best_state = st["best_state"] if st["best_state"] is not None else {k: v.clone() for k, v in st["model"].items()}
            del st
            log(f"[RESUME] {spec['core']} cons={spec['cons']} seed={seed}: continuing at epoch {start_ep}")

    def checkpoint(ep_done: int, t_start: float):
        save_ckpt(ckpt, dict(group_hash=group_hash, stage="training", epoch=ep_done, model=model.state_dict(),
                             opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict() if use_scaler else None,
                             gen=g.get_state(), rng=rng_state(), best_f1=best_f1,
                             best_state=None if patience == 0 else best_state,     # patience 0 -> best == current model
                             history=history, bad_steps=bad_steps, patience=patience,
                             train_time=prev_time + time.time() - t_start))

    t0 = time.time(); epochs_here = 0
    stopped_early = bool(history) and patience >= args.patience
    for ep in range(start_ep, args.epochs + 1):
        if stopped_early:
            break
        est = timing.get("epoch_s")
        if args.deadline and est and time.time() + 1.15 * est + 240 > args.deadline:
            if history and not args.no_ckpt:
                checkpoint(ep - 1, t0)
            raise DeadlineReached(f"epoch {ep} (~{est / 60:.0f} min) would end after the deadline")
        if args.debug_stop_after_epochs and epochs_here >= args.debug_stop_after_epochs:
            checkpoint(ep - 1, t0)
            raise DeadlineReached("debug_stop_after_epochs")
        model.train(); run_ce = run_kl = 0.0; nb = 0; te = time.time()
        opt.zero_grad(set_to_none=True)
        for step, b in enumerate(tl, 1):
            with amp_ctx(device, args.precision):
                logits, gate = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                                     b["onto"].to(device), b["rel"].to(device))
            cur_lam = lam * (1 - (ep - 1) / args.epochs) if args.anneal_cons else lam
            loss, ce, kl = loss_fn(logits.float(), b["labels"].to(device), b["prior"].to(device), b["rel"].to(device),
                                   b["nev"].to(device), gate, cur_lam, beta)
            if not torch.isfinite(loss):
                bad_steps += 1; opt.zero_grad(set_to_none=True)
                log(f"[WARN] non-finite loss at epoch {ep} step {step} (total {bad_steps})")
                if bad_steps > args.max_bad_steps:
                    raise NumericalCollapse("too many non-finite training steps")
                continue
            scaler.scale(loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(tl):
                scaler.unscale_(opt)
                gn = nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                if not torch.isfinite(gn):
                    bad_steps += 1; opt.zero_grad(set_to_none=True); scaler.update(); continue
                scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(set_to_none=True)
            run_ce += float(ce); run_kl += float(kl); nb += 1
            if step % args.print_every == 0:
                log(f"  ep{ep} step {step}/{len(tl)} ce={run_ce / nb:.4f} kl={run_kl / nb:.4f}")
        t_train = time.time() - te; td = time.time()
        probs, _ = predict(model, dl, device, args.precision)
        if not np.isfinite(probs).all():
            raise NumericalCollapse("non-finite dev probabilities (numerical collapse)")
        dev_f1 = float(eu.f1_score(dv_ds.y, probs.argmax(1), average="macro"))
        history.append(dict(epoch=ep, train_ce=run_ce / max(1, nb), train_kl=run_kl / max(1, nb), dev_f1=dev_f1,
                            dev_acc=float((probs.argmax(1) == dv_ds.y).mean()),
                            pred_dist=np.bincount(probs.argmax(1), minlength=len(order)).tolist(),
                            epoch_train_s=t_train, epoch_dev_s=time.time() - td))
        epochs_here += 1
        timing["epoch_s"] = max(timing.get("epoch_s") or 0.0, time.time() - te)     # measured, conservative
        log(f"[EPOCH] {spec['core']} seed={seed} ep={ep} dev_f1={dev_f1:.4f} pred_dist={history[-1]['pred_dist']} "
            f"({(time.time() - te) / 60:.1f} min)")
        if dev_f1 > best_f1 + 1e-6:
            best_f1, patience = dev_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                log("[EARLY STOP]"); break
        if args.ckpt_every_epoch and not args.no_ckpt and ep < args.epochs:
            checkpoint(ep, t0)        # long epochs (IMDb): a forced stop loses at most one epoch
    train_time = prev_time + time.time() - t0
    model.load_state_dict(best_state)
    tr_s = sum(h.get("epoch_train_s", 0.0) for h in history)
    info = dict(history=history, best_dev_f1=best_f1, train_time_s=train_time, non_finite_steps=bad_steps,
                resumed_from_epoch=resumed, **base_info)
    if tr_s > 0 and timing.get("train_tokens"):
        info["sec_per_padded_token"] = tr_s / (len(history) * timing["train_tokens"])
    return model, info


def faithfulness(args, model, tok, onto, df, order, device, preds, n_max, rng, use_hints: bool = False):
    """ERASER-style comprehensiveness / sufficiency of ONTOLOGY evidence vs. random tokens.
    For +hint models the hint is recomputed from the perturbed text, so removing the evidence
    also removes it from the hint (the whole ontology channel is perturbed consistently)."""
    rows = []
    idx = [i for i in range(len(df))][: n_max]
    for i in idx:
        toks = eso.tokenize(df.text.iloc[i])
        _, ev, _ = onto.analyse(df.text.iloc[i])
        span = sorted({j for e in ev if e.polarity != "Neutral" for j in range(e.start, e.end)})
        if not span or len(span) >= len(toks):
            continue
        others = [j for j in range(len(toks)) if j not in set(span)]
        rnd = set(rng.choice(others, size=min(len(span), len(others)), replace=False).tolist())
        variants = {"full": toks, "minus_onto": [t for j, t in enumerate(toks) if j not in set(span)],
                    "only_onto": [t for j, t in enumerate(toks) if j in set(span)],
                    "minus_random": [t for j, t in enumerate(toks) if j not in rnd]}
        texts = [" ".join(v) for v in variants.values()]
        f = compute_feats(onto, texts, False, use_hints, args.hint_items)
        Xs = standardise(f.X, args._mu, args._sd)
        seqs = build_ids(tok, texts, f.hints if use_hints else None, args.max_length, args.head_tokens, args.hint_max_tokens)
        L = max(len(q) for q in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, q in enumerate(seqs):
            ids[r, :len(q)] = torch.tensor(q); att[r, :len(q)] = 1
        with torch.no_grad(), amp_ctx(device, args.precision):
            logits, _ = model(ids.to(device), att.to(device),
                              torch.as_tensor(Xs).to(device), torch.as_tensor(f.rel).to(device))
        p = torch.softmax(logits.float(), 1)[:, int(preds[i])].cpu().numpy()
        rows.append(dict(comp_onto=p[0] - p[1], suff_onto=p[0] - p[2], comp_random=p[0] - p[3]))
    if not rows:
        return {}
    d = pd.DataFrame(rows)
    return dict(n=len(d), comprehensiveness_onto=float(d.comp_onto.mean()), sufficiency_onto=float(d.suff_onto.mean()),
                comprehensiveness_random=float(d.comp_random.mean()),
                comp_onto_minus_random=float((d.comp_onto - d.comp_random).mean()))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir"); ap.add_argument("--dataset_name")
    ap.add_argument("--ontology_path", default=None, help="ESO OWL file (omit with --rebuild_ontology)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--save_ontology", default=None, help="write the lexicon rebuilt from TRAIN as OWL (for release)")
    ap.add_argument("--external_lexicon", nargs="*", default=[], help="path:SOURCE, e.g. vader_lexicon.txt:VADER")
    ap.add_argument("--model_name", default="microsoft/deberta-v3-base")
    ap.add_argument("--variants", nargs="+", default=["baseline", "baseline+rule", "raw_concat", "raw_gate",
                                                      "dense_concat", "dense_gate", "raw_gate+cons", "raw_gate+cons+rule"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 87, 100, 2025])
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=32); ap.add_argument("--eval_batch_size", type=int, default=128)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01); ap.add_argument("--warmup_ratio", type=float, default=0.06)
    ap.add_argument("--max_grad_norm", type=float, default=1.0); ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--head_tokens", type=int, default=0, help="IMDb: 128 => keep first 128 + last (max_len-130) tokens")
    ap.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    ap.add_argument("--fusion_dim", type=int, default=64)
    ap.add_argument("--lambda_cons", type=float, default=0.1); ap.add_argument("--anneal_cons", action="store_true")
    ap.add_argument("--beta_sparse", type=float, default=1e-4)
    ap.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    ap.add_argument("--max_bad_steps", type=int, default=20)
    ap.add_argument("--crossfit_k", type=int, default=0, help="K-fold cross-fitted TRAIN ontology features (0=off)")
    ap.add_argument("--rebuild_ontology", action="store_true", help="mine lexicon from TRAIN in memory")
    ap.add_argument("--onto_tag", default="DATA"); ap.add_argument("--onto_domain", default="General")
    ap.add_argument("--onto_min_df", type=int, default=0, help="0 = auto"); ap.add_argument("--onto_q_min", type=float, default=0.70)
    ap.add_argument("--train_fraction", type=float, default=1.0); ap.add_argument("--subsample_seed", type=int, default=13)
    ap.add_argument("--max_train", type=int, default=0); ap.add_argument("--max_dev", type=int, default=0)
    ap.add_argument("--max_test", type=int, default=0)
    ap.add_argument("--faithfulness_n", type=int, default=500); ap.add_argument("--explain_n", type=int, default=200)
    ap.add_argument("--num_workers", type=int, default=0); ap.add_argument("--print_every", type=int, default=200)
    ap.add_argument("--skip_completed", action="store_true")
    ap.add_argument("--run_tag", default="", help="suffix for all_runs/summary files (parallel processes)")
    ap.add_argument("--extra_test", nargs="*", default=[], help="cross-domain test sets: name=dir (dir has test.csv)")
    ap.add_argument("--extra_test_max", type=int, default=5000)
    ap.add_argument("--extra_max_length", type=int, default=0, help="0 = same as --max_length")
    ap.add_argument("--extra_head_tokens", type=int, default=-1, help="-1 = same as --head_tokens")
    ap.add_argument("--keep_text_max", type=int, default=20000, help="drop text column from predictions.csv above this size")
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time; stop cleanly (with checkpoint) before it")
    ap.add_argument("--speed_ref_dir", default=None, help="folder with earlier metrics.json to estimate epoch time")
    ap.add_argument("--no_ckpt", action="store_true", help="never checkpoint mid-training (start a model only if it can finish)")
    ap.add_argument("--debug_stop_after_epochs", type=int, default=0, help="test: checkpoint + stop after N epochs")
    ap.add_argument("--ckpt_every_epoch", action="store_true", help="also checkpoint after every epoch (long epochs)")
    ap.add_argument("--hint_max_tokens", type=int, default=32, help="max tokens of the ontology hint segment (+hint variants)")
    ap.add_argument("--hint_items", type=int, default=5, help="max evidence items per polarity in the hint")
    args = ap.parse_args()

    if not args.ontology_path and not args.rebuild_ontology and args.train_fraction >= 1.0:
        ap.error("--ontology_path is required unless --rebuild_ontology is given")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.precision == "auto":
        # native bf16 needs compute capability >= 8 (A100, L4, RTX 30xx+); T4/V100 -> fp32
        args.precision = "bf16" if device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else "fp32"
    if args.precision == "fp16" and "deberta" in args.model_name.lower():
        log("[WARN] DeBERTa-v3 + fp16 is the configuration that produced NaN collapse before; prefer bf16/fp32.")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    log(f"[INFO] device={device} ({gpu}) precision={args.precision} model={args.model_name}")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    # ---- run identity (config hash) is known before any heavy work: skip finished jobs in seconds ----
    onto_sha = (sha256_file(args.ontology_path) if args.ontology_path and not (args.rebuild_ontology or args.train_fraction < 1)
                else "rebuilt")
    for spec_e in args.external_lexicon:                    # the CONTENT of external lexicons is part of the run identity
        pth = spec_e.rsplit(":", 1)[0]
        onto_sha += "|" + spec_e.rsplit(":", 1)[1] + ":" + (sha256_file(pth)[:16] if os.path.exists(pth) else "missing")
    hash_skip = {"seeds", "variants", "skip_completed", "print_every", "num_workers", "output_dir", "explain_n",
                 "eval_batch_size", "run_tag", "save_ontology", "keep_text_max", "deadline", "speed_ref_dir",
                 "no_ckpt", "debug_stop_after_epochs", "ckpt_every_epoch", "external_lexicon"}
    cfg = {k: val for k, val in vars(args).items() if not k.startswith("_") and k not in hash_skip}
    run_hash = lambda v, seed: hashlib.md5(json.dumps(dict(cfg=cfg, v=v, seed=seed, onto=onto_sha), sort_keys=True, default=str).encode()).hexdigest()

    def is_done(v, seed):
        mf = out / v.replace("+", "_") / f"seed_{seed}" / "metrics.json"
        try:
            return args.skip_completed and json.load(open(mf)).get("config_hash") == run_hash(v, seed)
        except Exception:
            return False
    if all(is_done(v, sd) for v in args.variants for sd in args.seeds):
        log(f"[SKIP ALL] every variant x seed in {out} is already complete"); return
    if args.deadline and args.deadline - time.time() < 300:
        log("[DEADLINE] less than 5 minutes left: not starting"); return

    train, dev, test, order = load_splits(args)
    log(f"[DATA] train/dev/test = {len(train)}/{len(dev)}/{len(test)} labels={order} "
        f"train dist={train.label.value_counts().sort_index().tolist()}")
    ext = load_external(args)
    want_hints = any(parse_variant(v)["hint"] for v in args.variants)
    full, names = build_ontologies(args, train, order, ext)
    ftr = train_features(args, full, train, names, ext, want_hints)
    fdv = compute_feats(full, dev.text.tolist(), False, want_hints, args.hint_items)
    fte = compute_feats(full, test.text.tolist(), True, want_hints, args.hint_items)
    if want_hints:
        log(f"[HINT] example: {test.text.iloc[0][:120]!r} -> {fte.hints[0]!r}")
    # Robust z-scoring of the 16 ontology features. A feature that is (near-)constant on the cross-fitted TRAIN
    # features but not on dev/test (typical with 1 % data: e.g. no high-intensity entry in any fold lexicon) would
    # otherwise be divided by ~1e-6 and overflow fp16 (max 65504) -> NaN. Such features keep unit scale, and all
    # standardised values are clipped to +-STD_CLIP.
    mu, sd_raw = ftr.X.mean(0), ftr.X.std(0)
    sd = np.where(sd_raw < 1e-3, 1.0, sd_raw)
    args._mu, args._sd = mu, sd
    if (sd_raw < 1e-3).any():
        log(f"[ONTO] near-constant train features kept at unit scale: "
            f"{[eso.SentimentOntologyV2.FEATURE_NAMES[i] for i in np.where(sd_raw < 1e-3)[0]]}")
    cov = {s: dict(evidence_coverage=float((f.nev > 0).mean()), mean_reliability=float(f.rel[f.nev > 0].mean()) if (f.nev > 0).any() else 0.0)
           for s, f in (("train", ftr), ("dev", fdv), ("test", fte))}
    log(f"[ONTO] coverage {json.dumps(cov)}")
    tok = AutoTokenizer.from_pretrained(args.model_name)
    mk_prior = lambda f: eu.ontology_prior(f.pos, f.neg, f.neu if len(order) == 3 else None, len(order), order)
    def make_data(use_hints):
        mk = lambda df, f: TextDS(df, f, standardise(f.X, mu, sd), mk_prior(f), tok, args.max_length, args.head_tokens,
                                  use_hints, args.hint_max_tokens)
        return dict(train_ds=mk(train, ftr), dev_ds=mk(dev, fdv), test_ds=mk(test, fte))
    DATA = {False: make_data(False)}
    if want_hints:
        DATA[True] = make_data(True)
    data = DATA[False]
    # ontology-defined evaluation slices (Section IV)
    tt = [eso.tokenize(t) for t in test.text]
    negs, contr = set(eso.NEGATION_CUES), set(eso.CONTRAST_AFTER) | {"although", "though", "despite", "whereas"}
    ints = set(eso.INTENSIFIER_CUES)
    slices = {"negation": np.array([any(w in negs for w in t) for t in tt]),
              "contrast": np.array([any(w in contr for w in t) for t in tt]),
              "intensifier": np.array([any(w in ints for w in t) for t in tt]),
              "no_ontology_evidence": fte.nev == 0,
              "ontology_disagrees_with_gold": (fte.nev > 0) & (np.where(fte.margin > 0, order.index("Positive"), order.index("Negative")) != test.label.values)}

    # cross-domain test sets (ontology = the one built on THIS training split; no target labels used)
    extras = {}
    for spec_x in args.extra_test:
        name, xdir = spec_x.split("=", 1)
        xdf = _read(next(p for p in [Path(xdir) / "test.csv", Path(xdir) / "test.tsv"] if p.exists()))
        xdf = xdf.reset_index(drop=True); xdf["label"] = xdf.label.astype(int); xdf["text"] = xdf.text.astype(str)
        if args.extra_test_max and len(xdf) > args.extra_test_max:
            xdf = xdf.groupby("label", group_keys=False).sample(frac=args.extra_test_max / len(xdf), random_state=13).reset_index(drop=True)
        assert sorted(set(xdf.label)) == list(range(len(order))), f"label set of {name} differs from training labels"
        fx = compute_feats(full, xdf.text.tolist(), False, want_hints, args.hint_items)
        xml = args.extra_max_length or args.max_length
        xht = args.head_tokens if args.extra_head_tokens < 0 else args.extra_head_tokens
        xds = {h: TextDS(xdf, fx, standardise(fx.X, mu, sd), mk_prior(fx), tok, xml, xht, h, args.hint_max_tokens)
               for h in ([False, True] if want_hints else [False])}
        extras[name] = (xdf, fx, xds)
        log(f"[EXTRA] {name}: {len(xdf)} texts, ontology coverage {float((fx.nev > 0).mean()):.3f}")

    setting = dict(dataset=args.dataset_name or Path(args.dataset_dir).name, train_fraction=args.train_fraction,
                   n_train=len(train), crossfit_k=args.crossfit_k, model=args.model_name, max_length=args.max_length,
                   precision=args.precision, gpu=gpu, lambda_cons=args.lambda_cons, onto=onto_sha[:16],
                   external=",".join(sp.rsplit(":", 1)[1] for sp in args.external_lexicon) or "none",
                   n_lexicon=len(full.lex))
    # ---- time estimates for the deadline logic (seconds) ----
    long_seq = args.max_length > 256
    speed = speed_reference(args.speed_ref_dir or str(out.parent), args.precision, long_seq)
    dref = DATA[want_hints]
    tok_train = padded_tokens(dref["train_ds"], args.batch_size)
    tok_dev = padded_tokens(dref["dev_ds"], args.eval_batch_size)
    tok_eval = tok_dev + 3 * padded_tokens(dref["test_ds"], args.eval_batch_size) + \
        sum(2 * padded_tokens(x[2][want_hints], args.eval_batch_size) for x in extras.values()) + \
        4 * min(args.faithfulness_n, len(test)) * float(np.mean([len(x) for x in dref["test_ds"].ids]))
    timing = dict(train_tokens=tok_train,
                  epoch_s=(speed * tok_train + speed / 3 * tok_dev) if speed else None,
                  eval_s=(speed / 3 * tok_eval * 1.3 + 60) if speed else None)
    log(f"[TIME] speed ref = {speed} s/token | est. epoch = "
        f"{(timing['epoch_s'] or 0) / 60:.1f} min | est. evaluation = {(timing['eval_s'] or 0) / 60:.1f} min"
        + (f" | {(args.deadline - time.time()) / 60:.0f} min left before deadline" if args.deadline else ""))

    def make_loader(ds):
        longest = max(len(x) for x in ds.ids)
        bs = args.eval_batch_size if longest <= 256 else max(8, args.eval_batch_size // 4)   # avoid OOM on long texts
        return DataLoader(ds, batch_size=bs, collate_fn=ds.collate)

    def infer(model, ds, fused, ds_nohint=None):
        """One pass of test predictions per trained model (+ one ontology-neutralised pass, + one pass without
        the ontology hint segment for +hint models), reused by every variant of the same trained model."""
        tl = make_loader(ds)
        t0 = time.time(); pte, gte = predict(model, tl, device, args.precision); t_inf = time.time() - t0
        p0 = predict(model, tl, device, args.precision, onto_override=0.0)[0] if fused else None
        pnh = predict(model, make_loader(ds_nohint), device, args.precision)[0] if ds_nohint is not None else None
        return dict(pte=pte, gte=gte, p0=p0, pnh=pnh, t_inf=t_inf)

    def evaluate(spec, fe, df, pr, pdv, sl, rule_cfg):
        pte, gte, p0 = pr["pte"], pr["gte"], pr["p0"]
        preds = pte.argmax(1); fired = np.zeros(len(preds), bool)
        y = df.label.values
        if spec["rule"] and rule_cfg.get("fired", 0) > 0:
            preds, fired = eu.conservative_refinement(pte, fe.margin, fe.nev, fe.rel, order, rule_cfg["tau1"], rule_cfg["tau2"])
        m = eu.classification_metrics(y, preds, pte, order)
        if sl is not None:
            m["slices"] = eu.slice_metrics(y, preds, sl)
        if spec["rule"]:
            base = pte.argmax(1)
            m["rule"] = dict(tuned_on_dev=rule_cfg, test_fired=int(fired.sum()), test_activation_rate=float(fired.mean()),
                             test_fixed=int(((preds == y) & fired).sum()), test_broken=int(((base == y) & fired).sum()))
        if p0 is not None:     # ontology reliance: neutralise the ontology branch (standardised 0 = train mean)
            m["ontology_reliance"] = dict(acc_drop=float((pte.argmax(1) == y).mean() - (p0.argmax(1) == y).mean()),
                                          pred_change_rate=float((p0.argmax(1) != pte.argmax(1)).mean()),
                                          mean_gate=float(np.nanmean(gte)) if spec["fusion"] == "gate" else None)
        if pr.get("pnh") is not None:     # reliance on the ontology hint segment: drop the hint at test time
            pnh = pr["pnh"]
            m["hint_reliance"] = dict(acc_drop=float((pte.argmax(1) == y).mean() - (pnh.argmax(1) == y).mean()),
                                      pred_change_rate=float((pnh.argmax(1) != pte.argmax(1)).mean()))
        m["inference_ms_per_sample"] = 1000 * pr["t_inf"] / len(df)
        pdf = df.copy() if len(df) <= args.keep_text_max else df[["label"]].copy()
        pdf["pred"] = preds; pdf["pred_model"] = pte.argmax(1); pdf["rule_fired"] = fired
        for j, name in enumerate(order):
            pdf[f"prob_{name}"] = pte[:, j]
        pdf["onto_margin"] = fe.margin; pdf["onto_n_evidence"] = fe.nev; pdf["onto_reliability"] = fe.rel; pdf["gate_mean"] = gte
        if spec["hint"] and fe.hints is not None and "text" in pdf:
            pdf["onto_hint"] = fe.hints
        return m, pdf, preds, pte, fired

    # one training per (core, cons); "+rule" is a post-hoc evaluation of the same model
    groups: Dict[Tuple[str, bool, bool], List[str]] = {}
    for v in args.variants:
        sp = parse_variant(v); groups.setdefault((sp["core"], sp["cons"], sp["hint"]), []).append(v)

    rows = []
    try:
      for seed in args.seeds:
        for (core, cons, hint), vlist in groups.items():
            todo = []
            for v in vlist:
                run_dir = out / v.replace("+", "_") / f"seed_{seed}"
                cfg_hash = run_hash(v, seed)
                mfile = run_dir / "metrics.json"
                if is_done(v, seed):
                    log(f"[SKIP] {v} seed={seed} (same config hash)"); rows.append(json.load(open(mfile))["row"])
                else:
                    todo.append((v, run_dir, cfg_hash))
            if not todo:
                continue
            spec_train = parse_variant(vlist[0]); fused = spec_train["fusion"] != "none"
            ckpt = out / "_resume" / f"{core}{'_cons' if cons else ''}{'_hint' if hint else ''}_seed{seed}.pt"
            group_hash = hashlib.md5(json.dumps(dict(cfg=cfg, core=core, cons=cons, hint=hint, seed=seed, onto=onto_sha),
                                                sort_keys=True, default=str).encode()).hexdigest()
            data = DATA[hint]
            side = ckpt.with_suffix(".json")
            stage = json.load(open(side)).get("stage") if side.exists() and ckpt.exists() else None
            if args.deadline and timing["epoch_s"]:
                left = args.deadline - time.time()
                need = (timing["eval_s"] if stage == "trained" else
                        timing["epoch_s"] * (args.epochs if args.no_ckpt else 1) + (timing["eval_s"] if args.no_ckpt else 0) + 240)
                if left < need:
                    raise DeadlineReached(f"next model {core} cons={cons} hint={hint} seed={seed} needs ~{need / 60:.0f} min, {left / 60:.0f} min left")
            log(f"[RUN] train core={core} cons={cons} hint={hint} seed={seed} -> evaluates {[t[0] for t in todo]}"
                + (f" (resuming from {stage} checkpoint)" if stage else ""))
            g0 = time.time()
            try:
                model, info = train_variant(args, spec_train, data, device, seed, order, ckpt, group_hash, timing)
            except NumericalCollapse as exc:
                if args.precision == "fp32":
                    raise
                log(f"[WARN] {exc} with {args.precision} -> retraining core={core} cons={cons} hint={hint} seed={seed} in fp32")
                for f in (ckpt, ckpt.with_suffix(".json")):
                    if f.exists():
                        f.unlink()
                prec0 = args.precision; args.precision = "fp32"
                try:
                    model, info = train_variant(args, spec_train, data, device, seed, order, ckpt, group_hash, timing)
                    info["precision_fallback"] = "fp32"
                except BaseException:
                    args.precision = prec0
                    raise
                group_fp32 = prec0
            else:
                group_fp32 = None
            if args.deadline and timing["eval_s"] and time.time() + 1.2 * timing["eval_s"] + 60 > args.deadline:
                save_ckpt(ckpt, dict(group_hash=group_hash, stage="trained", epoch=len(info["history"]),
                                     best_state=model.state_dict(), info=info))
                raise DeadlineReached("training finished but evaluation would not fit")
            e0 = time.time()
            pdv, _ = predict(model, make_loader(data["dev_ds"]), device, args.precision)
            pr_test = infer(model, data["test_ds"], fused, DATA[False]["test_ds"] if hint else None)
            pr_extra = {name: infer(model, xds[hint], fused) for name, (xdf, fx, xds) in extras.items()}
            faith = (faithfulness(args, model, tok, full, test, order, device, pr_test["pte"].argmax(1),
                                  args.faithfulness_n, np.random.default_rng(seed), hint) if args.faithfulness_n > 0 else {})
            rule_cfg = (eu.tune_refinement(pdv, data["dev_ds"].y, fdv.margin, fdv.nev, fdv.rel, order)
                        if any(parse_variant(t[0])["rule"] for t in todo) else {})
            info["eval_time_s"] = time.time() - e0
            if group_fp32:                       # evaluation of this model ran in fp32 too; restore for the next model
                args.precision = group_fp32
            info["group_wall_s"] = time.time() - g0
            timing["eval_s"] = max(timing.get("eval_s") or 0.0, info["eval_time_s"] * 1.1)   # learn from measurement
            for v, run_dir, cfg_hash in todo:
                spec = parse_variant(v); run_dir.mkdir(parents=True, exist_ok=True)
                m, pdf, preds, pte, fired = evaluate(spec, fte, test, pr_test, pdv, slices, rule_cfg)
                m["faithfulness"] = faith
                m.update(info)
                pdf.to_csv(run_dir / "predictions.csv", index=False)
                y = test.label.values
                with open(run_dir / "explanations.jsonl", "w", encoding="utf-8") as fh:
                    for i in range(min(args.explain_n, len(test))):
                        ex = full.explanation(test.text.iloc[i], prediction=order[int(preds[i])], prob=float(pte[i].max()),
                                              refined_from=order[int(pte[i].argmax())] if fired[i] else None)
                        ex["gold"] = order[int(y[i])]
                        if spec["hint"] and fte.hints is not None:
                            ex["ontology_hint_input"] = fte.hints[i]     # the verbalised evidence the model actually read
                        fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
                m["extra_tests"] = {}
                for name, (xdf, fx, xds) in extras.items():
                    mx, pdx, *_ = evaluate(spec, fx, xdf, pr_extra[name], pdv, None, rule_cfg)
                    mx.pop("report", None); m["extra_tests"][name] = mx
                    pdx.to_csv(run_dir / f"predictions_extra_{name}.csv", index=False)
                row = dict(variant=v, seed=seed, Accuracy=m["Accuracy"], F1_Macro=m["F1-Macro"], AUC=m.get("AUC"),
                           ECE=m.get("ECE"), Recall_Macro=m.get("Recall-Macro"), best_dev_f1=info["best_dev_f1"],
                           n_added_params=info["n_added_params"], train_time_s=info["train_time_s"])
                for name in extras:
                    row[f"{name}_Accuracy"] = m["extra_tests"][name]["Accuracy"]; row[f"{name}_F1_Macro"] = m["extra_tests"][name]["F1-Macro"]
                json.dump(dict(config_hash=cfg_hash, setting=setting, variant=v, seed=seed, row=row, metrics=m, coverage=cov),
                          open(run_dir / "metrics.json", "w"), indent=2, default=float)
                rows.append(row); log(f"[RESULT] {json.dumps(row, default=float)}")
                tag = f"_{args.run_tag}" if args.run_tag else ""
                pd.DataFrame(rows).to_csv(out / f"all_runs{tag}.csv", index=False)
            log(f"[TIME] train {info['train_time_s'] / 60:.1f} min | eval {info['eval_time_s'] / 60:.1f} min | group {info['group_wall_s'] / 60:.1f} min")
            for f in (ckpt, side):
                if f.exists():
                    f.unlink()
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    except DeadlineReached as e:
        log(f"[DEADLINE] stopped cleanly: {e}")
        json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), reason=str(e)), open(out / f"deadline_stop{'_' + args.run_tag if args.run_tag else ''}.json", "w"))
    if not rows:
        log("[DONE] nothing to run"); return
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c not in ("variant",):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    agg = df.drop(columns=["seed"]).groupby("variant").agg(["mean", "std"]).round(4)
    tag = f"_{args.run_tag}" if args.run_tag else ""
    agg.to_csv(out / f"summary_mean_std{tag}.csv")
    log("[DONE]\n" + agg[["Accuracy", "F1_Macro"]].to_string())


if __name__ == "__main__":
    main()
