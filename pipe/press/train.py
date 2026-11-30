"""One exPressV2 fit (training -> early stopping -> predictions for the apply matches).

Settings (paper Sec. 3.2 + design choices): Adam lr 1e-4, weight decay 1e-5, batch 64, gradient-norm clipping 2.0, weighted BCE (pos_weight = negatives/positives among the training samples).
Early stopping: use the weights of the epoch with the lowest weighted BCE on the last 20% of the training pool by date (valid) (same as the val_loss monitoring of the public code).
xPr: the weighted BCE counts positives pos_weight times, so the output odds are inflated by pos_weight. To get a probability, the sigmoid of logit − log(pos_weight) is used
     (prior correction, uses only a training constant). The uncorrected value (xpr_raw) is stored as well.
Usage: python train.py --fit f2024_1 [--splits ...] [--data ...] [--out ...] [--max_epochs 30 --patience 5] [--limit N]
"""
from __future__ import annotations
import repo_paths as RP
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import LSTMGNN  # noqa: E402

SSAC = Path(f"{RP.REPO}")
DEF_DATA = Path(f"{RP.DATA}") / "pipe" / "values" / "press"


def load_set(data, keys):
    """keys = [(season, mid)] -> numpy arrays + (match_id, input_i) per sample."""
    X, TY, PR, SL, Y, mid, ii = [], [], [], [], [], [], []
    for s, m in keys:
        f = data / "inputs" / str(s) / f"{m}.npz"
        z = np.load(f)
        n = len(z["Y"])
        if n == 0:
            continue
        X.append(z["X"]); TY.append(z["TY"]); PR.append(z["PRES"]); SL.append(z["SL"]); Y.append(z["Y"])
        mid.append(np.full(n, m, np.int64)); ii.append(np.arange(n))
    return dict(X=np.concatenate(X), TY=np.concatenate(TY), PRES=np.concatenate(PR), SL=np.concatenate(SL).astype(np.int64),
                Y=np.concatenate(Y).astype(np.float32), mid=np.concatenate(mid), ii=np.concatenate(ii))


def to_dev(d, dev):
    return {k: torch.as_tensor(d[k]).to(dev) for k in ("X", "TY", "PRES", "SL", "Y")}


def batch(T, idx):
    x = T["X"][idx].float()
    ty = (T["TY"][idx].long().unsqueeze(-1) * T["PRES"][idx].long().unsqueeze(1))       # frame type only on present nodes, 0 on missing nodes
    return x, ty, T["SL"][idx], T["Y"][idx]


@torch.no_grad()
def predict(model, T, bs=1024):
    model.eval(); out = []
    n = len(T["Y"])
    for s in range(0, n, bs):
        idx = torch.arange(s, min(s + bs, n), device=T["Y"].device)
        x, ty, sl, _ = batch(T, idx)
        out.append(model(x, ty, sl).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def metrics(y, p):
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    if len(y) == 0:
        return dict(n=0, pos=float("nan"), auc=float("nan"), brier=float("nan"), logloss=float("nan"), mean_p=float("nan"))
    return dict(n=int(len(y)), pos=float(y.mean()), auc=float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan"),
                brier=float(brier_score_loss(y, p)), logloss=float(log_loss(y, p, labels=[0, 1])), mean_p=float(p.mean()))


def wbce(logit, y, pw):
    return float(torch.nn.functional.binary_cross_entropy_with_logits(torch.as_tensor(logit), torch.as_tensor(y), pos_weight=torch.tensor(pw)))


def predict_keys(model, data, keys, pw, dev):
    P = []
    for i in range(0, len(keys), 100):   # apply matches in chunks
        d = load_set(data, keys[i:i + 100]); Td = to_dev(d, dev)
        lg = predict(model, Td); del Td
        P.append(pd.DataFrame(dict(match_id=d["mid"], input_i=d["ii"], logit=lg, y5=d["Y"].astype(np.int8),
                                   xpr=1 / (1 + np.exp(-(lg - np.log(pw)))), xpr_raw=1 / (1 + np.exp(-lg)))))
    return pd.concat(P, ignore_index=True)


def apply_only(a):
    """For newly imported matches and similar cases: no retraining, only predictions with the saved fitted model."""
    out = Path(a.out) / a.fit; M = json.load(open(out / "manifest.json"))
    keys = [tuple(x) for x in json.load(open(a.apply_only))]
    used = {m for _, m in M["train"] + M["valid"]}
    assert not used & {m for _, m in keys}, "적용 경기가 그 모형의 학습·검증에 있음"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = LSTMGNN().to(dev); model.load_state_dict(torch.load(out / "model.pt", map_location=dev))
    P = predict_keys(model, Path(a.data), keys, M["pos_weight"], dev); P["fit"] = a.fit
    P.to_parquet(out / f"pred_apply_{a.tag}.parquet", index=False)
    print(f"[{a.fit}] apply_only {a.tag}: {len(keys)} matches, {len(P)} situations", json.dumps(metrics(P.y5, P.xpr)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--splits", default=str(DEF_DATA / "splits" / "fits.json"))
    ap.add_argument("--data", default=str(DEF_DATA)); ap.add_argument("--out", default=str(DEF_DATA / "models"))
    ap.add_argument("--max_epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=2.0); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="시험용: 학습 경기 수 제한")
    ap.add_argument("--no_apply", action="store_true")
    ap.add_argument("--apply_only", default="", help="저장된 모형으로 예측만: [[season, mid], ...] JSON 파일. 결과 = pred_apply_<tag>.parquet")
    ap.add_argument("--tag", default="new")
    a = ap.parse_args()
    if a.apply_only:
        return apply_only(a)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    data = Path(a.data); out = Path(a.out) / a.fit; out.mkdir(parents=True, exist_ok=True)
    S = json.load(open(a.splits))[a.fit]
    tr_k = [tuple(x) for x in S["train"]]; va_k = [tuple(x) for x in S["valid"]]; ap_k = [tuple(x) for x in S["apply"]]
    if a.limit:
        tr_k = tr_k[:a.limit]; va_k = va_k[:max(2, a.limit // 4)]
    assert not ({m for _, m in ap_k} & {m for _, m in tr_k + va_k}), "적용 경기가 학습·검증에 있음"
    t0 = time.time()
    tr, va = load_set(data, tr_k), load_set(data, va_k)
    pw = float((1 - tr["Y"].mean()) / tr["Y"].mean())
    print(f"[{a.fit}] train {len(tr['Y'])} ({len(tr_k)} matches, pos {tr['Y'].mean():.3f}) valid {len(va['Y'])} ({len(va_k)}) "
          f"pos_weight {pw:.3f} load {time.time() - t0:.0f}s", flush=True)
    dev = "cuda"
    T, V = to_dev(tr, dev), to_dev(va, dev)
    model = LSTMGNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=dev))
    n = len(tr["Y"]); best = (float("inf"), -1); bad = 0; log = []
    for ep in range(1, a.max_epochs + 1):
        model.train(); te = time.time(); tot = torch.zeros((), device=dev)
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, a.bs):
            idx = perm[s:s + a.bs]
            x, ty, sl, y = batch(T, idx)
            loss = crit(model(x, ty, sl), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step()
            tot += loss.detach() * len(idx)   # accumulate on the GPU to avoid a sync at every step
        lv = predict(model, V)
        vl = wbce(lv, va["Y"], pw); m = metrics(va["Y"], 1 / (1 + np.exp(-(lv - np.log(pw)))))
        rec = dict(epoch=ep, train_wbce=round(float(tot) / n, 5), val_wbce=round(vl, 5), val_auc=round(m["auc"], 4), val_brier=round(m["brier"], 4),
                   val_logloss=round(m["logloss"], 4), sec=round(time.time() - te, 1))
        log.append(rec); print(json.dumps(rec), flush=True)
        if vl < best[0] - 1e-4:
            best = (vl, ep); bad = 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            bad += 1
            if bad >= a.patience:
                break
    json.dump(log, open(out / "log.json", "w"), indent=1)
    model.load_state_dict(torch.load(out / "model.pt", map_location=dev))
    lv = predict(model, V)
    man = dict(fit=a.fit, fit_seasons=S.get("fit_seasons"), train=[list(k) for k in tr_k], valid=[list(k) for k in va_k],
               apply=[list(k) for k in ap_k], n_train=int(n), n_valid=int(len(va["Y"])), pos_rate_train=float(tr["Y"].mean()),
               pos_weight=pw, best_epoch=best[1], epochs_run=len(log), val_wbce=best[0],
               val=metrics(va["Y"], 1 / (1 + np.exp(-(lv - np.log(pw))))),
               settings=dict(bs=a.bs, lr=a.lr, wd=a.wd, clip=a.clip, seed=a.seed, max_epochs=a.max_epochs, patience=a.patience,
                             hid=128, gru_layers=2, gru_dropout=0.4, gat="GATv2 2층 4헤드", gat_dropout=0.4, limit=a.limit),
               code_sha1={f: hashlib.sha1(open(HERE / f, "rb").read()).hexdigest()[:12] for f in ("model.py", "train.py", "build.py", "prs_lib.py")},
               built=time.strftime("%Y-%m-%d %H:%M:%S"), train_min=round((time.time() - t0) / 60, 1))
    del T, V; torch.cuda.empty_cache()
    if not a.no_apply and ap_k:
        P = predict_keys(model, data, ap_k, pw, dev); P["fit"] = a.fit
        P.to_parquet(out / "pred_apply.parquet", index=False)
        man["apply_metrics"] = metrics(P.y5, P.xpr); man["n_apply"] = int(len(P))
        print("[apply]", json.dumps(man["apply_metrics"]), flush=True)
    json.dump(man, open(out / "manifest.json", "w"), indent=1, ensure_ascii=False)
    print(f"[{a.fit}] best epoch {best[1]} val_wbce {best[0]:.4f} val {json.dumps(man['val'])} total {man['train_min']} min", flush=True)


if __name__ == "__main__":
    main()
