"""Assemble and check the exPressV2 values (CPU). Situation = strong pressure under the exPress paper definition; values go only to linked contacts.

Attaches the apply predictions of the 7 fits (models/<fit>/pred_apply*.parquet, xPr per situation) to the situation table and the contact links.
  share of defender d in situation s  C_ds = xPr_s x w_ds / Σ_(defending team) w_s   (paper Sec. 2.5)
  contact value                       = sum of C_ds over the situations linked to that contact (usually one); 0 if no situation is linked.
  link = the press target of the situation is the ball carrier of that possession segment, and the press start k0 lies in the segment's contact window [first contact entry, segment end] (build.py).
Coverage (reported items)
  sit_matched      share of strong-pressure situations linked to a contact (also under the ±1 s relaxed rule)
  contact_valued   share of contacts that receive a value (linked + w_d > 0), per row
  credit           of the total share Σ xPr, the part that enters rows and the part that does not (situations without a link / linked teammates without a contact)
Outputs
  values/press/press_<season>.parquet  one row per contact (key to the tensor = match_id + det_i; row id, time and position follow the tensor's rule)
  values/press/sit_<season>.parquet    one row per strong-pressure situation: xPr, 5-second label, link
  values/press/credit_<season>.parquet situation x defender share (C_ds) and whether it entered a row
  values/press/checks.json             AUC, Brier, log loss (per season and per fit), calibration deciles, share rule, coverage
Usage: python values.py [--fits f2024_1,...] [--models DIR] [--tag ""]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B  # noqa: E402
from train import metrics  # noqa: E402

FITS = ["f2024_1", "f2024_2", "f2024_3", "f2024_4", "f2024_5", "s2025", "s2026"]
PAPER = dict(auc=0.731, brier=0.179, logloss=0.546, regain_rate_same_definition_ours=0.26)


def calib(y, p, nb=10):
    if len(y) < nb:
        return []
    q = pd.qcut(pd.Series(p).rank(method="first"), nb, labels=False)
    d = pd.DataFrame(dict(y=y, p=p, b=q)).groupby("b").agg(n=("y", "size"), mean_p=("p", "mean"), obs=("y", "mean")).reset_index()
    return d.round(4).to_dict("records")


def read_season(sub, season):
    fs = sorted((B.OUT / sub / str(season)).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fits", default=",".join(FITS)); ap.add_argument("--models", default=str(B.OUT / "models"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    fits = a.fits.split(","); out = B.OUT
    P = []
    for f in fits:
        ps = sorted((Path(a.models) / f).glob("pred_apply*.parquet"))   # predictions made at training time + predictions for new matches (apply_only)
        if ps:
            P += [pd.read_parquet(p) for p in ps]
        else:
            print("예측 없음:", f)
    P = pd.concat(P, ignore_index=True)
    assert not P.duplicated(["match_id", "input_i"]).any(), "한 상황에 예측이 두 개"
    P["xpr"] = P.xpr.astype(float); P["xpr_raw"] = P.xpr_raw.astype(float)
    checks = dict(paper=PAPER, seasons={}, fits={}, credit={}, coverage={})
    for f in fits:
        mf = Path(a.models) / f / "manifest.json"
        if mf.exists():
            M = json.load(open(mf))
            checks["fits"][f] = dict(best_epoch=M["best_epoch"], epochs_run=M["epochs_run"], n_train=M["n_train"], n_valid=M["n_valid"],
                                     pos_weight=M["pos_weight"], val=M["val"], apply=M.get("apply_metrics"), train_min=M["train_min"])
    for season in sorted(int(s.name) for s in (out / "sit").iterdir() if s.name.isdigit()):
        S, W, C, L = (read_season(x, season) for x in ("sit", "sitw", "contact", "link"))
        S = S.merge(P[["match_id", "input_i", "xpr", "xpr_raw", "fit"]], on=["match_id", "input_i"], how="left")
        S["matched"] = S.n_pp_hit > 0
        lab = S[S.xpr.notna()]
        # situation x defender share
        W = W.merge(S[["match_id", "input_i", "xpr", "sumw", "matched"]], on=["match_id", "input_i"], how="left")
        W["credit"] = W.xpr * W.w / W.sumw
        if len(L):
            L = L.merge(S[["match_id", "input_i", "xpr", "sumw"]], on=["match_id", "input_i"], how="left")
            L["value"] = np.where(L.xpr.notna() & (L.sumw > 0), L.xpr * L.w_d / L.sumw, 0.0)
            # mark the situation x defender shares that entered a row, via the contact's api_pid
            Lp = L.merge(C[["match_id", "det_i", "pid"]], on=["match_id", "det_i"], how="left")
            inrow = Lp[Lp.w_d > 0][["match_id", "input_i", "pid"]].drop_duplicates().rename(columns={"pid": "api_pid"}).assign(in_row=True)
            W = W.merge(inrow, on=["match_id", "input_i", "api_pid"], how="left")
            W["in_row"] = W.in_row.eq(True)
            agg = L.groupby(["match_id", "det_i"]).agg(value=("value", "sum"), n_link=("input_i", "size"), input_i=("input_i", "first"),
                                                      xpr=("xpr", "first"), w_d=("w_d", "sum"), sumw=("sumw", "first"),
                                                      in_def_window=("in_def_window", "max"), is_presser=("is_presser", "max")).reset_index()
            C = C.merge(agg, on=["match_id", "det_i"], how="left")
        else:
            W["in_row"] = False
            for c_ in ("value", "n_link", "input_i", "xpr", "w_d", "sumw", "in_def_window", "is_presser"):
                C[c_] = np.nan
        C["n_link"] = C.n_link.fillna(0).astype(int)
        C["value"] = C.value.fillna(0.0)
        C["flag"] = np.select([C.n_link == 0, C.xpr.isna(), C.w_d.fillna(0) <= 0], ["unmatched", "no_pred", "matched_w0"], "matched")
        # share rule: per situation Σ_rows C ≤ xPr, value = xPr x w_d / Σw
        rule_ok = True
        if len(L):
            g = L[L.xpr.notna()].groupby(["match_id", "input_i"]).agg(sumC=("value", "sum"), xpr=("xpr", "first"))
            rule_ok = bool((g.sumC <= g.xpr * (1 + 1e-6) + 1e-12).all())
            Lv = L[L.xpr.notna() & (L.sumw > 0)]
            rule_ok = rule_ok and bool(np.allclose(Lv.value, Lv.xpr * Lv.w_d / Lv.sumw))
        Wv = W[W.credit.notna()]
        tot = float(Wv.credit.sum())
        cov = dict(
            situations=int(len(S)), sit_matched=float(S.matched.mean()), sit_matched_relax1s=float((S.n_pp_relax > 0).mean()),
            sit_multi_pp=int((S.n_pp_hit > 1).sum()),
            contacts=int(len(C)), contact_linked=float((C.n_link > 0).mean()), contact_valued=float((C.flag == "matched").mean()),
            contact_valued_by_row={r: float((d.flag == "matched").mean()) for r, d in C.groupby("row_id")},
            credit_total=tot, credit_in_rows=float(Wv.loc[Wv.in_row, "credit"].sum()),
            credit_unmatched_sit=float(Wv.loc[~Wv.matched.astype(bool), "credit"].sum()),
            credit_matched_noncontact=float(Wv.loc[Wv.matched.astype(bool) & ~Wv.in_row, "credit"].sum()),
            presser_in_contacts=float(L.groupby(["match_id", "input_i"]).is_presser.max().reindex(
                pd.MultiIndex.from_frame(S.loc[S.matched, ["match_id", "input_i"]])).fillna(False).mean()) if len(L) else float("nan"))
        if tot > 0:
            cov.update(credit_in_rows_share=cov["credit_in_rows"] / tot, credit_unmatched_sit_share=cov["credit_unmatched_sit"] / tot,
                       credit_matched_noncontact_share=cov["credit_matched_noncontact"] / tot)
        checks["coverage"][season] = cov
        checks["seasons"][season] = dict(
            matches=int(S.match_id.nunique()), situations=int(len(S)), with_pred=int(len(lab)),
            y5_rate=float(lab.y5.mean()) if len(lab) else float("nan"), y5_rate_all=float(S.y5.mean()),
            y5_eq_presstiming=float((S.y5 == S.success_pt).mean()),
            metrics=metrics(lab.y5, lab.xpr), metrics_raw=metrics(lab.y5, lab.xpr_raw), calib=calib(lab.y5.to_numpy(), lab.xpr.to_numpy()),
            metrics_matched=metrics(lab[lab.matched].y5, lab[lab.matched].xpr), metrics_unmatched=metrics(lab[~lab.matched].y5, lab[~lab.matched].xpr),
            by_league={lg: metrics(d.y5, d.xpr) for lg, d in lab.groupby("league")})
        checks["credit"][season] = dict(
            contacts=int(len(C)), flags=C.flag.value_counts().to_dict(), rule_ok=rule_ok, value_sum=float(C.value.sum()),
            value_by_row={r: dict(n=int(len(d)), valued=int((d.flag == "matched").sum()), mean=float(d.value.mean()), sum=float(d.value.sum()))
                          for r, d in C.groupby("row_id")},
            value_q_valued=dict(zip(["p10", "p50", "p90", "max"], np.round(np.percentile(C.loc[C.flag == "matched", "value"], [10, 50, 90, 100]), 4).tolist()))
            if (C.flag == "matched").any() else {})
        cols = ["match_id", "season", "league", "det_i", "pid", "carrier", "pp_id", "row_id", "key", "subtype", "regain", "force_backward",
                "period", "t", "x", "y", "L", "W", "f_con", "value", "flag", "n_link", "input_i", "xpr", "w_d", "sumw", "in_def_window", "is_presser"]
        C[cols].rename(columns={"pid": "api_pid", "f_con": "f_ref"}).to_parquet(out / f"press_{season}{a.tag}.parquet", index=False)
        S.to_parquet(out / f"sit_{season}{a.tag}.parquet", index=False)
        W.to_parquet(out / f"credit_{season}{a.tag}.parquet", index=False)
        print(season, json.dumps(checks["seasons"][season]["metrics"]), "rule_ok", rule_ok,
              "| sit_matched", round(cov["sit_matched"], 3), "contact_valued", round(cov["contact_valued"], 3),
              "credit_in_rows", round(cov.get("credit_in_rows_share", float("nan")), 3), flush=True)
    json.dump(checks, open(out / f"checks{a.tag}.json", "w"), indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
