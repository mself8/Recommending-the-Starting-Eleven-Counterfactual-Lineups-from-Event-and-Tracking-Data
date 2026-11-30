"""Phase v4 final model training: trains a single-stage LightGBM on all of A (2024, 168 SC comparison matches) and saves it. Settings (feature list, bias, post-processing) are the values chosen from the A cross-fitting results.
python src/phase_v4/train_final_v4.py --cfg '{"tag": "f2", "params": {...}, "bias": [...], "mode": "ppavg"}'
Output: outputs/t2425_phase/phase_v4/model/{phase_v4_lgb.txt, config.json}
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE) + "/phase_v3")
import learn_v4 as lv, phase_eval as pe

MD = f"{lv.OUT}/model"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", required=True); ap.add_argument("--threads", type=int, default=30); a = ap.parse_args()
    cfg = json.loads(a.cfg); params = cfg.get("params", {})
    os.makedirs(MD, exist_ok=True); t = time.time()
    H = pe.halves(); A = [g for g, h in H.items() if h == "A"]
    X, y = lv.load_train(A, params.get("stride", 3), params.get("drop", ()))
    model = lv.fit(X, y, params, threads=a.threads)
    model.save_model(f"{MD}/phase_v4_lgb.txt")
    cfg.update(features=list(X.columns), classes=["build_up", "create", "finish", "transition"], train_games=len(A), train_frames=int(len(X)),
               v3_params="outputs/t2425_phase/phase_v3/params_v3.json", trained=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(cfg, open(f"{MD}/config.json", "w"), indent=1)
    imp = pd.Series(model.feature_importance("gain"), index=model.feature_name()).sort_values(ascending=False)
    (imp / imp.sum()).to_csv(f"{MD}/importance.csv", header=["gain_share"])
    print(f"학습 {len(A)}경기 · 프레임 {len(X):,} · {time.time() - t:.0f}s"); print((imp / imp.sum()).round(4).head(15).to_string())
