"""Choose class biases from out-of-fold predictions on A and save them (post-processing for the learned version). python src/phase_v4/select_bias.py TAG MODE -> cv/TAG/bias_MODE.json"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import trk_paths as MP  # noqa: E402
import json, sys, numpy as np
sys.path.insert(0, (MP.ROOT + "/tracking/phase_v4"))
import bias_v4 as bv
if __name__ == "__main__":
    tag, mode = sys.argv[1], sys.argv[2]
    y, lp, ok = bv.collect(tag, mode)
    m0, f0 = bv.macro(y, lp, ok, np.zeros(4))
    b, s = bv.search(y, lp, ok, rounds=3, grid=np.round(np.arange(-1.5, 1.51, 0.1), 2))
    m1, f1 = bv.macro(y, lp, ok, b)
    out = dict(tag=tag, mode=mode, bias=[float(x) for x in b], macro0=m0, f1_0=[float(x) for x in f0], macro=m1, f1=[float(x) for x in f1])
    json.dump(out, open(f"{MP.OUT_TRK}/phase_v4/cv/{tag}/bias_{mode}.json", "w"), indent=1)
    print(json.dumps(out))
