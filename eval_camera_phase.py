
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from models.calendar_image import Calendar, paired_mae_gain_ci

LAM_REL = 1.0
MAX_SHIFT = 20.0
SLOPE_HALF = 3.0

class Camera:
    def __init__(self, doy, y, r, cal):
        order = np.argsort(doy, kind="stable")
        self.order = order
        self.doy, self.y, self.r, self.cal = doy[order], y[order], r[order], cal
        self.slope = (np.clip(cal.predict(self.doy+SLOPE_HALF), 0, 1)-np.clip(cal.predict(self.doy-SLOPE_HALF), 0, 1))/(2*SLOPE_HALF)
        self.base_err = np.abs(np.clip(cal.predict(self.doy), 0, 1)-self.y)
        self._upto = np.searchsorted(self.doy, self.doy, side="right")-1

    def shifts(self, a, lam, causal):
        rs, gg = self.r*self.slope, self.slope**2
        if causal:
            num, den = np.cumsum(rs)[self._upto], np.cumsum(gg)[self._upto]
        else:
            num, den = np.full(len(rs), rs.sum()), np.full(len(rs), gg.sum())
        return np.clip(a*num/(den+lam+1e-12), -MAX_SHIFT, MAX_SHIFT)

    def errors(self, a, lam, causal):
        s = self.shifts(a, lam, causal)
        return np.abs(np.clip(self.cal.predict(self.doy+s), 0, 1)-self.y), s

    def oracle_errors(self):
        best = None
        for s in np.arange(-MAX_SHIFT, MAX_SHIFT+1):
            e = np.abs(np.clip(self.cal.predict(self.doy+s), 0, 1)-self.y)
            best = e if best is None or e.mean()<best.mean() else best
        return best

def build_cameras(df, model_col, base_col="pred_calendar"):
    doy, y = df["doy"].to_numpy(float), df["progress_label"].to_numpy(float)
    g = df["group"].astype(str).to_numpy()
    r = (df[model_col]-df[base_col]).to_numpy(float)
    cams = {}
    for name in np.unique(g):
        te = np.where(g==name)[0]
        tr = np.where(g!=name)[0]
        cal = Calendar("isotonic").fit(doy[tr], y[tr])
        c = Camera(doy[te], y[te], r[te], cal)
        c.rows = te[c.order]
        cams[name] = c
    return cams

def calibrate(train_cams):
    shifts_grid = np.arange(-MAX_SHIFT, MAX_SHIFT+1)
    sstar, u, info = [], [], []
    for c in train_cams:
        errs = [np.abs(np.clip(c.cal.predict(c.doy+sh), 0, 1)-c.y).mean() for sh in shifts_grid]
        sstar.append(shifts_grid[int(np.argmin(errs))])
        u.append(float((c.r*c.slope).sum()))
        info.append(float((c.slope**2).sum()))
    sstar, u, info = np.array(sstar, float), np.array(u), np.array(info)
    med = float(np.median(info)) if len(info) else 0.0
    if len(u)<5:
        return 0.0, 0.0, med
    e = u/(info+LAM_REL*med+1e-12)
    denom = float((e**2).sum())
    a = max(float((e*sstar).sum()/denom), 0.0) if denom>0 else 0.0
    if a>0:
        se = float(np.sqrt(((sstar-a*e)**2).sum()/max(len(e)-1, 1)/denom))
        t = a/se if se>0 else 0.0
        a *= max(0.0, 1.0-1.0/(t*t)) if t>0 else 0.0
    corr = float(np.corrcoef(e, sstar)[0, 1]) if e.std()>0 and sstar.std()>0 else 0.0
    return a, corr, med

def run(df, model_col, causal, n_boot=2000, folds=6):
    from sklearn.model_selection import GroupKFold
    doy, y = df["doy"].to_numpy(float), df["progress_label"].to_numpy(float)
    g = df["group"].astype(str).to_numpy()
    r = (df[model_col]-df["pred_calendar"]).to_numpy(float)
    names = np.unique(g)
    rows, err_new, err_cal, err_orc, groups, shifts, A_used, gates = [], [], [], [], [], [], [], []
    for tr_idx, te_idx in GroupKFold(min(folds, len(names))).split(doy, y, g):
        train_names = np.unique(g[tr_idx])
        train_cams = []
        for n in train_names:
            others = tr_idx[g[tr_idx]!=n]
            c = Camera(doy[g==n], y[g==n], r[g==n], Calendar("isotonic").fit(doy[others], y[others]))
            train_cams.append(c)
        a, corr, med = calibrate(train_cams)
        lam = LAM_REL*med
        cal_fold = Calendar("isotonic").fit(doy[tr_idx], y[tr_idx])
        gates.append(corr)
        for n in np.unique(g[te_idx]):
            sel = np.where(g==n)[0]
            c = Camera(doy[sel], y[sel], r[sel], cal_fold)
            e, sh = c.errors(a, lam, causal)
            err_new.append(e); err_cal.append(c.base_err); err_orc.append(c.oracle_errors())
            groups.append(np.full(len(e), n)); shifts.append(sh); rows.append(sel[c.order]); A_used.append(a)
    err_new, err_cal, err_orc, groups, rows = map(np.concatenate, (err_new, err_cal, err_orc, groups, rows))
    base_model = np.abs(df[model_col].to_numpy(float)[rows]-y[rows])
    return {"mae_cal": float(err_cal.mean()), "mae_model": float(base_model.mean()), "mae_phase": float(err_new.mean()), "mae_oracle": float(err_orc.mean()), "gain_vs_cal": paired_mae_gain_ci(err_cal, err_new, groups, n_boot), "gain_vs_model": paired_mae_gain_ci(base_model, err_new, groups, n_boot), "chosen_A": float(np.median(A_used)), "train_corr": float(np.mean(gates)), "rows": rows, "pred_err": err_new, "shift_sd": float(np.std(np.concatenate(shifts)))}

def main(args):
    df = pd.read_csv(args.predictions)
    cols = [c for c in df.columns if c.startswith("pred_") and c!="pred_calendar"]
    if args.models:
        cols = [c for c in cols if c in args.models]
    print("camera phase correction | lower mae is better")
    print("gain = mae improvement | 95% ci by camera bootstrap\n")
    for crop in args.crops or sorted(df["crop"].unique()):
        sub = df[df["crop"]==crop].reset_index(drop=True)
        print(f"{crop} | n={len(sub)} | cameras={sub['group'].nunique()}")
        print(f"  {'model':<15}{'mode':<9}{'cal':>9}{'model':>8}{'phase':>8}{'oracle':>8}{'gain cal':>26}{'gain model':>26}")
        for col in cols:
            for causal in (False, True):
                r = run(sub, col, causal, args.boot)
                g1, g2 = r["gain_vs_cal"], r["gain_vs_model"]
                share = 100*g1[0]/(r["mae_cal"]-r["mae_oracle"]) if r["mae_cal"]>r["mae_oracle"] else float("nan")
                print(f"  {col[5:]:<15}{'causal' if causal else 'offline':<9}{r['mae_cal']:>9.4f}{r['mae_model']:>8.4f}{r['mae_phase']:>8.4f}{r['mae_oracle']:>8.4f}" f"  {g1[0]:>7.4f} [{g1[1]:>7.4f},{g1[2]:>7.4f}]  {g2[0]:>7.4f} [{g2[1]:>7.4f},{g2[2]:>7.4f}]  ({share:.0f}% ceiling; a={r['chosen_A']:.1f}, corr={r['train_corr']:.2f})")
        print()

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", required=True)
    p.add_argument("--crops", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None, help="e.g. pred_concat pred_dinov3_b")
    p.add_argument("--boot", type=int, default=1000)
    main(p.parse_args())
