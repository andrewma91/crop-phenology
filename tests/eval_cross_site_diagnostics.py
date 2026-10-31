
import argparse
import collections
import os
import sys
import warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tests.eval_calendar_plus_image import load_features

warnings.filterwarnings("ignore")

def _clf(C=0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=300))

def _grouped_acc(X, y, g, folds=5):
    acc = []
    for tr, te in GroupKFold(min(folds, len(np.unique(g)))).split(X, y, g):
        acc.append((_clf().fit(X[tr], y[tr]).predict(X[te])==y[te]).mean())
    return float(np.mean(acc))

def coral(S, T, eps=1.0):
    def msqrt(C, inv=False):
        w, v = np.linalg.eigh(C)
        w = np.clip(w, 1e-6, None)
        return (v*(w**(-0.5 if inv else 0.5)))@v.T
    Cs = np.cov(S, rowvar=False)+eps*np.eye(S.shape[1])
    Ct = np.cov(T, rowvar=False)+eps*np.eye(T.shape[1])
    return (S-S.mean(0))@msqrt(Cs, True)@msqrt(Ct)+T.mean(0)

def run(df, F, source, target, log=print):
    a, b = (df["crop"]==source).to_numpy(), (df["crop"]==target).to_numpy()
    levels = np.unique(np.round(df.loc[a, "progress_label"], 6))
    K = len(levels)
    stage = np.round(df["progress_label"].to_numpy()*K+0.5).astype(int)
    Fa, Fb, sa, sb = F[a], F[b], stage[a], stage[b]
    ga, gb = df.loc[a, "split_key"].astype(str).to_numpy(), df.loc[b, "split_key"].astype(str).to_numpy()
    out = {}
    X = np.vstack([Fa, Fb])
    d = np.r_[np.zeros(len(Fa)), np.ones(len(Fb))]
    out["site_acc"] = _grouped_acc(X, d, np.r_[ga, gb])
    out["site_chance"] = float(max(d.mean(), 1-d.mean()))
    out["target_acc"] = _grouped_acc(Fb, sb, gb)
    out["target_majority"] = max(collections.Counter(sb).values())/len(sb)
    log(f"site accuracy: {out['site_acc']:.3f} | chance: {out['site_chance']:.3f}")
    log(f"target stages {sorted(set(sb))} | accuracy: {out['target_acc']:.3f} | majority: {out['target_majority']:.3f}")
    m = _clf().fit(Fa, sa)
    pred = m.predict(Fb)
    dates = df.loc[b, "date"].dt.strftime("%m-%d").to_numpy()
    out["breakdownm"] = {}
    log(f"predcited stages by date | {source} to {target}")
    for dt in sorted(set(dates)):
        mk = dates==dt
        out["breakdown"][dt] = dict(sorted(collections.Counter(pred[mk]).items()))
        log(f"  {dt} | true {sorted(set(sb[mk]))} | pred {out['breakdown'][dt]}")

    def score(p):
        return float((p==sb).mean()), float(np.abs((p-sb)/K).mean())

    res = {"no adaptation": score(pred)}
    res["center each site on its own mean"] = score(_clf().fit(Fa-Fa.mean(0), sa).predict(Fb-Fb.mean(0)))
    za, zb = (Fa-Fa.mean(0))/(Fa.std(0)+1e-6), (Fb-Fb.mean(0))/(Fb.std(0)+1e-6)
    res["standardize each site separately"] = score(_clf().fit(za, sa).predict(zb))
    res["CORAL (match feature covariance)"] = score(_clf().fit(coral(Fa, Fb), sa).predict(Fb))
    present = np.isin(sa, sorted(set(sb)))
    res["[uses target's stage set] js train on those stages"] = score(_clf().fit(Fa[present], sa[present]).predict(Fb))
    res["[uses target's stage set] ... + center each site"] = score(_clf().fit(Fa[present]-Fa[present].mean(0), sa[present]).predict(Fb-Fb.mean(0)))
    out["adaptation"] = res
    log(f"adpatatioan results | {source} to {target}")
    log(f"  {'method':<56}{'acc':>10}{'mae':>9}")
    for k, (acc, mae) in res.items():
        log(f"  {k:<56}{acc:>10.3f}{mae:>9.4f}")
    maj = max(collections.Counter(sb).items(), key=lambda kv: kv[1])
    out["majority_stage"] = maj
    log(f"majority baseline | stage {maj[0]} | acc {maj[1]/len(sb):.3f}")
    return out

def main(args):
    df = pd.read_csv(args.manifest, parse_dates=["date"]).reset_index(drop=True)
    feats, _ = load_features(args.features, df["image_path"].tolist())
    for name, F in feats.items():
        print(f"\nfeatures: {name}")
        run(df, F, args.source, args.target)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--features", nargs="+", required=True, metavar="NAME=FILE.npz")
    p.add_argument("--source", default="wgsp_cn")
    p.add_argument("--target", default="wgsp_uk")
    main(p.parse_args())
