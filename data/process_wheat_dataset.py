from __future__ import annotations
import re
from pathlib import Path
import pandas as pd

WHEAT_STAGE_POSITIONS = {1: 0.1, 2: 0.3, 3: 0.5, 4: 0.7, 5: 0.9}
CAMERA_DIR = re.compile(r"^BLAZ\w+_[lr]$")
TIMESTAMP = re.compile(r"^(\d{12})_")

def collect_folder(folder: Path, include_f: bool = False) -> pd.DataFrame:
    rows = []
    for stage_dir in folder.iterdir():
        if not (stage_dir.is_dir() and stage_dir.name.isdigit()):
            continue
        stage = int(stage_dir.name)
        if stage not in WHEAT_STAGE_POSITIONS:
            continue
        for f in stage_dir.iterdir():
            if f.suffix.lower()!=".jpg":
                continue
            if f.stem.endswith("_f") and not include_f:
                continue
            m = TIMESTAMP.match(f.name)
            if not m or f.stat().st_size == 0:
                continue
            rows.append({"path": f, "stage": stage, "dt": pd.to_datetime(m.group(1), format="%Y%m%d%H%M")})
    return pd.DataFrame(rows)


def subsample(df: pd.DataFrame, every_n_days: int, target_hour: float = 10.0) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["date"] = df["dt"].dt.normalize()
    df["hour_gap"] = ((df["dt"].dt.hour+df["dt"].dt.minute/60)-target_hour).abs()
    one_per_day = df.sort_values(["date", "hour_gap"]).drop_duplicates("date")
    one_per_day = one_per_day.sort_values("date").reset_index(drop=True)
    return one_per_day.iloc[::every_n_days]

def build_wheat_manifest(root: str, every_n_days: int = 3, include_f: bool = False) -> pd.DataFrame:
    root_path = Path(root)
    folders = sorted(p for p in root_path.rglob("*") if p.is_dir() and CAMERA_DIR.match(p.name))
    rows = []
    for folder in folders:
        kept = subsample(collect_folder(folder, include_f), every_n_days)
        for _, r in kept.iterrows():
            rows.append({"image_path": r["path"].resolve().as_posix(), "crop": "wheat", "group_id": folder.name, "split_key": folder.name[:-2], "date": r["date"].date().isoformat(), "progress_label": WHEAT_STAGE_POSITIONS[int(r["stage"])], "label_source": "wheatpheno_folder_stage", "stage": int(r["stage"])})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default="manifest_wheat.csv")
    parser.add_argument("--every-n-days", type=int, default=3)
    parser.add_argument("--include-f", action="store_true")
    args = parser.parse_args()

    manifest = build_wheat_manifest(args.root, args.every_n_days, args.include_f)
    manifest.to_csv(args.out, index=False)
    if manifest.empty:
        print("put BLAZ..._l / _r folders")
    else:
        print(f"Wrote {len(manifest)} rows from {manifest['group_id'].nunique()} camera-side folders " f"({manifest['split_key'].nunique()} cameras) to {args.out}")
        print("images per stage:", manifest["stage"].value_counts().sort_index().to_dict())
        if manifest["split_key"].nunique() < 15:
            print("fewer than ~15 cameras. will be noisy - add more.")
