import argparse

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from torch.utils.data import DataLoader

from data.dataset import PhenologyDataset, collate_with_ranking_pairs, load_manifest, split_manifest_by_group
from models.model import build_model

def main(checkpoint_path: str, config_path: str) -> None:
    with open(config_path) as f:
        config=yaml.safe_load(f)

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crops=config["data"]["crops"]
    crop_to_id={c: i for i, c in enumerate(crops)}

    df=load_manifest(config["data"]["manifest_csv"])
    train_df, val_df=split_manifest_by_group(df, config["eval"]["val_fraction"], config["eval"]["val_seed"])
    train_df=train_df.copy()
    val_df=val_df.copy().reset_index(drop=True)
    train_df["doy"]=pd.to_datetime(train_df["date"]).dt.dayofyear
    val_df["doy"]=pd.to_datetime(val_df["date"]).dt.dayofyear

    val_df["date_only_pred"]=np.nan
    for crop in crops:
        crop_train=train_df[train_df["crop"] == crop]
        crop_val_mask=val_df["crop"] == crop
        if crop_val_mask.sum() == 0 or len(crop_train)<2:
            continue
        reg=IsotonicRegression(out_of_bounds="clip")
        reg.fit(crop_train["doy"], crop_train["progress_label"])
        val_df.loc[crop_val_mask, "date_only_pred"]=reg.predict(val_df.loc[crop_val_mask, "doy"])

    val_dataset=PhenologyDataset(val_df, config["data"]["image_root"], crop_to_id, config["data"]["image_size"], train=False)
    val_loader=DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=collate_with_ranking_pairs, num_workers=0)

    model=build_model(config, num_crops=len(crops)).to(device)
    checkpoint=torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    model_preds=np.full(len(val_df), np.nan)
    idx=0
    with torch.no_grad():
        for batch in val_loader:
            preds=model(batch.images.to(device), batch.crop_ids.to(device)).cpu().numpy()
            n=len(preds)
            model_preds[idx: idx+n]=preds
            idx += n
    val_df["model_pred"]=model_preds

    val_df=val_df.dropna(subset=["date_only_pred", "model_pred"])
    val_df["date_only_error"]=(val_df["date_only_pred"]-val_df["progress_label"]).abs()

    print(f"{'Crop':<8} {'Subset':<10} {'N':>4} {'Model MAE':>10} {'DateOnly MAE':>13}  (lower is better)")
    print("-"*60)
    for crop in crops:
        crop_val=val_df[val_df["crop"] == crop]
        if len(crop_val)<4:
            print(f"{crop:<8} {'(all)':<10} {len(crop_val):>4}")
            continue
        median_err=crop_val["date_only_error"].median()
        on_trend=crop_val[crop_val["date_only_error"]<=median_err]
        off_trend=crop_val[crop_val["date_only_error"]>median_err]
        for label, subset in [("on-trend", on_trend), ("off-trend", off_trend)]:
            model_mae=(subset["model_pred"]-subset["progress_label"]).abs().mean()
            date_mae=subset["date_only_error"].mean()
            print(f"{crop:<8} {label:<10} {len(subset):>4} {model_mae:>10.4f} {date_mae:>13.4f}")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--config", default="configs/default.yaml")
    args=parser.parse_args()
    main(args.checkpoint, args.config)
