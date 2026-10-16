import argparse

import numpy as np
import torch
import yaml
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from data.dataset import PhenologyDataset, collate_with_ranking_pairs, load_manifest, split_manifest_by_group
from models.model import build_model

def main(checkpoint_path: str, config_path: str) -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crops = config["data"]["crops"]
    crop_to_id = {c: i for i, c in enumerate(crops)}

    df = load_manifest(config["data"]["manifest_csv"])
    _, val_df = split_manifest_by_group(df, config["eval"]["val_fraction"], config["eval"]["val_seed"])
    print(f"Val set: {len(val_df)} photos, by crop: {val_df['crop'].value_counts().to_dict()}")

    val_dataset = PhenologyDataset(val_df, config["data"]["image_root"], crop_to_id, config["data"]["image_size"], train=False)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=collate_with_ranking_pairs, num_workers=0)

    model = build_model(config, num_crops=len(crops)).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

    all_preds, all_labels, all_crops = [], [], []
    with torch.no_grad():
        for batch in val_loader:
            preds = model(batch.images.to(device), batch.crop_ids.to(device)).cpu().numpy()
            mask = batch.label_mask.numpy()
            crop_ids = batch.crop_ids.numpy()
            id_to_crop = {v: k for k, v in crop_to_id.items()}
            all_preds.extend(preds[mask].tolist())
            all_labels.extend(batch.labels.numpy()[mask].tolist())
            all_crops.extend([id_to_crop[c] for c in crop_ids[mask]])

    all_preds, all_labels, all_crops = np.array(all_preds), np.array(all_labels), np.array(all_crops)

    print(f"\n{'Crop':<10} {'N':>4} {'MAE':>8} {'Spearman':>10}")
    print("-" * 36)
    for crop in crops:
        mask = all_crops==crop
        n = mask.sum()
        if n==0:
            print(f"{crop:<10} {0:>4} - no eval examsples for crop")
            continue
        mae = np.mean(np.abs(all_preds[mask] - all_labels[mask]))
        rho = spearmanr(all_preds[mask], all_labels[mask]).statistic if n>1 else float("nan")
        print(f"{crop:<10} {n:>4} {mae:>8.4f} {rho:>10.4f}")

    overall_mae = np.mean(np.abs(all_preds-all_labels))
    overall_rho = spearmanr(all_preds, all_labels).statistic
    print("-"*36)
    print(f"{'ALL':<10} {len(all_preds):>4} {overall_mae:>8.4f} {overall_rho:>10.4f}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.checkpoint, args.config)
