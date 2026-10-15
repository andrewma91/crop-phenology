import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data.dataset import (GroupedBatchSampler, PhenologyDataset, build_dummy_manifest, collate_with_ranking_pairs, load_manifest, split_manifest_by_group)
from models.losses import CombinedPhenologyLoss
from models.model import CropPhenologyModel
from train import validate

def make_dummy_images(manifest_path: str, image_root: str) -> None:
    import pandas as pd

    os.makedirs(image_root, exist_ok=True)
    df = pd.read_csv(manifest_path)
    for path in df["image_path"].unique():
        img = Image.fromarray((np.random.rand(256, 256, 3) * 255).astype("uint8"))
        img.save(f"{image_root}/{path}")

def test_pipeline():
    tmp_dir = "/tmp/phenology_smoke_test"
    os.makedirs(tmp_dir, exist_ok=True)
    manifest_path = f"{tmp_dir}/manifest.csv"
    image_root = f"{tmp_dir}/images"

    build_dummy_manifest(manifest_path, n_rows=60, n_groups=12)
    make_dummy_images(manifest_path, image_root)

    crops = ["corn", "wheat", "apple"]
    crop_to_id = {c: i for i, c in enumerate(crops)}

    full_df = load_manifest(manifest_path)
    train_df, val_df = split_manifest_by_group(full_df, val_fraction=0.2, seed=0)
    assert set(train_df["group_id"]).isdisjoint(set(val_df["group_id"])), "train/val group leakage!"
    assert len(val_df)>0, "val split -> empty"

    dataset = PhenologyDataset(train_df, image_root, crop_to_id, image_size=224, train=True)
    assert len(dataset)>0, "dataset's empty"

    val_dataset = PhenologyDataset(val_df, image_root, crop_to_id, image_size=224, train=False)

    device = torch.device("cpu")
    sampler = GroupedBatchSampler(dataset.df, batch_size=16)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_with_ranking_pairs, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=collate_with_ranking_pairs, num_workers=0)

    model = CropPhenologyModel(num_crops=len(crops),
        backbone_name="vit_small_patch16_dinov3.lvd1689m", pretrained=False, embed_dim=384, crop_embed_dim=32, head_hidden_dim=128, img_size=224)
    loss_fn = CombinedPhenologyLoss(weights={"supervised": 1.0, "temporal_rank": 0.5, "distributional": 0.25, "pseudo_label": 0.25})
    optimizer = torch.optim.AdamW(model.trainable_param_groups(1e-4, 0.1))

    saw_a_rank_pair = False
    saw_a_label = False
    saw_a_pseudo_label = False

    for batch in loader:
        predictions = model(batch.images, batch.crop_ids)
        assert predictions.shape==(batch.images.shape[0],), f"bad output shape: {predictions.shape}"
        assert torch.all((predictions>=0)&(predictions<=1)), "progress must be in [0, 1]"

        losses = loss_fn(predictions, batch.labels, batch.label_mask, batch.rank_pairs, pseudo_labels=batch.pseudo_labels, pseudo_mask=batch.pseudo_mask)
        assert torch.isfinite(losses["total"]), "loss is NaN/Inf"
        assert set(losses.keys()) == {"total", "supervised", "temporal_rank", "pseudo_label", "distributional"}

        optimizer.zero_grad()
        losses["total"].backward()
        optimizer.step()

        saw_a_rank_pair = saw_a_rank_pair or batch.rank_pairs.shape[0]>0
        saw_a_label = saw_a_label or batch.label_mask.any().item()
        saw_a_pseudo_label = saw_a_pseudo_label or batch.pseudo_mask.any().item()

    assert saw_a_rank_pair, "GroupedBatchSampler isn't grouping"
    assert saw_a_label, "check build_dummy_manifest label rate"
    assert saw_a_pseudo_label, "check build_dummy_manifest pseudo-label rate"

    val_metrics = validate(model, val_loader, device)
    assert val_metrics["n_labeled"]>=0
    if val_metrics["n_labeled"]>=2:
        assert -1.0<=val_metrics["spearman"]<=1.0
        assert val_metrics["mae"]>=0.0

    print("all passed!!")
    print(f"dataset size: {len(dataset)}|val size: {len(val_dataset)}")
    print(f"batches: {len(loader)}")
    print(f"saw ranking pairs: {saw_a_rank_pair}|saw hard labels: {saw_a_label}|saw pseudo-labels: {saw_a_pseudo_label}")
    print(f"val_metrics: {val_metrics}")

if __name__ == "__main__":
    test_pipeline()
