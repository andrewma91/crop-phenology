from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch
import yaml
from scipy.stats import spearmanr
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import (GroupedBatchSampler,PhenologyDataset, collate_with_ranking_pairs,load_manifest, split_manifest_by_group)
from models.losses import CombinedPhenologyLoss
from models.model import build_model


def cosine_schedule_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5*(1 +math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        preds = model(batch.images.to(device), batch.crop_ids.to(device)).cpu().numpy()
        mask = batch.label_mask.numpy()
        if mask.any():
            all_preds.append(preds[mask])
            all_labels.append(batch.labels.numpy()[mask])
    model.train()

    if not all_preds:
        return {"n_labeled": 0, "mae": float("nan"),"spearman": float("nan")}

    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    mae = float(np.mean(np.abs(preds - labels)))
    spearman = float(spearmanr(preds,labels).statistic) if len(preds)>1 else float("nan")
    return {"n_labeled": int(len(preds)), "mae": mae, "spearman": spearman}


def main(config_path: str) -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    requested_device = config["train"]["device"]
    device=torch.device(requested_device if torch.cuda.is_available() else "cpu")
    if requested_device =="cuda" and device.type == "cpu":
        print("this will be slow because CPU.")
    use_amp= bool(config["train"]["amp"]) and device.type== "cuda"

    torch.manual_seed(config["train"]["seed"])

    crops = config["data"]["crops"]
    crop_to_id = {c: i for i, c in enumerate(crops)}

    full_df = load_manifest(config["data"]["manifest_csv"])
    train_df, val_df = split_manifest_by_group(full_df, config["eval"]["val_fraction"], config["eval"]["val_seed"])
    print(f"train: {len(train_df)} photos / {train_df['group_id'].nunique()} groups  |  " f"val: {len(val_df)} photos / {val_df['group_id'].nunique()} groups")
    if len(val_df) == 0:
        raise ValueError("val split is empty .")

    image_size=config["data"]["image_size"]
    image_root=config["data"]["image_root"]
    train_dataset=PhenologyDataset(train_df, image_root, crop_to_id, image_size, train=True)
    val_dataset=PhenologyDataset(val_df, image_root, crop_to_id, image_size, train=False)

    train_sampler=GroupedBatchSampler(train_dataset.df, batch_size=config["train"]["batch_size"])
    train_loader=DataLoader(train_dataset, batch_sampler=train_sampler, collate_fn=collate_with_ranking_pairs, num_workers=config["train"]["num_workers"])
    val_loader=DataLoader(val_dataset, batch_size=config["train"]["batch_size"], shuffle=False, collate_fn=collate_with_ranking_pairs, num_workers=config["train"]["num_workers"])

    model=build_model(config, num_crops=len(crops)).to(device)
    loss_fn=CombinedPhenologyLoss(weights=config["data"]["loss_weights"])
    optimizer=torch.optim.AdamW(model.trainable_param_groups(config["train"]["lr"], config["train"]["backbone_lr_mult"]), weight_decay=config["train"]["weight_decay"])

    grad_accum=max(1, config["train"]["grad_accum_steps"])
    optimizer_steps_per_epoch=math.ceil(len(train_loader)/grad_accum)
    total_optimizer_steps=optimizer_steps_per_epoch * config["train"]["epochs"]
    warmup_steps=optimizer_steps_per_epoch * config["train"]["warmup_epochs"]
    target_lookup: dict[str, float] = {}

    os.makedirs("checkpoints", exist_ok=True)
    best_val_mae = float("inf")
    optimizer_step = 0

    for epoch in range(config["train"]["epochs"]):
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        optimizer.zero_grad()

        for i, batch in enumerate(pbar):
            lr_mult = cosine_schedule_multiplier(optimizer_step, total_optimizer_steps, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * lr_mult

            images = batch.images.to(device, non_blocking=True)
            crop_ids = batch.crop_ids.to(device)
            labels = batch.labels.to(device)
            label_mask = batch.label_mask.to(device)
            pseudo_labels = batch.pseudo_labels.to(device)
            pseudo_mask = batch.pseudo_mask.to(device)
            rank_pairs = batch.rank_pairs.to(device)

            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.bfloat16):
                predictions = model(images, crop_ids)
                losses = loss_fn(predictions, labels,label_mask, rank_pairs, pseudo_labels=pseudo_labels,pseudo_mask=pseudo_mask, group_keys=None, target_lookup=target_lookup)
                loss =losses["total"] / grad_accum

            loss.backward()

            is_last_batch = (i + 1) == len(train_loader)
            if (i + 1) % grad_accum == 0 or is_last_batch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["train"]["grad_clip_norm"])
                optimizer.step()
                optimizer.zero_grad()
                optimizer_step += 1

            pbar.set_postfix({k: f"{v.item():.4f}" for k, v in losses.items()} | {"lr": f"{optimizer.param_groups[-1]['lr']:.2e}"})

        val_metrics = validate(model, val_loader, device)
        print(f"[epoch {epoch}] val: n_labeled={val_metrics['n_labeled']} " f"mae={val_metrics['mae']:.4f} spearman={val_metrics['spearman']:.4f}")

        checkpoint = {"model": model.state_dict(), "epoch": epoch, "val_metrics": val_metrics, "config": config}
        torch.save(checkpoint, "checkpoints/last.pt")
        if val_metrics["mae"] == val_metrics["mae"] and val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            torch.save(checkpoint, "checkpoints/best.pt")
            print(f"  -> new best val MAE ({best_val_mae:.4f}), saved checkpoints/best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
