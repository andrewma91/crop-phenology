from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms


@dataclass
class Batch:
    images: torch.Tensor
    crop_ids: torch.Tensor
    labels: torch.Tensor
    label_mask: torch.Tensor
    pseudo_labels: torch.Tensor
    pseudo_mask: torch.Tensor
    group_ids: list[str]
    rank_pairs: torch.Tensor


def load_manifest(manifest_csv: str) -> pd.DataFrame:
    df = pd.read_csv(manifest_csv, parse_dates=["date"])
    df["date_ordinal"] = df["date"].apply(lambda d: d.toordinal())
    return df


class PhenologyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: str, crop_to_id: dict[str, int], image_size: int = 224, train: bool = True):
        self.df=df.reset_index(drop=True)
        self.image_root= image_root
        self.crop_to_id = crop_to_id
        assert "date_ordinal" in self.df.columns, "pass df from load_manifest()"

        if train:
            self.transform = transforms.Compose([transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),transforms.RandomHorizontalFlip(),
                                                 transforms.ColorJitter(0.2, 0.2, 0.2),transforms.ToTensor(),
                                                 transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
                                               )
        else:
            self.transform =transforms.Compose([transforms.Resize(int(image_size * 1.14)), transforms.CenterCrop(image_size), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        raw_path = str(row["image_path"])
        image_path = raw_path if os.path.isabs(raw_path) else f"{self.image_root}/{raw_path}"
        try:
            image = Image.open(image_path).convert("RGB")
        except (FileNotFoundError, OSError):
            print(f"COULDN'T LOAD IMAGE, using placeholder: {image_path}")
            image = Image.new("RGB", (256, 256))
        image = self.transform(image)

        label = row.get("progress_label", np.nan)
        has_label = pd.notna(label)

        pseudo_label = row.get("pseudo_label", np.nan)
        has_pseudo = pd.notna(pseudo_label)

        if row["crop"] not in self.crop_to_id:
            raise KeyError(f"Manifest row has crop={row['crop']!r} and not in config.data.crops " f"({list(self.crop_to_id.keys())}). Add to config's crop list.")

        return {"image": image, "crop_id": self.crop_to_id[row["crop"]], "group_id": row["group_id"],"date_ordinal": row["date_ordinal"], "label": float(label)
                if has_label else 0.0,"has_label": bool(has_label), "pseudo_label": float(pseudo_label)
                if has_pseudo else 0.0, "has_pseudo": bool(has_pseudo)
               }


class GroupedBatchSampler(Sampler):
    def __init__(self, df: pd.DataFrame, batch_size: int, shuffle: bool = True):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.groups: list[list[int]] = [g.index.tolist() for _, g in df.groupby("group_id")]

    def __iter__(self):
        groups = list(self.groups)
        if self.shuffle:
            random.shuffle(groups)
            for g in groups:
                random.shuffle(g)

        batch: list[int] = []
        for group in groups:
            for idx in group:
                batch.append(idx)
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch

    def __len__(self) -> int:
        total = sum(len(g) for g in self.groups)
        return (total + self.batch_size - 1) // self.batch_size


def collate_with_ranking_pairs(items: list[dict], max_pairs_per_group: int = 8) -> Batch:
    images = torch.stack([it["image"] for it in items])
    crop_ids=torch.tensor([it["crop_id"] for it in items],dtype=torch.long)
    labels =torch.tensor([it["label"] for it in items], dtype=torch.float32)
    label_mask =torch.tensor([it["has_label"] for it in items], dtype=torch.bool)
    pseudo_labels = torch.tensor([it["pseudo_label"] for it in items],dtype=torch.float32)
    pseudo_mask =torch.tensor([it["has_pseudo"] for it in items],dtype=torch.bool)
    group_ids = [it["group_id"] for it in items]

    by_group: dict[str, list[int]] = {}
    for i, gid in enumerate(group_ids):
        by_group.setdefault(gid, []).append(i)

    pairs = []
    for idxs in by_group.values():
        if len(idxs) < 2:
            continue
        idxs_sorted = sorted(idxs, key=lambda i: items[i]["date_ordinal"])
        candidate_pairs=[(idxs_sorted[a], idxs_sorted[b])
            for a in range(len(idxs_sorted))
            for b in range(a + 1, len(idxs_sorted))
            if items[idxs_sorted[a]]["date_ordinal"] != items[idxs_sorted[b]]["date_ordinal"]
                          ]
        if len(candidate_pairs)>max_pairs_per_group:
            candidate_pairs=random.sample(candidate_pairs, max_pairs_per_group)
        pairs.extend(candidate_pairs)

    rank_pairs = torch.tensor(pairs,dtype=torch.long) if pairs else torch.zeros((0, 2), dtype=torch.long)

    return Batch(images,crop_ids, labels, label_mask,pseudo_labels,pseudo_mask, group_ids, rank_pairs)


def split_manifest_by_group(df: pd.DataFrame, val_fraction: float, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_col = "split_key" if "split_key" in df.columns else "group_id"

    rng = np.random.default_rng(seed)
    keys = np.array(df[split_col].unique(), dtype=object)
    rng.shuffle(keys)
    n_val_keys =max(1, int(len(keys) * val_fraction))
    val_keys =set(keys[:n_val_keys])

    val_mask =df[split_col].isin(val_keys)
    return df[~val_mask].reset_index(drop=True),df[val_mask].reset_index(drop=True)


def build_dummy_manifest(path: str, n_rows: int = 200, n_groups: int = 20, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    crops = ["corn","wheat","apple"]
    rows=[]
    for g in range(n_groups):
        crop = rng.choice(crops)
        n_in_group=rng.integers(2,6)
        start_day=rng.integers(0,150)
        for k in range(n_in_group):
            has_hard_label = rng.random()<0.3
            rows.append({"image_path": f"dummy_{g}_{k}.jpg", "crop": crop, "group_id": f"group_{g}", "date": pd.Timestamp("2022-04-01") + pd.Timedelta(days=int(start_day + k * 7)), "progress_label": rng.uniform(0, 1)
                         if has_hard_label else np.nan, "label_source": "weak_nass", "pseudo_label": rng.uniform(0, 1)
                         if (not has_hard_label and rng.random() < 0.4) else np.nan}
                       )
    df = pd.DataFrame(rows).sample(n=min(n_rows, len(rows)), random_state=seed).reset_index(drop=True)
    df.to_csv(path, index=False)
