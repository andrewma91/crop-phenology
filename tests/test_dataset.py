
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
from data.dataset import collate_with_ranking_pairs, split_manifest_by_group

def _make_item(image, crop_id, group_id, date_ordinal, label=0.0, has_label=False, pseudo_label=0.0, has_pseudo=False):
    return {"image": image, "crop_id": crop_id, "group_id": group_id, "date_ordinal": date_ordinal, "label": label, "has_label": has_label, "pseudo_label": pseudo_label, "has_pseudo": has_pseudo}

def test_same_day_photos_produce_no_ranking_pair():
    img = torch.zeros(3, 4, 4)
    items = [_make_item(img, 0, "g1", date_ordinal=100), _make_item(img, 0, "g1", date_ordinal=100), _make_item(img, 0, "g1", date_ordinal=107)]
    batch = collate_with_ranking_pairs(items)
    pairs = batch.rank_pairs.tolist()
    assert [0, 1] not in pairs and [1, 0] not in pairs, f"same day paria shoudl be exlcuded, got pairs={pairs}"
    assert [0, 2] in pairs, f"later pair should still be there, got pairs={pairs}"
    assert [1, 2] in pairs, f"later pair should still be there, got pairs={pairs}"

def test_different_groups_never_paired():
    img = torch.zeros(3, 4, 4)
    items = [_make_item(img, 0, "g1", date_ordinal=100), _make_item(img, 0, "g2", date_ordinal=200)]
    batch = collate_with_ranking_pairs(items)
    assert batch.rank_pairs.shape[0]==0, "items from ddif groups must never formno rnking pair"

def test_split_manifest_by_group_has_no_leakage():
    rng = np.random.default_rng(0)
    rows = []
    for g in range(30):
        for _ in range(rng.integers(1, 4)):
            rows.append({"group_id": f"group_{g}"})
    df = pd.DataFrame(rows)
    train_df, val_df = split_manifest_by_group(df, val_fraction=0.2, seed=0)
    assert set(train_df["group_id"]).isdisjoint(set(val_df["group_id"])), "train/val groups overlap"
    assert len(train_df)+len(val_df)==len(df), "split lost/duplkicated rows"
    assert len(val_df)>0, "val split empty"

def test_corrupted_zero_byte_image_does_not_crash_getitem():
    import tempfile
    from PIL import Image as PILImage
    from data.dataset import PhenologyDataset
    with tempfile.TemporaryDirectory() as tmp_dir:
        os.makedirs(f"{tmp_dir}/images", exist_ok=True)
        open(f"{tmp_dir}/images/corrupted.jpg", "wb").close()
        df = pd.DataFrame([{"image_path": "corrupted.jpg", "crop": "cotton", "group_id": "g1", "date": pd.Timestamp("2021-01-01"), "progress_label": 0.5, "label_source": "x"}])
        df["date_ordinal"] = df["date"].apply(lambda d: d.toordinal())
        ds = PhenologyDataset(df, f"{tmp_dir}/images", {"cotton": 0}, image_size=224, train=False)
        item = ds[0]
        assert item["image"].shape==(3, 224, 224), "fall to bnlackl placeholder"

def test_split_manifest_uses_split_key_when_present_to_avoid_leakage():
    rows = []
    for parcel in range(10):
        for _ in range(3):
            rows.append({"group_id": f"parcel_{parcel}", "split_key": f"parcel_{parcel}"})
        for visit in range(2):
            rows.append({"group_id": f"parcel_{parcel}_secondary_{visit}", "split_key": f"parcel_{parcel}"})
    df = pd.DataFrame(rows)
    train_df, val_df = split_manifest_by_group(df, val_fraction=0.3, seed=0)
    train_parcels = set(train_df["split_key"])
    val_parcels = set(val_df["split_key"])
    assert train_parcels.isdisjoint(val_parcels), f"same parcel in both train + val: {train_parcels & val_parcels}"

def test_split_manifest_falls_back_to_group_id_when_no_split_key():
    df = pd.DataFrame([{"group_id": f"g{i}"} for i in range(20)])
    train_df, val_df = split_manifest_by_group(df, val_fraction=0.2, seed=0)
    assert set(train_df["group_id"]).isdisjoint(set(val_df["group_id"]))
    assert len(train_df)+len(val_df)==len(df)

def test_absolute_image_path_bypasses_image_root_for_multi_source_manifests():
    import tempfile
    from PIL import Image as PILImage
    from data.dataset import PhenologyDataset
    with tempfile.TemporaryDirectory() as image_root, tempfile.TemporaryDirectory() as other_root:
        PILImage.fromarray((np.random.rand(32, 32, 3)*255).astype("uint8")).save(f"{image_root}/relative.jpg")
        PILImage.fromarray((np.random.rand(32, 32, 3)*255).astype("uint8")).save(f"{other_root}/absolute.jpg")
        df = pd.DataFrame([{"image_path": "relative.jpg", "crop": "corn", "group_id": "g1", "date": pd.Timestamp("2021-01-01"), "progress_label": 0.5, "label_source": "x"}, {"image_path": f"{other_root}/absolute.jpg", "crop": "cotton", "group_id": "g2", "date": pd.Timestamp("2021-01-02"), "progress_label": 0.6, "label_source": "x"}])
        df["date_ordinal"] = df["date"].apply(lambda d: d.toordinal())
        ds = PhenologyDataset(df, image_root, {"corn": 0, "cotton": 1}, image_size=224, train=False)
        assert ds[0]["image"].shape==(3, 224, 224), "relative path sahoudl resolve agianst image_root"
        assert ds[1]["image"].shape==(3, 224, 224), "absolute path shgboudlk load directly, igfnoring image_root"

def test_windows_drive_letter_paths_are_recognized_as_absolute():
    import ntpath
    # windows_style_path = "YOUR PARTH TO 20210616_0001-A.jpg"
    relative_path = "inat_12345_0.jpg"
    assert ntpath.isabs(windows_style_path) is True
    assert ntpath.isabs(relative_path) is False

if __name__ == "__main__":
    test_same_day_photos_produce_no_ranking_pair()
    test_different_groups_never_paired()
    test_split_manifest_by_group_has_no_leakage()
    test_corrupted_zero_byte_image_does_not_crash_getitem()
    test_split_manifest_uses_split_key_when_present_to_avoid_leakage()
    test_split_manifest_falls_back_to_group_id_when_no_split_key()
    test_absolute_image_path_bypasses_image_root_for_multi_source_manifests()
    test_windows_drive_letter_paths_are_recognized_as_absolute()
    print("all dataset tests passed")
