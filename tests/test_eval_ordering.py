import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader
from data.dataset import PhenologyDataset, collate_with_ranking_pairs, load_manifest

def test_dataloader_preserves_dataframe_order_with_shuffle_false():
    tmp_dir = "/tmp/eval_ordering_test"
    os.makedirs(f"{tmp_dir}/images", exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(25):
        rows.append({"image_path": f"img_{i}.jpg", "crop": "corn", "group_id": f"g_{i}", "date": pd.Timestamp("2021-06-01"), "progress_label": rng.uniform(0, 1), "label_source": "x"})
        Image.fromarray((rng.random((32, 32, 3))*255).astype("uint8")).save(f"{tmp_dir}/images/img_{i}.jpg")
    manifest_path = f"{tmp_dir}/manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    df = load_manifest(manifest_path)
    ds = PhenologyDataset(df, f"{tmp_dir}/images", {"corn": 0}, image_size=224, train=False)
    loader = DataLoader(ds, batch_size=7, shuffle=False, collate_fn=collate_with_ranking_pairs, num_workers=0)
    seen_group_ids = []
    for batch in loader:
        seen_group_ids.extend(batch.group_ids)
    assert seen_group_ids==df["group_id"].tolist(), "DL outptu order doen's;t mathfdch df row orderr -- eval_vs_date_baseline.py's per-example alignemntrt"

if __name__ == "__main__":
    test_dataloader_preserves_dataframe_order_with_shuffle_false()
    print("all eval ordering tests passasaerd")
