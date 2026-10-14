import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from data.process_wheat_dataset import build_wheat_manifest

def _img(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((np.random.rand(16, 16, 3) * 255).astype("uint8")).save(path)

def _tree(root):
    shutil.rmtree(root, ignore_errors=True)
    cam = f"{root}/WheatPheno_part_1/BLAZ0000009ZZZZZ_l"
    for d in range(6, 16):
        _img(f"{cam}/1/2021030{d}1000_BLAZ0000009ZZZZZ_l.jpg" if d < 10 else f"{cam}/1/202103{d}1000_BLAZ0000009ZZZZZ_l.jpg")
    _img(f"{cam}/2/202103200900_BLAZ0000009ZZZZZ_l.jpg")
    _img(f"{cam}/2/202103201001_BLAZ0000009ZZZZZ_l.jpg")
    _img(f"{cam}/2/202103201500_BLAZ0000009ZZZZZ_l.jpg")
    _img(f"{cam}/3/202103211000_BLAZ0000009ZZZZZ_l_f.jpg")
    open(f"{cam}/3/202103221000_BLAZ0000009ZZZZZ_l.jpg", "wb").close()
    _img(f"{root}/WheatPheno_part_1/BLAZ0000009ZZZZZ_r/3/202103061000_BLAZ0000009ZZZZZ_r.jpg")


def test_stride_hour_preference_and_exclusions():
    root = "/tmp/wheat_proc_test"
    _tree(root)

    m = build_wheat_manifest(root, every_n_days=1)
    left = m[m["group_id"] == "BLAZ0000009ZZZZZ_l"]
    mar20 = left[left["date"] == "2021-03-20"]
    assert len(mar20) == 1 and mar20["image_path"].iloc[0].endswith("202103201001_BLAZ0000009ZZZZZ_l.jpg")

    with_f = build_wheat_manifest(root, every_n_days=1, include_f=True)
    assert len(with_f[with_f["group_id"] == "BLAZ0000009ZZZZZ_l"]) == 12

    strided = build_wheat_manifest(root, every_n_days=3)
    s1 = strided[(strided["group_id"] == "BLAZ0000009ZZZZZ_l") & (strided["stage"] == 1)]
    assert len(s1) == 4


def test_labels_keys_and_columns():
    root = "/tmp/wheat_proc_test"
    _tree(root)
    m = build_wheat_manifest(root, every_n_days=1)
    assert set(m["crop"]) == {"wheat"}
    assert m.loc[m["stage"] == 1, "progress_label"].eq(0.1).all()
    assert m.loc[m["stage"] == 3, "progress_label"].eq(0.5).all()
    assert set(m["split_key"]) == {"BLAZ0000009ZZZZZ"}
    assert set(m["group_id"]) == {"BLAZ0000009ZZZZZ_l", "BLAZ0000009ZZZZZ_r"}
    assert all(os.path.isabs(p) for p in m["image_path"])

if __name__ == "__main__":
    test_stride_hour_preference_and_exclusions()
    test_labels_keys_and_columns()
    print("all wheat processor tests passed")
