import os
import shutil
import random

def create_subset(src_img, src_lbl, dst_img, dst_lbl, n=2000):
    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)

    files = os.listdir(src_img)
    files = [f for f in files if f.endswith(".jpg") or f.endswith(".png")]

    sample = random.sample(files, min(n, len(files)))

    for f in sample:
        shutil.copy(os.path.join(src_img, f), os.path.join(dst_img, f))

        label_file = f.replace(".jpg", ".txt").replace(".png", ".txt")
        if os.path.exists(os.path.join(src_lbl, label_file)):
            shutil.copy(
                os.path.join(src_lbl, label_file),
                os.path.join(dst_lbl, label_file)
            )

# paths
create_subset(
    "dataset/images/train",
    "dataset/labels/train",
    "dataset_small/images/train",
    "dataset_small/labels/train",
    n=2000
)

create_subset(
    "dataset/images/val",
    "dataset/labels/val",
    "dataset_small/images/val",
    "dataset_small/labels/val",
    n=400
)