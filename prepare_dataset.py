import random
"""
prepare_dataset.py
Merges PPE dataset (person, helmet, vest) and Fire/Smoke dataset into unified YOLO format.

Expected input structure:
  raw_data/
    ppe/
      images/train/  images/val/
      labels/train/  labels/val/
      data.yaml      (classes: person=0, helmet=1, vest=2  — adjust PPE_CLASS_MAP below)
    fire_smoke/
      images/train/  images/val/
      labels/train/  labels/val/
      data.yaml      (classes: fire=0, smoke=1             — adjust FS_CLASS_MAP below)

Output structure:
  dataset/
    images/train/  images/val/
    labels/train/  labels/val/
    dataset.yaml
"""

import os
import shutil
import random
from pathlib import Path

# ── CONFIGURE THESE to match your downloaded dataset class indices ──────────
# Map source-class-index → final-class-index
# Final classes: person=0, helmet=1, vest=2, fire=3, smoke=4
PPE_CLASS_MAP = {0: 0, 1: 1, 2: 2}   # person, helmet, vest
FS_CLASS_MAP  = {0: 3, 1: 4}          # fire → 3, smoke → 4
# ─────────────────────────────────────────────────────────────────────────────

SPLITS = ["train", "val"]

def remap_label_file(src: Path, dst: Path, class_map: dict):
    """Copy a YOLO label file, remapping class indices."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines_out = []
    with open(src) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            cls = int(parts[0])
            if cls not in class_map:
                continue          # skip classes we don't want
            parts[0] = str(class_map[cls])
            lines_out.append(" ".join(parts))
    with open(dst, "w") as f:
        f.write("\n".join(lines_out))

def copy_dataset(src_root: Path, dst_root: Path, class_map: dict, prefix: str):
    """Copy images + labels from flat structure and split into train/val."""
    
    img_src = src_root / "images"
    lbl_src = src_root / "labels"

    if not img_src.exists():
        print(f"[WARN] Missing: {img_src}")
        return

    images = [p for p in img_src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    images = images[:200]

    random.shuffle(images)
    split_idx = int(0.8 * len(images))

    splits = {
        "train": images[:split_idx],
        "val": images[split_idx:]
    }

    count = 0

    for split, img_list in splits.items():
        img_dst = dst_root / "images" / split
        lbl_dst = dst_root / "labels" / split

        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        for img_path in img_list:
            lbl_path = lbl_src / (img_path.stem + ".txt")

            if not lbl_path.exists():
                continue

            new_name = f"{prefix}_{img_path.name}"

            shutil.copy2(img_path, img_dst / new_name)
            remap_label_file(lbl_path, lbl_dst / f"{prefix}_{lbl_path.name}", class_map)

            count += 1

    print(f"Copied {count} images from {src_root.name}")

def write_yaml(dst_root: Path):
    yaml_content = f"""path: {dst_root.resolve()}
train: images/train
val:   images/val

nc: 5
names: [person, helmet, vest, fire, smoke]
"""
    (dst_root / "dataset.yaml").write_text(yaml_content)
    print(f"  Wrote dataset.yaml → {dst_root / 'dataset.yaml'}")

def main():
    raw = Path("raw_data")
    dst = Path("dataset")

    if not (raw / "ppe").exists() or not (raw / "fire_smoke").exists():
        print("ERROR: Place your datasets at raw_data/ppe/ and raw_data/fire_smoke/")
        return

    print("Merging datasets...")
    copy_dataset(raw / "ppe",        dst, PPE_CLASS_MAP, prefix="ppe")
    copy_dataset(raw / "fire_smoke", dst, FS_CLASS_MAP,  prefix="fs")
    write_yaml(dst)
    print("Done. Dataset ready at ./dataset/")

if __name__ == "__main__":
    main()