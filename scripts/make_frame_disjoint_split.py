#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Frame-disjoint (viewpoint-group) split of the QSTD dataset.

Crops are grouped by the filename prefix up to ``_vPoint_<n>`` and assigned to
train/valid/test (~70/15/15) with ``StratifiedGroupKFold`` so that no group
appears in more than one split. Images that share a filename across the source
splits are kept and renamed ``<name>_dupN<ext>``.

Usage:
    python scripts/make_frame_disjoint_split.py --src data/qstd --dst data/qstd_framedisjoint

    # Rebuild a split from an existing assignment file
    python scripts/make_frame_disjoint_split.py --src data/qstd --dst data/qstd_framedisjoint \
        --from-assignment split_assignment.csv

Outputs (in --dst): ``<split>/<class>/`` image tree, ``split_assignment.csv`` and
``frames_{train,valid,test}.txt``.
"""

import argparse
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SPLITS = ["train", "valid", "test"]
CLASSES = ["DS0-Undamaged", "DS1-Slight", "DS2-Moderate",
           "DS3-Extensive", "DS4-Complete", "DS5-Debris"]
IMG_EXT = (".png", ".jpg", ".jpeg")

FRAME_RE = re.compile(r"^(.*?_vPoint_\d+)")


def extract_frame_id(filename):
    m = FRAME_RE.match(filename)
    return m.group(1) if m else os.path.splitext(filename)[0]


def inventory(src_dir):
    """Collect all images from the train/valid/test folders of the source dataset."""
    records = []
    for split in SPLITS:
        for cls in CLASSES:
            cdir = os.path.join(src_dir, split, cls)
            if not os.path.isdir(cdir):
                continue
            for fname in os.listdir(cdir):
                if fname.lower().endswith(IMG_EXT):
                    records.append({
                        "filename": fname,
                        "src_path": os.path.join(cdir, fname),
                        "source_relpath": os.path.join(split, cls, fname),
                        "class": cls,
                        "frame_id": extract_frame_id(fname),
                    })
    df = pd.DataFrame(records)
    if df.empty:
        sys.exit(f"No images found under {src_dir}/{{train,valid,test}}/<class>/")
    return df


def disambiguate_filenames(df):
    """Rename images that share a filename with a ``_dupN`` suffix."""
    dup_mask = df["filename"].duplicated(keep=False)
    print(f"Filename collisions to disambiguate: {int(dup_mask.sum())}")
    if not dup_mask.any():
        return df

    df = df.sort_values("src_path").reset_index(drop=True)
    seen, new_names = {}, []
    for fname in df["filename"]:
        if fname not in seen:
            seen[fname] = 0
            new_names.append(fname)
        else:
            seen[fname] += 1
            base, ext = os.path.splitext(fname)
            candidate = f"{base}_dup{seen[fname]}{ext}"
            while candidate in seen:
                seen[fname] += 1
                candidate = f"{base}_dup{seen[fname]}{ext}"
            seen[candidate] = 0
            new_names.append(candidate)
    df["filename"] = new_names

    assert df["filename"].is_unique, "Filenames still not unique after disambiguation"
    assert (df["filename"].apply(extract_frame_id) == df["frame_id"]).all(), \
        "Renaming altered frame_id"
    return df


def frame_disjoint_split(df, seed, val_frac, test_frac):
    """Assign each image to train/valid/test with no group shared across splits."""
    label_map = {c: i for i, c in enumerate(CLASSES)}
    X = np.arange(len(df))
    y = df["class"].map(label_map).values
    groups = df["frame_id"].values

    # Test split
    sgkf = StratifiedGroupKFold(n_splits=round(1 / test_frac), shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(iter(sgkf.split(X, y, groups)))

    # Validation split from the remaining images
    pool = df.iloc[train_val_idx].reset_index(drop=True)
    val_frac_of_pool = val_frac / (1 - test_frac)
    sgkf_v = StratifiedGroupKFold(n_splits=round(1 / val_frac_of_pool), shuffle=True, random_state=seed)
    train_rel, val_rel = next(iter(sgkf_v.split(
        np.arange(len(pool)), pool["class"].map(label_map).values, pool["frame_id"].values)))

    df = df.copy()
    df["split"] = None
    df.loc[df.index[train_val_idx[train_rel]], "split"] = "train"
    df.loc[df.index[train_val_idx[val_rel]], "split"] = "valid"
    df.loc[df.index[test_idx], "split"] = "test"
    assert df["split"].notna().all(), "Some crops were not assigned a split"
    return df


def verify_and_report(df):
    frames = {s: set(df.loc[df.split == s, "frame_id"]) for s in SPLITS}
    overlaps = {
        "train/valid": len(frames["train"] & frames["valid"]),
        "train/test": len(frames["train"] & frames["test"]),
        "valid/test": len(frames["valid"] & frames["test"]),
    }
    print("\nGroup overlap between splits:", overlaps)
    if any(overlaps.values()):
        sys.exit("Error: some groups appear in more than one split")
    print("Splits are frame-disjoint.")

    n = len(df)
    print("\nSplit sizes")
    for s in SPLITS:
        k = int((df.split == s).sum())
        print(f"  {s:6s}: {k:6d} images ({100 * k / n:5.2f}%) | {len(frames[s]):5d} groups")
    dist = (df.groupby(["split", "class"]).size()
              .unstack("class").reindex(index=SPLITS, columns=CLASSES, fill_value=0))
    print("\nPer-split class counts\n" + dist.to_string())
    return frames


def write_outputs(df, frames, dst_dir, copy_mode, dry_run):
    os.makedirs(dst_dir, exist_ok=True)
    csv_path = os.path.join(dst_dir, "split_assignment.csv")
    df[["filename", "frame_id", "class", "split", "source_relpath"]].to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}")
    for s in SPLITS:
        with open(os.path.join(dst_dir, f"frames_{s}.txt"), "w") as fh:
            fh.write("\n".join(sorted(frames[s])))
    if dry_run:
        print("Dry run: images not copied.")
        return

    written = 0
    for _, row in df.iterrows():
        out_dir = os.path.join(dst_dir, row["split"], row["class"])
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, row["filename"])
        if os.path.exists(dst):
            continue
        if copy_mode == "symlink":
            os.symlink(os.path.abspath(row["src_path"]), dst)
        else:
            shutil.copy2(row["src_path"], dst)
        written += 1
    print(f"Wrote {written} images to {dst_dir} (mode={copy_mode})")


def from_assignment(src_dir, csv_path):
    """Load a split from an existing split_assignment.csv."""
    df = pd.read_csv(csv_path)
    missing_cols = {"filename", "frame_id", "class", "split", "source_relpath"} - set(df.columns)
    if missing_cols:
        sys.exit(f"{csv_path} is missing columns: {sorted(missing_cols)}")
    df["src_path"] = [os.path.join(src_dir, p) for p in df["source_relpath"]]
    missing = [p for p in df["src_path"] if not os.path.exists(p)]
    if missing:
        sys.exit(f"{len(missing)} source images not found, e.g. {missing[:3]}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Image-level dataset root with train/valid/test/<class>/")
    ap.add_argument("--dst", required=True, help="Output root for the frame-disjoint dataset")
    ap.add_argument("--from-assignment", default=None, help="Rebuild from an existing split_assignment.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy")
    ap.add_argument("--dry-run", action="store_true", help="Write split_assignment.csv and frame lists without copying images")
    args = ap.parse_args()

    if os.path.abspath(args.src) == os.path.abspath(args.dst):
        sys.exit("--dst must differ from --src")

    if args.from_assignment:
        df = from_assignment(args.src, args.from_assignment)
    else:
        df = inventory(args.src)
        print(f"Images: {len(df)}")
        print(f"Groups: {df['frame_id'].nunique()}")
        df = disambiguate_filenames(df)
        df = frame_disjoint_split(df, args.seed, args.val_frac, args.test_frac)

    frames = verify_and_report(df)
    write_outputs(df, frames, args.dst, args.copy_mode, args.dry_run)


if __name__ == "__main__":
    main()
