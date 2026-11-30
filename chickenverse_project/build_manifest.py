"""
Build manifest.csv (clip_path,label,split) from the extracted ChickenAct folder.

The label is the behavior folder name (feeding, resting, ...).
If the folders already contain train/val/test in the path, those are used as
the split. Otherwise a stratified 70/15/15 random split is made.

Usage:
    python build_manifest.py --root data/chickenact
    python build_manifest.py --root data/chickenact --max_per_class 60   # quick pilot
"""

import argparse
import csv
import os
import random
from collections import defaultdict

CLASSES = {
    "body_shaking", "drinking", "dust_bathing", "feeding", "head_scratching",
    "litter_pecking", "litter_scratching", "pooping", "preening", "resting",
    "running", "standing", "stretching", "walking", "wing_flapping",
}
SPLIT_NAMES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/chickenact")
    ap.add_argument("--out", default="manifest.csv")
    ap.add_argument("--max_per_class", type=int, default=0, help="0 = use all clips")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    by_class = defaultdict(list)
    given_split = {}
    for dirpath, _, files in os.walk(args.root):
        for fn in files:
            if not fn.lower().endswith(".mp4"):
                continue
            path = os.path.join(dirpath, fn)
            parts = [p.lower() for p in os.path.normpath(path).split(os.sep)]
            label = next((p for p in parts if p in CLASSES), None)
            if label is None:
                print("skip (no known class folder):", path)
                continue
            by_class[label].append(path)
            split = next((SPLIT_NAMES[p] for p in parts if p in SPLIT_NAMES), None)
            if split:
                given_split[path] = split

    rng = random.Random(args.seed)
    rows = []
    for label, paths in sorted(by_class.items()):
        paths.sort()
        rng.shuffle(paths)
        if args.max_per_class:
            paths = paths[: args.max_per_class]
        n = len(paths)
        n_train, n_val = int(0.70 * n), int(0.15 * n)
        for i, p in enumerate(paths):
            if p in given_split:
                split = given_split[p]
            else:
                split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            rows.append((p, label, split))

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_path", "label", "split"])
        w.writerows(rows)

    print(f"Wrote {len(rows)} clips to {args.out}")
    counts = defaultdict(lambda: defaultdict(int))
    for _, label, split in rows:
        counts[label][split] += 1
    for label in sorted(counts):
        c = counts[label]
        print(f"{label:18s} train {c['train']:5d} | val {c['val']:4d} | test {c['test']:4d}")
    if len(by_class) != len(CLASSES):
        print(f"WARNING: found {len(by_class)} of {len(CLASSES)} classes. Check --root.")


if __name__ == "__main__":
    main()
