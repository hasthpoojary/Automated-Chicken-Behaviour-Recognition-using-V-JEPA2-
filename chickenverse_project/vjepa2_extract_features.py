"""
Extract frozen V-JEPA 2 video features for ChickenAct clips.

Input : manifest.csv with columns  clip_path,label,split
        (split = train / val / test, use the splits ChickenAct ships with)
Output: features.pt  ->  {"features": [N, D], "labels": [N], "splits": [N], "classes": [...]}

Usage:
    python vjepa2_extract_features.py --manifest manifest.csv
"""

import argparse
import csv

import cv2
import numpy as np
import torch
from transformers import AutoModel, AutoVideoProcessor

REPO = "facebook/vjepa2-vitl-fpc64-256"  # ViT-L, 256px. Smaller/lighter than ViT-H/G.


def load_clip(path, num_frames):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError(f"Cannot read frames from {path}")
    idx = np.linspace(0, total - 1, num_frames).astype(int)
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:  # fall back to the last good frame
            frame = frames[-1] if frames else np.zeros((256, 256, 3), np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)  # T x C x H x W
    return video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--out", default="features.pt")
    ap.add_argument("--num_frames", type=int, default=16,
                    help="Frames sampled per clip. Lower = less GPU memory.")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = AutoVideoProcessor.from_pretrained(REPO)
    model = AutoModel.from_pretrained(REPO, torch_dtype=dtype).to(device).eval()

    with open(args.manifest) as f:
        rows = list(csv.DictReader(f))
    classes = sorted({r["label"] for r in rows})
    class_to_idx = {c: i for i, c in enumerate(classes)}

    feats, labels, splits = [], [], []
    for n, r in enumerate(rows):
        try:
            video = load_clip(r["clip_path"], args.num_frames)
        except Exception as e:
            print(f"skip {r['clip_path']}: {e}")
            continue
        inputs = processor(video, return_tensors="pt").to(device)
        inputs = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.get_vision_features(**inputs)  # [1, tokens, D]
        feats.append(out.mean(dim=1).squeeze(0).float().cpu())  # mean-pool tokens -> [D]
        labels.append(class_to_idx[r["label"]])
        splits.append(r["split"])
        if n % 50 == 0:
            print(f"{n}/{len(rows)} done")

    torch.save(
        {"features": torch.stack(feats), "labels": torch.tensor(labels),
         "splits": splits, "classes": classes},
        args.out,
    )
    print(f"Saved {len(feats)} clips, {len(classes)} classes -> {args.out}")


if __name__ == "__main__":
    main()
