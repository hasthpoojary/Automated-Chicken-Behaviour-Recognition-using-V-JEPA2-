
import argparse
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoVideoProcessor

REPO = "facebook/vjepa2-vitl-fpc64-256"


def load_clip(path, num_frames):
    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        raise RuntimeError("Cannot open video: " + path)

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise RuntimeError("Video contains no readable frames.")

    idx = np.linspace(0, total - 1, num_frames).astype(int)
    frames = []

    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()

        if not ok:
            frame = frames[-1] if frames else np.zeros(
                (256, 256, 3), dtype=np.uint8
            )
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frames.append(frame)

    cap.release()

    return torch.from_numpy(
        np.stack(frames)
    ).permute(0, 3, 1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("--num_frames", type=int, default=4)
    args = parser.parse_args()

    if not os.path.isfile(args.video):
        raise FileNotFoundError("Video not found: " + args.video)

    if args.num_frames < 1:
        raise ValueError("--num_frames must be at least 1")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    saved = torch.load("behavior_head.pt", map_location="cpu")
    classes = saved["classes"]
    mu = saved["mu"]
    sd = saved["sd"]

    head = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(mu.shape[1], len(classes))
    )
    head.load_state_dict(saved["head"])
    head.eval()

    print("Device:", device)
    print("Loading V-JEPA 2 from local cache...")

    processor = AutoVideoProcessor.from_pretrained(
        REPO, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        REPO, torch_dtype=dtype, local_files_only=True
    ).to(device).eval()

    print("Extracting video features...")
    video = load_clip(args.video, args.num_frames)

    inputs = processor(video, return_tensors="pt").to(device)
    inputs = {
        k: v.to(dtype) if v.is_floating_point() else v
        for k, v in inputs.items()
    }

    with torch.no_grad():
        features = model.get_vision_features(**inputs)
        features = features.mean(dim=1).squeeze(0).float().cpu()
        features = (features.unsqueeze(0) - mu) / sd
        scores = torch.softmax(head(features), dim=1)[0]

    values, indices = torch.topk(scores, min(3, len(classes)))

    print("\n========== PREDICTION ==========")
    print("Video:", os.path.basename(args.video))
    print("Predicted behavior:", classes[indices[0].item()])
    print("\nTop 3 predictions:")

    for value, index in zip(values, indices):
        print(f"{classes[index.item()]:20s} {value.item() * 100:.2f}%")

    print("\nScores are model estimates, not guaranteed probabilities.")


if __name__ == "__main__":
    main()
