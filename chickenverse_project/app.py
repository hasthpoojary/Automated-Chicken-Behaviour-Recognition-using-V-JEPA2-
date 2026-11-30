import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from transformers import AutoModel, AutoVideoProcessor

APP_DIR = Path(__file__).resolve().parent
REPO = "facebook/vjepa2-vitl-fpc64-256"
WEIGHTS_FILE = "behavior_head_best.pt"

ALLOWED_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".webm",
    ".mkv", ".mpeg", ".mpg"
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

processor = None
model = None
head = None
classes = None
mu = None
sd = None
model_error = None


class BehaviorHead(nn.Module):
    def __init__(self, input_dim, hidden_dims, num_classes):
        super().__init__()

        layers = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def load_clip(path, num_frames=4):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(
            "OpenCV could not open this video. Try MP4 (H.264)."
        )

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise RuntimeError("The video has no readable frames.")

    indices = np.linspace(
        0, total - 1, num_frames
    ).astype(int)

    frames = []

    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()

        if not ok:
            frame = frames[-1] if frames else np.zeros(
                (256, 256, 3), dtype=np.uint8
            )
        else:
            frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

        frames.append(frame)

    cap.release()

    return torch.from_numpy(
        np.stack(frames)
    ).permute(0, 3, 1, 2)


def load_models():
    global processor, model, head
    global classes, mu, sd, model_error

    try:
        weights_path = APP_DIR / WEIGHTS_FILE

        if not weights_path.exists():
            raise FileNotFoundError(
                f"Missing {WEIGHTS_FILE} in {APP_DIR}"
            )

        print(f"Loading classifier: {weights_path.name}")

        saved = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=False
        )

        classes = saved["classes"]

        mu = torch.as_tensor(
            saved["mu"], dtype=torch.float32
        )

        sd = torch.as_tensor(
            saved["sd"], dtype=torch.float32
        )

        input_dim = int(saved["input_dim"])
        hidden_dims = list(saved["hidden_dims"])

        head = BehaviorHead(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            num_classes=len(classes)
        )

        head.load_state_dict(saved["head"])
        head = head.to(device).eval()

        processor = AutoVideoProcessor.from_pretrained(
            REPO,
            local_files_only=True
        )

        model = AutoModel.from_pretrained(
            REPO,
            torch_dtype=dtype,
            local_files_only=True
        ).to(device).eval()

        model_error = None

        print("V-JEPA 2 and classifier loaded successfully.")
        print(f"Device: {device}")
        print(f"Checkpoint: {WEIGHTS_FILE}")
        print(f"Input dimension: {input_dim}")
        print(f"Hidden dimensions: {hidden_dims}")
        print(f"Number of classes: {len(classes)}")

    except Exception as exc:
        model_error = str(exc)

        processor = None
        model = None
        head = None

        print("MODEL LOAD ERROR:", model_error)


def predict(path):
    if model is None or head is None:
        raise RuntimeError(
            model_error or "The model has not loaded."
        )

    video = load_clip(path, num_frames=4)

    inputs = processor(
        video,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    inputs = {
        key: value.to(dtype)
        if value.is_floating_point()
        else value
        for key, value in inputs.items()
    }

    with torch.no_grad():
        features = model.get_vision_features(**inputs)

        features = features.mean(dim=1).squeeze(0)
        features = features.float().cpu()

        features = (
            features.unsqueeze(0) - mu
        ) / sd

        features = features.to(device)

        logits = head(features)

        scores = torch.softmax(logits, dim=1)[0]

    values, indices = torch.topk(
        scores,
        min(5, len(classes))
    )

    results = [
        {
            "label": classes[int(index)],
            "score": round(float(value) * 100, 2)
        }
        for value, index in zip(values, indices)
    ]

    return {
        "prediction": results[0]["label"],
        "score": results[0]["score"],
        "results": results,
        "device": device,
        "note": (
            "Scores are softmax model scores, not calibrated "
            "probabilities. The classifier selects among its "
            "15 trained classes."
        )
    }


@app.route("/")
def index():
    return render_template("index.html", device=device)


@app.route("/api/status")
def status():
    return jsonify({
        "ready": model is not None and head is not None,
        "device": device,
        "checkpoint": WEIGHTS_FILE,
        "error": model_error
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if model is None or head is None:
        return jsonify({
            "error": (
                "Model not ready: "
                + (model_error or "unknown error")
            )
        }), 503

    if "video" not in request.files:
        return jsonify({
            "error": "Choose a video file first."
        }), 400

    upload = request.files["video"]

    if not upload.filename:
        return jsonify({
            "error": "Choose a video file first."
        }), 400

    suffix = Path(upload.filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        return jsonify({
            "error": (
                "Unsupported file type. "
                "Use MP4, AVI, MOV, WebM or MKV."
            )
        }), 400

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:
            temp_path = temp.name
            upload.save(temp_path)

        result = predict(temp_path)

        result["filename"] = Path(
            upload.filename
        ).name

        return jsonify(result)

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


if __name__ == "__main__":
    print("Starting ChickenAct AI web dashboard...")
    print(f"Device: {device}")

    load_models()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )