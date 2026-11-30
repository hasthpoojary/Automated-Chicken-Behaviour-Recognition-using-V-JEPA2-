cd "D:\Automated-Chicken-Behaviour-Recognition-using-V-JEPA2-"

@'
# Automated Chicken Behaviour Recognition using V-JEPA 2

A deep learning and web-based video classification system for automated poultry behaviour recognition using Meta's **V-JEPA 2** (Video Joint Embedding Predictive Architecture) self-supervised video representations paired with a custom trained classification head.

## Key Features
- **Self-Supervised Video Feature Extraction:** Extracts spatiotemporal embeddings from poultry video clips using V-JEPA 2 (`vjepa2_extract_features.py`, `vjepa2_extract_temporal.py`).
- **Lightweight Behaviour Classification Head:** Trains a dedicated classifier head (`vjepa2_train_head.py`) on extracted embeddings, saving the best-performing weights (`behavior_head_best.pt`).
- **Web Application & Video Inference:** Provides a Flask web interface (`app.py`, `templates/index.html`) and standalone inference script (`predict_video.py`) to classify chicken behaviours from uploaded video clips.

## Repository Structure
```text
Automated-Chicken-Behaviour-Recognition-using-V-JEPA2-/
├── .gitignore
├── README.md
└── chickenverse_project/
    ├── app.py                        # Flask web application for video upload & prediction
    ├── templates/
    │   └── index.html                # Web UI template
    ├── build_manifest.py             # Dataset manifest generator
    ├── vjepa2_extract_features.py    # V-JEPA 2 feature extraction pipeline
    ├── vjepa2_extract_temporal.py    # Temporal feature extraction script
    ├── vjepa2_train_head.py          # Classifier head training script
    ├── predict_video.py              # Standalone video inference script
    ├── behavior_head_best.pt         # Best trained classifier weights
    ├── behavior_head.pt              # Checkpoint weights
    ├── requirements.txt              # Python dependencies
    └── README_SETUP.txt              # Local setup notes
