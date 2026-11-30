import streamlit as st
import pandas as pd
import plotly.express as px
import tempfile
import subprocess
import os
import sys
import json
from pathlib import Path

st.set_page_config(
    page_title="ChickenAct | Behavior AI",
    page_icon="🐔",
    layout="wide"
)

# Dashboard styling
st.markdown("""
<style>
.stApp {background: #0b1220; color:#e8eef8}
[data-testid="stSidebar"] {background:#111b2d}
.block-container {padding-top:1.8rem; max-width:1400px}
.hero {padding:25px 28px; border:1px solid #25344d; border-radius:18px;
background:linear-gradient(120deg,#17283f,#111b2d); margin-bottom:18px}
.hero h1 {margin:0;color:#f4f8ff;font-size:2.1rem}
.hero p {color:#aabbd2;margin:.4rem 0 0}
.metric-card {background:#121e31;border:1px solid #263650;border-radius:14px;padding:16px}
.small {color:#9fb0c8;font-size:.88rem}
div[data-testid="stMetric"] {background:#121e31;border:1px solid #263650;padding:14px;border-radius:14px}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Evaluation results
# --------------------------------------------------

SEED_ROWS = [
    {"Seed": 1, "Validation macro-F1": 83.98, "Test accuracy": 85.66, "Test macro-F1": 82.60},
    {"Seed": 2, "Validation macro-F1": 83.71, "Test accuracy": 86.01, "Test macro-F1": 82.78},
    {"Seed": 3, "Validation macro-F1": 83.89, "Test accuracy": 86.66, "Test macro-F1": 83.77},
    {"Seed": 4, "Validation macro-F1": 84.05, "Test accuracy": 86.27, "Test macro-F1": 83.07},
    {"Seed": 42, "Validation macro-F1": 83.85, "Test accuracy": 86.83, "Test macro-F1": 83.97},
]

df = pd.DataFrame(SEED_ROWS)

avg_acc = df["Test accuracy"].mean()
avg_f1 = df["Test macro-F1"].mean()
sd_acc = df["Test accuracy"].std(ddof=1)
sd_f1 = df["Test macro-F1"].std(ddof=1)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown("""
<div class="hero">
  <h1>ChickenAct · Behavior Intelligence</h1>
  <p>
    Video-based poultry behavior recognition ·
    V-JEPA 2 ViT-L frozen features + trained classification head
  </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

nav = st.sidebar.radio(
    "Workspace",
    ["Overview", "Video prediction", "Evaluation", "About the model"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Research prototype · 15 behavior classes")
st.sidebar.caption("Reported test metrics are from the five-seed experiment.")


# --------------------------------------------------
# Overview
# --------------------------------------------------

if nav == "Overview":

    st.subheader("Model performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Mean test accuracy",
        f"{avg_acc:.2f}%",
        "5 independent seeds"
    )

    c2.metric(
        "Mean test macro-F1",
        f"{avg_f1:.2f}%"
    )

    c3.metric(
        "Accuracy SD",
        f"±{sd_acc:.2f} pp"
    )

    c4.metric(
        "Best-seed accuracy",
        f"{df['Test accuracy'].max():.2f}%",
        "Seed 42"
    )

    st.markdown("#### Test performance by seed")

    fig = px.bar(
        df,
        x="Seed",
        y=["Test accuracy", "Test macro-F1"],
        barmode="group",
        labels={
            "value": "Score (%)",
            "variable": "Metric"
        },
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title="",
        margin=dict(l=10, r=10, t=20, b=10)
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        df.style.format({
            c: "{:.2f}%"
            for c in df.columns
            if c != "Seed"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "These are saved evaluation results, not a live estimate "
        "for an uploaded video."
    )

    st.markdown("#### Experiment summary")

    st.write(
        "15,250 video clips · 15 classes · "
        "16 sampled frames per clip · "
        "1,024-dimensional V-JEPA 2 features."
    )


# --------------------------------------------------
# Video prediction
# --------------------------------------------------

elif nav == "Video prediction":

    st.subheader("Predict behavior from a video")

    st.write(
        "Upload a poultry video. The trained V-JEPA 2 model "
        "will predict its behavior."
    )

    uploaded = st.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov", "mkv", "webm"]
    )

    predictor = st.text_input(
        "Prediction script path",
        value="predict_video.py"
    )

    if uploaded:

        st.video(uploaded)

        if st.button(
            "Run behavior prediction",
            type="primary"
        ):

            predictor_path = Path(predictor)

            if not predictor_path.exists():

                st.error(
                    f"Could not find {predictor}. "
                    "Enter the correct path to your prediction script."
                )

            else:

                suffix = Path(uploaded.name).suffix or ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as f:

                    f.write(uploaded.getvalue())
                    video_path = f.name

                try:

                    with st.spinner(
                        "Extracting video features and predicting..."
                    ):

                        result = subprocess.run(
                            [
                                sys.executable,
                                str(predictor_path),
                                video_path
                            ],
                            capture_output=True,
                            text=True,
                            timeout=900
                        )

                    if result.returncode != 0:

                        st.error("Prediction script returned an error.")

                        st.code(
                            result.stderr[-5000:]
                            or result.stdout[-5000:]
                        )

                    else:

                        output = result.stdout.strip()

                        # Try to parse JSON prediction output
                        try:

                            prediction_data = json.loads(output)

                            prediction = prediction_data.get(
                                "prediction",
                                prediction_data.get("class", "Unknown")
                            )

                            confidence = prediction_data.get(
                                "confidence",
                                None
                            )

                            st.success("Prediction completed.")

                            st.markdown("### Predicted behavior")

                            st.subheader(str(prediction))

                            if confidence is not None:

                                st.metric(
                                    "Confidence",
                                    f"{float(confidence):.2f}%"
                                )

                            top5 = prediction_data.get("top5", [])

                            if top5:

                                st.markdown("### Top predictions")

                                top_df = pd.DataFrame(top5)

                                st.dataframe(
                                    top_df,
                                    use_container_width=True,
                                    hide_index=True
                                )

                        except json.JSONDecodeError:

                            st.success("Prediction script completed.")

                            st.code(output)

                            st.caption(
                                "The prediction script did not return JSON. "
                                "Its output is shown above."
                            )

                except subprocess.TimeoutExpired:

                    st.error(
                        "Prediction exceeded 15 minutes. "
                        "Try a shorter video."
                    )

                except Exception as e:

                    st.error(f"Error: {e}")

                finally:

                    try:
                        os.unlink(video_path)
                    except OSError:
                        pass

    else:

        st.markdown(
            "Upload a video to begin. "
            "Supported formats: MP4, AVI, MOV, MKV, WEBM."
        )

    st.info(
        "This page runs predict_video.py with the uploaded video path. "
        "The script should print prediction output as JSON for the "
        "prediction and confidence to appear separately."
    )


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

elif nav == "Evaluation":

    st.subheader("Evaluation report")

    st.markdown("#### Five-seed test results")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Aggregate metrics")

    summary = pd.DataFrame([
        ["Test accuracy", f"{avg_acc:.2f}% ± {sd_acc:.2f} percentage points"],
        ["Test macro-F1", f"{avg_f1:.2f}% ± {sd_f1:.2f} percentage points"],
        ["Best individual run", "Seed 42"],
        ["Evaluation runs", "5"],
    ], columns=["Metric", "Result"])

    st.table(summary)

    st.caption(
        "Standard deviation is the sample SD across the five runs. "
        "Macro-F1 gives each class equal weight."
    )

    st.info(
        "For a paper-ready report, add the class-wise precision, recall, "
        "F1-score, and confusion matrix from the final evaluation output."
    )


# --------------------------------------------------
# About the model
# --------------------------------------------------

else:

    st.subheader("Model and dataset")

    st.markdown("""
    - **Encoder:** V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`)
    - **Feature mode:** frozen encoder, 1,024-dimensional features
    - **Input sampling:** 16 frames per video
    - **Classifier:** trained classification head
    - **Dataset:** ChickenAct, 15,250 clips across 15 behavior categories
    """)

    st.caption(
        "This dashboard presents the five-seed results already obtained. "
        "It does not claim that a fine-tuned V-JEPA 2 model was trained."
    )