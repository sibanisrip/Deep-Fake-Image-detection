
"""Deepfake face detector - Gradio app for Hugging Face Spaces.

Model: ImageNet-pretrained Xception fine-tuned on a balanced 16,000-image sample
of the Kaggle DeepFake Faces dataset (see the project notebook / GitHub repo).
"""
import os
import glob
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import gradio as gr
import keras
from keras.applications.xception import preprocess_input

MODEL_PATH = os.environ.get("MODEL_PATH", "deepfake_xception.keras")
model = keras.models.load_model(MODEL_PATH, compile=False)


def preprocess(pil_image):
    """Same pipeline as training: cv2 (BGR) -> 224x224 -> Xception preprocess_input."""
    rgb = np.array(pil_image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)      # training used cv2.imread, which is BGR
    bgr = cv2.resize(bgr, (224, 224))
    x = preprocess_input(bgr.astype("float32"))
    return np.expand_dims(x, axis=0)


def predict(pil_image):
    if pil_image is None:
        return "", None
    p_fake = float(model(preprocess(pil_image), training=False).numpy()[0][0])
    p_real = 1.0 - p_fake
    # same rule as the notebook: probability < 0.5 -> REAL, otherwise FAKE
    verdict = "FAKE" if p_fake >= 0.5 else "REAL"
    confidence = max(p_fake, p_real)
    note = "\n\n*Close call (under 60%), so treat this result with extra caution.*" if confidence < 0.6 else ""
    return f"## Verdict: {verdict} ({confidence:.0%} confidence){note}", {"FAKE": p_fake, "REAL": p_real}


def load_examples(folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")):
    """Demo images from the dataset's held-out test split: examples/real_1.jpg, examples/fake_1.jpg, ..."""
    paths = sorted(
        glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")),
        key=lambda p: (not os.path.basename(p).lower().startswith("real"), os.path.basename(p)),
    )
    labels = []
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]          # e.g. real_1
        kind, _, num = name.partition("_")
        labels.append(f"{kind.capitalize()} {num}".strip())
    return [[p] for p in paths], labels


EXAMPLES, EXAMPLE_LABELS = load_examples()

INTRO = """
# 🕵️ Deepfake Face Detector
Upload a **cropped face photo** and the model will say whether it looks **real** or **AI-generated (fake)**.
"""

ABOUT = """
**Model:** Xception (ImageNet-pretrained), fine-tuned with transfer learning on a balanced
16,000-image sample (8,000 real / 8,000 fake) of the Kaggle DeepFake Faces dataset.

| Test-set result (3,200 held-out images) | Value |
|---|---|
| Accuracy | **73.9%** |
| Precision / Recall | 0.746 / 0.726 |
| F1-score | 0.736 |
| ROC-AUC | 0.812 |
| Baselines | from-scratch CNN 50.3%, frozen Xception 65.9% |

**How to read the result:** the verdict is whichever side scores higher (fake score of 50% or more means FAKE).
The percentage shows how strongly the model leans, not a guaranteed probability.

**Limitations:** this is a student project. It was trained on 224x224 cropped faces from one dataset, so it
is often wrong on other kinds of photos or newer deepfake generators. Do not use it for real-world decisions.
"""

with gr.Blocks(title="Deepfake Face Detector") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Face image", height=320)
            with gr.Row():
                clear_btn = gr.ClearButton(value="Clear")
                run_btn = gr.Button("Analyse", variant="primary")
        with gr.Column():
            verdict = gr.Markdown()
            probs = gr.Label(num_top_classes=2, label="Fake / real score")

    run_btn.click(predict, inputs=image, outputs=[verdict, probs], api_name="predict")
    clear_btn.add([image, verdict, probs])

    if EXAMPLES:
        gr.Examples(
            examples=EXAMPLES,
            example_labels=EXAMPLE_LABELS,
            inputs=image,
            outputs=[verdict, probs],
            fn=predict,
            cache_examples=False,
            run_on_click=True,
            label="Try a sample (from the held-out test set; the name is the true label)",
        )

    with gr.Accordion("About this model and its limits", open=False):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch()