"""Gradio demo, upload a face, get a real/AI score plus a Grad-CAM heatmap.

    python app.py                     # local, http://127.0.0.1:7860
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
from PIL import Image

from src.inference import Predictor

CKPT_PATH = Path(os.environ.get("CKPT_PATH", "artifacts/best.pt"))
EXAMPLES_DIR = Path(os.environ.get("EXAMPLES_DIR", "examples"))

IN_DIST_ACC = 0.9326
OOD_DETECTED, OOD_TOTAL = 0, 29
OOD_AUC = 0.485

HEADLINE = f"""
# AI-Generated Face Detector

A ResNet18 fine-tuned to separate real photographs from StyleGAN-generated faces, with
Grad-CAM heatmaps showing which regions drove each decision.
"""

HOW_TO_READ = """
**The score.** A softmax output, not a calibrated probability. It is uncalibrated by
design: given that the model has no signal on modern generators, calibrating the
in-distribution number would polish the wrong surface.

**The heatmap.** Grad-CAM over the last convolutional block, upsampled from 7×7. It shows
*where* the model looked, not *why*, and it is coarse enough that it could not localise a
signal deliberately planted in a synthetic test. Treat it as intuition, never as evidence.

**What the model actually depends on.** An occlusion audit found that masking a central 4%
of the image drops accuracy from 92.6% to 51.2%, while masking the border costs less than
masking a random patch of the same size. It reads the face, not the frame but it also
means a badly cropped or off-centre upload will fail.
"""

_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        if not CKPT_PATH.exists():
            raise FileNotFoundError(
                f"No checkpoint at {CKPT_PATH}. Train one with `python -m src.train`, "
                "or set CKPT_PATH to an existing checkpoint."
            )
        _predictor = Predictor(CKPT_PATH)
    return _predictor


def find_examples(directory: Path = EXAMPLES_DIR) -> list[str]:
    if not directory.is_dir():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted(str(p) for p in directory.iterdir() if p.suffix.lower() in exts)


def verdict_text(res: dict) -> str:
    return (
        f"### {res['label'].upper()} — score {res['confidence']:.1%}\n\n"
        f"Raw AI-generated score: `{res['fake_score']:.3f}`\n\n"
        f"_Heatmap explains the predicted class ({res['label']})._"
    )


def analyze(image: Image.Image, alpha: float):
    if image is None:
        return {}, None, "Upload an image to begin."
    try:
        p = get_predictor()
    except FileNotFoundError as e:
        return {}, None, f"**Model unavailable.**\n\n```\n{e}\n```"
    res = p.predict_and_explain(image, alpha=float(alpha))
    return res["scores"], res["overlay"], verdict_text(res)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="AI-Generated Face Detector") as demo:
        gr.Markdown(HEADLINE)
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Input image", height=340)
                alpha = gr.Slider(0.1, 0.8, value=0.45, step=0.05, label="Heatmap opacity")
                btn = gr.Button("Analyze", variant="primary")
                examples = find_examples()
                if examples:
                    gr.Examples(examples=examples, inputs=inp, label="Examples")
            with gr.Column():
                out_label = gr.Label(num_top_classes=2, label="Prediction")
                out_cam = gr.Image(type="pil", label="Grad-CAM", height=340)
                out_md = gr.Markdown()
        with gr.Accordion("How to read this", open=False):
            gr.Markdown(HOW_TO_READ)
        btn.click(analyze, inputs=[inp, alpha], outputs=[out_label, out_cam, out_md])
        inp.change(analyze, inputs=[inp, alpha], outputs=[out_label, out_cam, out_md])
    return demo


if __name__ == "__main__":
    build_ui().launch()
    