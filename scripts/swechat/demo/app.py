"""Gradio demo: upload a source file and see which comment sentences the classifier flags as slop.

    python scripts/swechat/demo/app.py        # local, http://127.0.0.1:7860

A slop comment sentence is one whose meaning or truth depends on the AI agent's authoring session (the chat, the
agent's machine, a plan outside the repository) rather than on the code. The model reads only the file, like an
editor would; it never sees the session.

Every comment sentence is shaded by its score, from light green (0) through yellow to red (1); sentences at or
above the threshold (default 0.5) are also underlined in red. Scoring runs once per upload. Moving the threshold
slider only re-draws the page from the stored scores.
"""

from __future__ import annotations

import html
from pathlib import Path

import gradio as gr

from predictor import SlopPredictor, UnsupportedFile

HERE = Path(__file__).resolve().parent
LOCAL_MODEL = HERE.parents[2] / "data/swechat/classifier/demo_model"  # when run from the repository
MODEL_DIR = LOCAL_MODEL if LOCAL_MODEL.exists() else HERE / "demo_model"
EXAMPLE = HERE / "example.py"
MAX_BYTES = 300_000
DEFAULT_THRESHOLD = 0.5

predictor = SlopPredictor(MODEL_DIR)

CSS = """
.code-view { display: flex; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px;
             line-height: 1.5; overflow-x: auto; border: 1px solid var(--border-color-primary); border-radius: 8px; }
.code-view pre { margin: 0; padding: 30px 10px 12px; background: none; white-space: pre; }  /* top room for tooltips */
.code-view .gutter { color: var(--body-text-color-subdued); text-align: right; user-select: none;
                     border-right: 1px solid var(--border-color-primary); }
.code-view .sent { position: relative; border-radius: 2px; cursor: help; }
.code-view .sent:hover { outline: 1px solid rgba(127, 127, 127, 0.8); }
.code-view .sent:hover::after {  /* instant score tooltip above the sentence */
  content: "slop score " attr(data-score); position: absolute; left: 0; bottom: calc(100% + 4px); z-index: 10;
  padding: 2px 8px; border-radius: 4px; white-space: nowrap; pointer-events: none;
  font: 12px/1.6 ui-sans-serif, system-ui, sans-serif; background: #1f1f1f; color: #ffffff; }
.code-view .slop { border-bottom: 2px solid #e34948; }
.summary { font-size: 15px; margin: 4px 0 8px; }
.legend { display: flex; align-items: center; gap: 8px; font-size: 13px; margin-bottom: 8px; }
.legend .bar { width: 220px; height: 12px; border-radius: 3px;
               background: linear-gradient(to right, hsl(120 75% 72% / 0.14), hsl(60 75% 61% / 0.37), hsl(0 75% 50% / 0.6)); }
"""

INTRO = """
# AI Slop Comment Detector

Upload a source file. Every sentence in its comments is scored by a classifier fine-tuned from
[ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), and sentences scored as **slop** are
highlighted in red. A *slop* comment sentence is one an AI coding agent wrote that only makes sense with the agent's
session in mind (the chat, its machine, a plan outside the repository), for example *"As the user requested, this
now retries three times"* or *"Measured at 3.2 ms on my laptop."* The model reads only the file, never the session.

Each comment sentence is shaded by its slop score, from light green (0) through yellow to red (1), and sentences at
or above the threshold are underlined in red. Hover over a sentence to see its score. At the default threshold of
0.5, on repositories the model never saw in training, about 1 in 3 underlined sentences is slop, and about half of
all slop gets underlined.
"""


def shade(score: float) -> str:
    """Background for a sentence: hue from a pale green (score 0) to red (score 1), stronger as the score rises."""
    hue = 120 * (1 - score)
    lightness = 72 - 22 * score
    return f"hsl({hue:.0f} 75% {lightness:.0f}% / {0.14 + 0.46 * score:.2f})"


def render(source: str, sentences: list[dict], threshold: float) -> str:
    """The file as HTML: comment sentences underlined, flagged ones highlighted, with line numbers."""
    parts, cursor = [], 0
    for s in sentences:
        if s["start"] < cursor:  # overlapping spans (rare): skip rather than break the markup
            continue
        css_class = "sent slop" if s["score"] >= threshold else "sent"
        parts.append(html.escape(source[cursor:s["start"]]))
        parts.append(f'<span class="{css_class}" style="background: {shade(s["score"])}" '
                     f'data-score="{s["score"]:.3f}">{html.escape(source[s["start"]:s["end"]])}</span>')
        cursor = s["end"]
    parts.append(html.escape(source[cursor:]))
    line_numbers = "\n".join(str(n) for n in range(1, source.count("\n") + 2))
    return f'<div class="code-view"><pre class="gutter">{line_numbers}</pre><pre>{"".join(parts)}</pre></div>'


def summary(sentences: list[dict], threshold: float) -> str:
    flagged = sum(s["score"] >= threshold for s in sentences)
    return (f'<div class="summary"><b>{flagged}</b> of {len(sentences)} comment sentences flagged as slop '
            f"(threshold {threshold:.2f}).</div>"
            '<div class="legend">slop score <span>0</span><span class="bar"></span><span>1</span></div>')


def table(sentences: list[dict], threshold: float) -> list[list]:
    rows = sorted(sentences, key=lambda s: -s["score"])
    return [["slop" if s["score"] >= threshold else "", round(s["score"], 3), s["line_start"],
             " ".join(s["text"].split())] for s in rows]


def analyze(path: str | None, threshold: float):
    """Score an uploaded file. Returns the stored result plus the three rendered views."""
    if not path:
        return None, "", "", []
    file = Path(path)
    if file.stat().st_size > MAX_BYTES:
        raise gr.Error(f"The file is larger than {MAX_BYTES // 1000} KB; please upload a smaller one.")
    source = file.read_bytes().decode("utf-8", errors="replace")
    try:
        found = predictor.predict(source, file.name, threshold)
    except UnsupportedFile:
        raise gr.Error("Unsupported file type. Upload a source file such as .py, .ts, .js, .go, .rs, .java, "
                       ".swift, .kt, .rb, .cs, .c, .cpp or .sh.")
    sentences = [{"text": s.text, "line_start": s.line_start, "start": s.start, "end": s.end, "score": s.score}
                 for s in found]
    result = {"source": source, "sentences": sentences}
    return result, summary(sentences, threshold), render(source, sentences, threshold), table(sentences, threshold)


def redraw(result: dict | None, threshold: float):
    """Re-draw the views at a new threshold without scoring again."""
    if not result:
        return "", "", []
    sentences = result["sentences"]
    return summary(sentences, threshold), render(result["source"], sentences, threshold), table(sentences, threshold)


with gr.Blocks(title="AI Slop Comment Detector") as demo:
    gr.Markdown(INTRO)
    result = gr.State(None)
    with gr.Row():
        upload = gr.File(label="Source file", type="filepath", scale=3)
        with gr.Column(scale=2):
            threshold = gr.Slider(0.0, 1.0, value=DEFAULT_THRESHOLD, step=0.01, label="Slop threshold (red underline)",
                                  info=f"Lower it to see more candidates; raise it for fewer, surer flags. "
                                       f"{predictor.threshold:.2f} gave the best F1 on validation repositories.")
            if EXAMPLE.exists():
                gr.Button("Try the example file").click(lambda: str(EXAMPLE), outputs=upload)
    summary_view = gr.HTML()
    code_view = gr.HTML()
    sentence_table = gr.Dataframe(headers=["flag", "score", "line", "sentence"], label="All comment sentences",
                                  wrap=True, interactive=False)

    upload.change(analyze, [upload, threshold], [result, summary_view, code_view, sentence_table])
    threshold.release(redraw, [result, threshold], [summary_view, code_view, sentence_table])


if __name__ == "__main__":
    demo.launch(css=CSS)
