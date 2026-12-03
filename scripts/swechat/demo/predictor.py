"""Find every comment sentence in a source file and score it as slop with the trained classifier.

    python scripts/swechat/demo/predictor.py path/to/file.py [--model data/swechat/classifier/demo_model]

    from predictor import SlopPredictor
    predictor = SlopPredictor("demo_model")
    sentences = predictor.predict(source_text, filename="app.py")

Uses the same steps that built the training data, so the model sees inputs shaped like the ones it was trained on:
    1. comments.extract_comments finds the comments (Python's tokenizer / ast, tree-sitter for other languages);
    2. drop_reason and prose_lines drop directives (# noqa, // eslint-disable) and commented-out code;
    3. sentences.split_comment splits each comment into sentences with their line ranges;
    4. inputs.locate finds each sentence's characters in the file;
    5. the file is tokenized once, cut into chunks around the sentences (data.chunk_file), and every sentence gets
       one score from the classifier (train.SpanClassifier).

The model folder holds weights.pt (half precision, to keep it small) and config.json (base model name, context
length, and the threshold chosen on the validation set). Inference runs in full precision on CPU or GPU. Without a
local copy, the model is downloaded once from https://huggingface.co/CS329M/SlopCommentClassifier and cached.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# In the repository the modules live in two folders; in the Space they sit next to this file.
HERE = Path(__file__).resolve().parent
for folder in (HERE.parent, HERE.parent / "classifier"):
    if folder.exists():
        sys.path.insert(0, str(folder))

from comments import drop_reason, extract_comments, prose_lines  # noqa: E402
from data import chunk_file, collate, token_span  # noqa: E402
from inputs import locate  # noqa: E402
from languages import language_of  # noqa: E402
from sentences import split_comment  # noqa: E402
from train import SpanClassifier  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

HF_REPO = "CS329M/SlopCommentClassifier"
LOCAL_MODEL = HERE.parents[2] / "data/swechat/classifier/demo_model"  # the copy in the project repository, if any


def resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    """The model folder to load: the given one, else the repository's local copy, else a download from the Hub."""
    for candidate in (model_dir, LOCAL_MODEL):
        if candidate and (Path(candidate) / "weights.pt").exists():
            return Path(candidate)
    from huggingface_hub import snapshot_download  # cached under ~/.cache/huggingface after the first download
    return Path(snapshot_download(HF_REPO, allow_patterns=["weights.pt", "config.json"]))


class UnsupportedFile(ValueError):
    """The file's extension is not one of the languages the comment extractor handles."""


@dataclass
class Sentence:
    text: str
    line_start: int  # 1-based, inclusive
    line_end: int
    start: int  # character offsets in the file
    end: int
    score: float = 0.0
    flagged: bool = False


class SlopPredictor:
    def __init__(self, model_dir: str | Path | None = None, batch_size: int = 4):
        model_dir = resolve_model_dir(model_dir)
        self.config = json.loads((model_dir / "config.json").read_text())
        self.threshold = float(self.config["threshold"])
        self.max_tokens = int(self.config["max_tokens"])
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(self.config["model"])
        self.model = SpanClassifier(self.config["model"], pretrained=False)
        state = torch.load(model_dir / "weights.pt", map_location="cpu")
        self.model.load_state_dict({k: v.float() for k, v in state.items()})
        self.model.to(self.device).eval()

    def find_sentences(self, source: str, filename: str) -> list[Sentence]:
        """Every prose sentence in the file's comments, in file order."""
        language = language_of(filename)
        if language is None:
            raise UnsupportedFile(f"unsupported file type: {filename}")
        line_offsets = np.concatenate([[0], np.cumsum([len(line) + 1 for line in source.split("\n")])])
        comments, _ = extract_comments(source, language)
        found = []
        for comment in comments:
            if drop_reason(comment, language):
                continue
            lines, _ = prose_lines(comment, language)
            for text, line_start, line_end in split_comment(lines):
                start, end, _ = locate(text, source, line_offsets, line_start, line_end)
                found.append(Sentence(text, line_start, line_end, start, end))
        return sorted(found, key=lambda s: s.start)

    @torch.inference_mode()
    def predict(self, source: str, filename: str, threshold: float | None = None) -> list[Sentence]:
        """Find the comment sentences and score them. Sentences scoring at least the threshold are flagged."""
        threshold = self.threshold if threshold is None else threshold
        sentences = self.find_sentences(source, filename)
        if not sentences:
            return []

        encoded = self.tokenizer(source, add_special_tokens=False, return_offsets_mapping=True)
        token_ids = encoded["input_ids"]
        offsets = np.array(encoded["offset_mapping"]).reshape(-1, 2)
        spans = [token_span(offsets, s.start, s.end) for s in sentences]

        # Same chunk layout as data.build_chunks: [CLS] + window + [SEP], spans shifted into the window.
        room = self.max_tokens - 2
        chunks, owners = [], []
        for window_start, members in chunk_file(token_ids, spans, self.max_tokens):
            window = token_ids[window_start:window_start + room]
            chunk_spans = [(max(spans[j][0] - window_start, 0) + 1, min(spans[j][1] - window_start, len(window)) + 1)
                           for j in members]
            chunks.append({"input_ids": [self.tokenizer.cls_token_id, *window, self.tokenizer.sep_token_id],
                           "spans": chunk_spans, "labels": [0] * len(members)})
            owners.extend(members)

        scores = []
        for i in range(0, len(chunks), self.batch_size):
            batch = collate(chunks[i:i + self.batch_size], self.tokenizer.pad_token_id)
            logits = self.model(batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device),
                                batch["spans"].to(self.device))
            scores += torch.sigmoid(logits).cpu().tolist()

        for j, score in zip(owners, scores):
            sentences[j].score = score
            sentences[j].flagged = score >= threshold
        return sentences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path)
    parser.add_argument("--model", type=Path, default=None,
                        help=f"model folder (default: the repository's copy, else downloaded from {HF_REPO})")
    args = parser.parse_args()

    predictor = SlopPredictor(args.model)
    sentences = predictor.predict(args.file.read_text(errors="replace"), args.file.name)
    print(f"{len(sentences)} comment sentences, {sum(s.flagged for s in sentences)} flagged "
          f"(threshold {predictor.threshold})")
    for s in sentences:
        mark = "SLOP" if s.flagged else "    "
        print(f"{mark} {s.score:.3f}  line {s.line_start:>4}  {' '.join(s.text.split())[:110]}")


if __name__ == "__main__":
    main()
