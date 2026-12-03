"""Language server that underlines slop comment sentences in Python files.

    python scripts/swechat/lsp/server.py      # speaks LSP over stdin/stdout; the editor starts it

For each open .py file it finds the comment sentences, scores them with the trained classifier (the same
demo/predictor.py the web demo uses), and reports them as diagnostics:
    score >= threshold        a warning, underlined in the editor
    score >= hint_threshold   a hint (editors draw it faintly), for borderline sentences

Thresholds can be set by the editor through initializationOptions: {"threshold": 0.5, "hintThreshold": 0.3}.
The model is the repository's local copy (data/swechat/classifier/demo_model) if present, else it is downloaded once
from https://huggingface.co/CS329M/SlopCommentClassifier; set SLOP_MODEL_DIR to use another folder.

Files are scored when opened or saved, and 0.8 s after the last edit. The model loads in the background when the
server starts (about 10-20 s); files opened before then are scored as soon as it is ready.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import threading
from pathlib import Path
from urllib.parse import unquote, urlparse

from lsprotocol import types
from pygls.lsp.server import LanguageServer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "demo"))
from predictor import SlopPredictor  # noqa: E402

MODEL_DIR = os.environ.get("SLOP_MODEL_DIR")  # None: local copy, else download (predictor.resolve_model_dir)
DEBOUNCE_SECONDS = 0.8
SOURCE = "slop-detector"


class SlopServer(LanguageServer):
    def __init__(self):
        super().__init__("slop-detector", "0.1.0")
        self.threshold = 0.5
        self.hint_threshold = 0.3
        self.predictor: SlopPredictor | None = None
        self.model_ready = threading.Event()
        self.inference_lock = threading.Lock()  # one file at a time: the model is not shared across threads
        self.pending: dict[str, asyncio.Task] = {}

    def load_model(self) -> None:
        with contextlib.redirect_stdout(sys.stderr):  # stdout carries the LSP messages; keep library output off it
            self.predictor = SlopPredictor(MODEL_DIR)
        self.model_ready.set()

    def score(self, source: str, filename: str):
        assert self.predictor is not None
        with self.inference_lock, contextlib.redirect_stdout(sys.stderr):
            return self.predictor.predict(source, filename)


server = SlopServer()


def to_range(doc, source: str, start: int, end: int) -> types.Range:
    """Character offsets in the file -> an LSP range in the editor's position units (usually UTF-16)."""
    def position(offset: int) -> types.Position:
        line = source.count("\n", 0, offset)
        column = offset - (source.rfind("\n", 0, offset) + 1)
        return types.Position(line=line, character=column)
    return doc.position_codec.range_to_client_units(doc.lines, types.Range(start=position(start), end=position(end)))


def diagnostics_for(doc, sentences) -> list[types.Diagnostic]:
    found = []
    for s in sentences:
        if s.score >= server.threshold:
            severity = types.DiagnosticSeverity.Warning
            message = (f"Possible slop comment (score {s.score:.2f}): this sentence may depend on the AI agent's "
                       "session (the chat, its machine, or a plan outside the repository) rather than the code.")
        elif s.score >= server.hint_threshold:
            severity = types.DiagnosticSeverity.Hint
            message = f"Borderline slop comment (score {s.score:.2f})."
        else:
            continue
        found.append(types.Diagnostic(range=to_range(doc, doc.source, s.start, s.end), message=message,
                                      severity=severity, source=SOURCE))
    return found


async def analyze(ls: SlopServer, uri: str, delay: float = 0.0) -> None:
    """Score one document and publish its diagnostics, unless it changed while it was being scored."""
    if delay:
        await asyncio.sleep(delay)
    if not uri.endswith(".py"):
        return
    await asyncio.to_thread(ls.model_ready.wait)
    doc = ls.workspace.get_text_document(uri)
    version, source = doc.version, doc.source
    filename = Path(unquote(urlparse(uri).path)).name
    sentences = await asyncio.to_thread(ls.score, source, filename)
    doc = ls.workspace.get_text_document(uri)
    if doc.version != version:  # edited meanwhile: a newer analysis is already scheduled
        return
    ls.text_document_publish_diagnostics(
        types.PublishDiagnosticsParams(uri=uri, version=version, diagnostics=diagnostics_for(doc, sentences)))


def schedule(ls: SlopServer, uri: str, delay: float) -> None:
    """Start a fresh analysis for uri, cancelling one that is still waiting or running."""
    previous = ls.pending.pop(uri, None)
    if previous:
        previous.cancel()
    ls.pending[uri] = asyncio.ensure_future(analyze(ls, uri, delay))


@server.feature(types.INITIALIZE)
def initialize(ls: SlopServer, params: types.InitializeParams) -> None:
    options = params.initialization_options or {}
    ls.threshold = float(options.get("threshold", ls.threshold))
    ls.hint_threshold = float(options.get("hintThreshold", ls.hint_threshold))
    threading.Thread(target=ls.load_model, daemon=True).start()


@server.feature(types.TEXT_DOCUMENT_DID_OPEN)
def did_open(ls: SlopServer, params: types.DidOpenTextDocumentParams) -> None:
    schedule(ls, params.text_document.uri, 0.0)


@server.feature(types.TEXT_DOCUMENT_DID_CHANGE)
def did_change(ls: SlopServer, params: types.DidChangeTextDocumentParams) -> None:
    schedule(ls, params.text_document.uri, DEBOUNCE_SECONDS)


@server.feature(types.TEXT_DOCUMENT_DID_SAVE)
def did_save(ls: SlopServer, params: types.DidSaveTextDocumentParams) -> None:
    schedule(ls, params.text_document.uri, 0.0)


@server.feature(types.TEXT_DOCUMENT_DID_CLOSE)
def did_close(ls: SlopServer, params: types.DidCloseTextDocumentParams) -> None:
    uri = params.text_document.uri
    task = ls.pending.pop(uri, None)
    if task:
        task.cancel()
    ls.text_document_publish_diagnostics(types.PublishDiagnosticsParams(uri=uri, diagnostics=[]))


if __name__ == "__main__":
    server.start_io()
