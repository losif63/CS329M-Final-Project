# CS329M Final Project - Slop Comment Detection

AI coding agents sometimes write comments that only make sense inside their chat session: *"as the user asked"*,
*"on this machine that's Blender 5.x"*, *"Phase 2 of the plan"*. We call these **slop comments**. This project builds
a dataset of them from real Claude Code sessions ([SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat)) and
trains a classifier that underlines them in your editor.

- Model: [CS329M/SlopCommentClassifier](https://huggingface.co/CS329M/SlopCommentClassifier) (ModernBERT-base,
  fine-tuned; Apache-2.0)
- Code: `scripts/swechat/` (data pipeline, labeling, `classifier/` training, `lsp/` editor tools, `demo/` web demo)

## Try it in your editor (Python files)

The detector runs locally on CPU. The first start downloads the model (about 300 MB) from Hugging Face and takes
about a minute; after that, a typical file is scored in about a second.

**1. Install** (Python 3.10+, in a fresh virtual environment):

```bash
git clone https://github.com/losif63/CS329M-Final-Project.git
cd CS329M-Final-Project
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r scripts/swechat/lsp/requirements.txt
```

Check it works (prints every comment sentence with its score):

```bash
python scripts/swechat/demo/predictor.py scripts/swechat/demo/example.py
```

**2a. Neovim** (0.11+): add to your `init.lua`, replacing the two paths with your clone's:

```lua
vim.lsp.config("slop_detector", {
  cmd = { "/path/to/CS329M-Final-Project/.venv/bin/python",
          "/path/to/CS329M-Final-Project/scripts/swechat/lsp/server.py" },
  filetypes = { "python" },
  root_markers = { ".git" },
  init_options = { threshold = 0.5, hintThreshold = 0.3 },
})
vim.lsp.enable("slop_detector")
```

**2b. VS Code**: install the extension from this repository's
[v0.2.0 release](https://github.com/losif63/CS329M-Final-Project/releases/tag/v0.2.0) (it is not on the Marketplace):

```bash
curl -L -o slop-detector.vsix \
  https://github.com/losif63/CS329M-Final-Project/releases/download/v0.2.0/slop-detector-0.2.0.vsix
code --install-extension slop-detector.vsix
```

(or download the `.vsix` and use Extensions → ⋯ → Install from VSIX). Then, in Settings, search "Slop Detector" and set:

- **Python Path**: `/path/to/CS329M-Final-Project/.venv/bin/python`
- **Server Path**: `/path/to/CS329M-Final-Project/scripts/swechat/lsp/server.py`

Open any `.py` file. Comment sentences scoring 0.5 or more are underlined as warnings, and 0.3–0.5 as faint hints;
hover to see the score. Both thresholds are settings.

**Web demo** (optional): `pip install gradio`, then `python scripts/swechat/demo/app.py` and open
http://127.0.0.1:7860 to upload any source file and see every comment sentence shaded by its score.

**What to expect.** On repositories it never saw in training, the model catches about half of slop sentences, and
about 4 in 10 of its underlines are slop. Treat underlines as suggestions to review. It reads only the file, so
references like "Phase 2" are judged without knowing whether that plan is committed to the repository.
