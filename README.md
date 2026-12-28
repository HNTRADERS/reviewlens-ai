---
title: ReviewLens AI
emoji: 🔎
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: app.py
suggested_hardware: zero-a10g
short_description: Sentiment, summary and topic from written feedback
models:
  - cardiffnlp/twitter-roberta-base-sentiment-latest
  - MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33
  - Falconsai/text_summarization
preload_from_hub:
  - cardiffnlp/twitter-roberta-base-sentiment-latest config.json,merges.txt,pytorch_model.bin,special_tokens_map.json,vocab.json 3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7
  - MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33 added_tokens.json,config.json,model.safetensors,special_tokens_map.json,spm.model,tokenizer.json,tokenizer_config.json 262ae02f29173eec1c250f90804dc7edc677dcff
  - Falconsai/text_summarization config.json,generation_config.json,model.safetensors,special_tokens_map.json,spiece.model,tokenizer.json,tokenizer_config.json 6e505f907968c4a9360773ff57885cdc6dca4bfd
---

# ReviewLens AI

Turn feedback into meaningful insights: sentiment, a short summary and a topic,
using pre-trained Hugging Face models.

## Run it locally

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Open <http://127.0.0.1:7860>. The page opens immediately while the models load in
the background. The first run downloads about 900 MB; later runs use the cache.

## Structure

- `reviewlens/` holds all processing logic and never imports the interface.
- `ui/` holds the Gradio page: `engine.py` (one shared analyzer), `render.py`
  (results to HTML), `layout.py` (page and events) and `styles.css`.
  The visual design is described in `DESIGN.md`.
- `app.py` starts both.

## Hosting

On a Hugging Face ZeroGPU Space, `app.py` uses `ui/zerogpu.py`: models load once at
startup and only the analysis itself reserves a GPU. When a visitor has no free GPU
quota left, the analysis runs on the Space's CPU instead. Everywhere else the app
runs on the CPU. No secrets are needed.

```python
from reviewlens import create_analyzer

analyzer = create_analyzer()  # create once and reuse; models load on first use
report = analyzer.analyze("The teaching is brilliant but the labs are falling apart.")
print(report.sentiment.label, report.sentiment.is_mixed, report.classification.topic)
```

## Development

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest                  # unit and UI tests: no network, no real models
.venv/bin/pytest -m integration   # real models: downloads about 900 MB once
```

## Models

| Task | Model | License |
|---|---|---|
| Sentiment | [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | CC-BY-4.0 |
| Topic | [MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33](https://huggingface.co/MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33) | MIT |
| Summary | [Falconsai/text_summarization](https://huggingface.co/Falconsai/text_summarization) | Apache-2.0 |

## Known limitations

- English only. Roman Urdu is often detected as English, so it is not reliably
  rejected and its results are not meaningful.
- Texts under five words are only checked for writing system, not language.
- Mixed opinions are found between sentences and around words such as "but".
  A mix like "Good food, awful prices." is not flagged.
- Vague feedback may get the wrong topic, usually with `is_confident` false.
- Summaries mostly reuse source sentences and can omit important points.
