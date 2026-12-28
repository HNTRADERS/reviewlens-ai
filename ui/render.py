"""Pure functions that turn backend results into HTML.

Every dynamic value passes through ``escape``: ``gr.HTML`` does not sanitize.
"""

from html import escape

from reviewlens import AnalysisReport, ClassificationResult, SentimentResult, SummaryResult
from reviewlens.config import Settings
from reviewlens.schemas import SegmentSentiment, Sentiment, Stage, StageError

from .engine import MODEL_UNAVAILABLE, EngineState

_SYMBOLS = {Sentiment.POSITIVE: "+", Sentiment.NEUTRAL: "", Sentiment.NEGATIVE: "\u2212"}

_STATUS = {
    EngineState.LOADING: "Loading AI models…",
    EngineState.READY: "AI analysis ready",
    EngineState.DEGRADED: "Some AI models unavailable",
    EngineState.UNAVAILABLE: "AI models unavailable",
}

_PREVIEW_CHARS = 600
_MIN_LABELLED_SHARE = 0.14  # narrower bar parts have no room for their percentage

_TITLES = {
    Stage.SENTIMENT: "Sentiment",
    Stage.SUMMARY: "Summary",
    Stage.CLASSIFICATION: "Topic",
}


def percent(score: float) -> str:
    """Format a score without rounding it up to certainty or down to nothing."""
    if 0 < score < 0.01:
        return "<1%"
    if 0.99 < score < 1:
        return ">99%"
    return f"{score:.0%}"


def _plural(count: int, noun: str) -> str:
    return f"{count:,} {noun}" if count == 1 else f"{count:,} {noun}s"


# --- Status, messages and whole-panel states ---------------------------------


def status(state: EngineState) -> str:
    return (
        f'<div class="rl-status" data-state="{state}" role="status">'
        f'<span class="rl-dot" aria-hidden="true"></span>{_STATUS[state]}</div>'
    )


def counter(limit: int) -> str:
    return f'<div class="rl-counter">0 of {limit:,} characters</div>'


def input_error(message: str) -> str:
    return f'<div class="rl-input-error" role="alert">{escape(message)}</div>'


def initial() -> str:
    return f"""
<div class="rl-guide">
  <h2>What you get back</h2>
  <dl>
    <div><dt>Sentiment</dt>
      <dd>Your feedback marked sentence by sentence as positive, neutral or negative.</dd></div>
    <div><dt>Summary</dt>
      <dd>A shorter version, for feedback of {Settings().min_summary_words} words or more.</dd>
    </div>
    <div><dt>Topic</dt><dd>What it is mainly about, with the runners-up.</dd></div>
  </dl>
</div>"""


def loading(state: EngineState, text: str = "") -> str:
    """Show the reader's own text out of focus while the models work on it."""
    if state is EngineState.LOADING:
        title, note = (
            "Loading the AI models…",
            "The first analysis waits for them. On a new installation they are "
            "downloaded first, which can take several minutes.",
        )
    else:
        title, note = "Analyzing your feedback…", "Longer feedback takes a few seconds more."
    preview = escape(text.strip()[:_PREVIEW_CHARS])
    scan = f'<div class="rl-scan" aria-hidden="true"><p>{preview}</p><span></span></div>'
    return (
        f'<div class="rl-state rl-loading"><div role="status"><h2>{title}</h2><p>{note}</p></div>'
        f"{scan if preview else ''}</div>"
    )


def unexpected_failure() -> str:
    return (
        '<div class="rl-state" role="alert"><h2>The analysis did not finish</h2>'
        "<p>Something went wrong before any result was produced. Your text is still in the "
        "box, so you can select Analyze to try again.</p></div>"
    )


# --- Results -----------------------------------------------------------------


def report(result: AnalysisReport) -> str:
    seconds = sum(result.durations_ms.values()) / 1000
    parts = [
        f'<p class="rl-meta" role="status">{_plural(result.source.word_count, "word")} '
        f"analyzed in {seconds:.1f} seconds</p>"
    ]
    if len(result.errors) == len(Stage) and all(
        error.code == MODEL_UNAVAILABLE for error in result.errors.values()
    ):
        parts.append(
            '<div class="rl-notice rl-notice-error"><strong>No AI model could be loaded.</strong> '
            "Check the internet connection, then select Analyze to try again.</div>"
        )
    parts += [
        _card(Stage.SENTIMENT, result, lambda r: _sentiment(r.sentiment, r.source.text)),
        _card(Stage.SUMMARY, result, lambda r: _summary(r.summary)),
        _card(Stage.CLASSIFICATION, result, lambda r: _topics(r.classification)),
    ]
    return f'<div class="rl-report">{"".join(parts)}</div>'


def _card(stage: Stage, result: AnalysisReport, body) -> str:
    error = result.errors.get(stage)
    content = _stage_error(error) if error else body(result)
    return (
        f'<section class="rl-card" data-stage="{stage}" aria-labelledby="rl-{stage}">'
        f'<h2 id="rl-{stage}">{_TITLES[stage]}</h2>{content}</section>'
    )


def _stage_error(error: StageError) -> str:
    if error.code == "too_short_to_summarize":
        return f'<p class="rl-unavailable">{escape(error.message)}</p>'
    return (
        '<div class="rl-notice rl-notice-error"><strong>This result is unavailable.</strong> '
        f"{escape(error.message)}</div>"
    )


def _sentiment(result: SentimentResult, text: str) -> str:
    bar = "".join(
        f'<span data-sentiment="{label}" style="flex-grow:{result.scores[label]:.4f}" '
        f'title="{label.capitalize()} {percent(result.scores[label])}">'
        f"{percent(result.scores[label]) if result.scores[label] >= _MIN_LABELLED_SHARE else ''}"
        "</span>"
        for label in Sentiment
        if result.scores[label] >= 0.005
    )
    legend = "".join(
        f'<li><span class="rl-key" data-sentiment="{label}" aria-hidden="true">'
        f"{_SYMBOLS[label]}</span>{label.capitalize()}"
        f"<strong>{percent(result.scores[label])}</strong></li>"
        for label in Sentiment
    )
    mixed = (
        '<div class="rl-notice rl-notice-warning"><strong>Mixed opinions.</strong> This feedback '
        "makes both positive and negative points, so the overall label tells only part of "
        "the story.</div>"
        if result.is_mixed
        else ""
    )
    segments = result.segments or (SegmentSentiment(text, result.label, result.confidence),)
    return (
        f'<div class="rl-sentiment"><div><p class="rl-lead">{result.label.capitalize()} '
        f"<span>{percent(result.confidence)} confidence</span></p>"
        f'<div class="rl-split" aria-hidden="true">{bar}</div>'
        f'<ul class="rl-legend">{legend}</ul>{mixed}</div>'
        f'<blockquote class="rl-marked">{mark_segments(text, segments)}</blockquote></div>'
    )


def mark_segments(text: str, segments: tuple[SegmentSentiment, ...]) -> str:
    """Return ``text`` with each scored segment marked.

    Post: apart from markup, the text is unchanged and complete; anything the
        backend did not score stays unmarked.
    """
    parts, position = [], 0
    for segment in segments:
        start = text.find(segment.text, position)
        if start < 0:
            continue
        parts.append(escape(text[position:start]))
        position = start + len(segment.text)
        description = f"{segment.label.capitalize()}, {percent(segment.confidence)}"
        parts.append(
            f'<mark data-sentiment="{segment.label}" title="{description}">'
            f'<span class="rl-symbol" aria-hidden="true">{_SYMBOLS[segment.label]}</span>'
            f'{escape(segment.text)}<span class="rl-sr"> ({description})</span></mark>'
        )
    parts.append(escape(text[position:]))
    return "".join(parts)


def _summary(result: SummaryResult) -> str:
    return (
        f'<p class="rl-summary">{escape(result.summary)}</p>'
        f'<p class="rl-note">{_plural(result.source_word_count, "word")} shortened to '
        f"{result.word_count:,}. Written by AI, so check it against the original.</p>"
    )


def _topics(result: ClassificationResult) -> str:
    warning = (
        ""
        if result.is_confident
        else '<div class="rl-notice rl-notice-warning"><strong>Low confidence.</strong> No '
        "single topic clearly fits this feedback, so treat this as a guess.</div>"
    )
    rows = "".join(
        f"<li><span>{escape(item.topic)}</span>"
        f'<span class="rl-track" aria-hidden="true"><i style="width:{item.score:.2%}"></i></span>'
        f"<strong>{percent(item.score)}</strong></li>"
        for item in result.ranked
    )
    return (
        f'<p class="rl-lead">{escape(result.topic)} '
        f"<span>{percent(result.confidence)} confidence</span></p>{warning}"
        f'<ol class="rl-topics">{rows}</ol>'
    )


# --- Static page sections ----------------------------------------------------

BRAND = """
<a class="rl-skip" href="#analyzer">Skip to the analyzer</a>
<div class="rl-brand" translate="no">
  <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M20.5 20.5 29 29" stroke="#2b1736"
  stroke-width="5" stroke-linecap="round"/><circle cx="13" cy="13" r="10.5" fill="#fff"
  stroke="#2b1736" stroke-width="3.5"/><path d="M8 11h10M8 15.5h6" stroke="#2b1736"
  stroke-width="2.4" stroke-linecap="round"/></svg>
  <span>ReviewLens AI</span>
</div>"""

NAVIGATION = """
<nav class="rl-nav" aria-label="Page sections">
  <a href="#analyzer">Analyzer</a><a href="#about">About</a>
</nav>"""

# The labels the sentiment model really gave the "Hostel complaint" example.
_LENS_SEGMENTS = (
    ("positive", "The hostel is close to campus and the rooms are clean."),
    ("negative", "My roommate and I had no hot water for eleven days in January."),
    ("neutral", "The warden was polite but kept saying that maintenance had been informed."),
    ("positive", "Meals are served on time and the food is better than last year."),
    ("negative", "Fees increased by fifteen percent this year without any explanation."),
)


def opening() -> str:
    """The headline beside a blurred review that a lens brings into focus."""
    marked = " ".join(
        f'<mark data-sentiment="{label}"><span class="rl-symbol">{_SYMBOLS[Sentiment(label)]}'
        f"</span>{text}</mark>"
        for label, text in _LENS_SEGMENTS
    )
    return f"""
<div class="rl-opening">
  <div>
    <h1>Turn feedback into meaningful insights.</h1>
    <p class="rl-intro">Paste a review, survey answer or complaint in English. ReviewLens AI shows
    how it feels, what it says in short, and what it is about.</p>
  </div>
  <div class="rl-lens" aria-hidden="true">
    <p class="rl-lens-far">{marked}</p>
    <p class="rl-lens-near">{marked}</p>
    <span class="rl-lens-ring"></span>
  </div>
</div>"""


def about(settings: Settings) -> str:
    def model(name: str) -> str:
        return f'<a href="https://huggingface.co/{name}" target="_blank" rel="noopener">{name}</a>'

    return f"""
<section class="rl-about" id="about">
  <h2>Three models, one reading</h2>
  <p>ReviewLens AI reads one piece of written feedback at a time and runs three separate
  techniques on it. Each uses a pre-trained model from Hugging Face, and if one fails the
  others still give their results.</p>
  <table>
    <thead><tr><th scope="col">Technique</th><th scope="col">What it does</th>
    <th scope="col">Model</th><th scope="col">License</th></tr></thead>
    <tbody>
      <tr><th scope="row">Sentiment analysis</th>
        <td>Scores the whole text and each sentence, and points out mixed opinions.</td>
        <td>{model(settings.sentiment_model.repo_id)}<br>by Cardiff NLP</td>
        <td><a href="https://creativecommons.org/licenses/by/4.0/" target="_blank"
          rel="noopener">CC BY 4.0</a></td></tr>
      <tr><th scope="row">Summarization</th>
        <td>Shortens feedback of {settings.min_summary_words} words or more.</td>
        <td>{model(settings.summary_model.repo_id)}<br>by Falcons.ai</td><td>Apache 2.0</td></tr>
      <tr><th scope="row">Topic classification</th>
        <td>Ranks {len(settings.topics)} topics by how well they fit.</td>
        <td>{model(settings.topic_model.repo_id)}<br>by Moritz Laurer</td><td>MIT</td></tr>
    </tbody>
  </table>
  <div class="rl-about-notes">
    <div><h3>Good to know</h3>
      <p>AI results can be wrong. Only English is supported, and Urdu written in Latin letters
      may be accepted by mistake. Summaries can leave out important points.</p></div>
    <div><h3>Built with</h3>
      <p>Python, Gradio, PyTorch and Hugging Face Transformers, and tested with PyTest. The app
      does not save your feedback.</p></div>
  </div>
</section>"""
