"""Page structure and event wiring."""

import logging
from pathlib import Path

import gradio as gr

from reviewlens import InvalidInputError
from reviewlens.config import Settings

from . import render
from .engine import AnalysisEngine, EngineState
from .samples import SAMPLES

logger = logging.getLogger("reviewlens.ui")

TITLE = "ReviewLens AI"

THEME = gr.themes.Base(font=["Bricolage Grotesque", "Trebuchet MS", "sans-serif"])

# Gradio's own css option rewrites selectors and drops @property, so the stylesheet goes here.
HEAD = f"""
<meta name="theme-color" content="#ffc629">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wdth,wght@12..96,75..100,400..800&family=Literata:opsz,wght@7..72,400..600&display=swap">
<style>{Path(__file__).with_name("styles.css").read_text(encoding="utf-8")}</style>
"""  # noqa: E501

# The design is light only, so a dark system theme must not restyle the widgets.
# The hero lens follows the pointer; it is decorative, so nothing depends on it.
PAGE_JS = """() => {
  document.body.classList.remove('dark');
  document.addEventListener('pointermove', (event) => {
    const lens = event.target.closest?.('.rl-lens');
    if (!lens) return;
    const box = lens.getBoundingClientRect();
    lens.style.animation = 'none';
    lens.style.setProperty('--lens-x', `${(event.clientX - box.left) / box.width * 100}%`);
    lens.style.setProperty('--lens-y', `${(event.clientY - box.top) / box.height * 100}%`);
  }, {passive: true});
}"""

_COUNTER_JS = """(text) => {
  const limit = %d, used = [...(text || '').trim()].length, over = used - limit;
  const n = (value) => value.toLocaleString('en-US');
  return over > 0
    ? `<div class="rl-counter" data-over>${n(used)} of ${n(limit)} characters. ` +
      `Remove ${n(over)} to analyze.</div>`
    : `<div class="rl-counter">${n(used)} of ${n(limit)} characters</div>`;
}"""

# Results are below the writing sheet: show them, or return to the text to fix it.
_REVEAL_RESULTS_JS = """() => {
  if (document.querySelector('.rl-input-error')) {
    document.querySelector('.rl-text textarea')?.focus();
    return;
  }
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.getElementById('results')
    ?.scrollIntoView({behavior: still ? 'auto' : 'smooth', block: 'start'});
}"""


def build_app(engine: AnalysisEngine, settings: Settings | None = None) -> gr.Blocks:
    """Build the page around ``engine``. The caller decides when to start loading."""
    settings = settings or Settings()

    def begin(text: str = ""):
        """Lock the controls and show progress before the slow work starts."""
        return (
            "",
            render.loading(engine.state, text or ""),
            gr.update(interactive=False),
            gr.update(value="Analyzing…", interactive=False),
            *[gr.update(interactive=False)] * (1 + len(SAMPLES)),
        )

    def run(text: str):
        """Return (input message, results, status) for ``text``."""
        try:
            message, results = "", render.report(engine.analyze(text))
        except InvalidInputError as error:
            message, results = render.input_error(str(error)), render.initial()
        except Exception as error:
            logger.error("ui_analysis_failed", extra={"detail": type(error).__name__})
            message, results = "", render.unexpected_failure()
        return message, results, render.status(engine.state)

    def finish():
        return (
            gr.update(interactive=True),
            gr.update(value="Analyze", interactive=True),
            *[gr.update(interactive=True)] * (1 + len(SAMPLES)),
        )

    def poll_status():
        state = engine.state
        return render.status(state), gr.Timer(active=state is EngineState.LOADING)

    with gr.Blocks(title=TITLE, analytics_enabled=False, fill_width=True) as app:
        with gr.Column(elem_classes="rl-hero", min_width=0):
            with gr.Row(elem_classes="rl-header"):
                gr.HTML(render.BRAND)
                gr.HTML(render.NAVIGATION)
                status = gr.HTML(render.status(engine.state))
            gr.HTML(render.opening())

        with gr.Row(elem_classes="rl-sheet", elem_id="analyzer"):
            with gr.Column(elem_classes="rl-compose", min_width=0):
                text = gr.Textbox(
                    label="Feedback to analyze",
                    placeholder="The lectures were clear, but the lab computers kept freezing…",
                    lines=6,
                    max_lines=14,
                    elem_classes="rl-text",
                )
                counter = gr.HTML(render.counter(settings.max_chars))
                message = gr.HTML("")
                with gr.Row(elem_classes="rl-actions"):
                    analyze = gr.Button("Analyze", variant="primary", elem_id="analyze")
                    clear = gr.Button("Clear", elem_id="clear")
            with gr.Column(elem_classes="rl-rail", min_width=0):
                gr.HTML("<h2>Or try an example</h2>")
                samples = {name: gr.Button(name) for name in SAMPLES}

        with gr.Column(elem_classes="rl-results", elem_id="results", min_width=0):
            results = gr.HTML(render.initial())

        gr.HTML(render.about(settings))

        quiet = {"show_progress": "hidden", "api_visibility": "private"}
        controls = [text, analyze, clear, *samples.values()]

        # "once" drops repeat clicks until ``begin`` has disabled the controls.
        gr.on(
            [analyze.click, text.submit],
            begin,
            inputs=text,
            outputs=[message, results, *controls],
            queue=False,
            trigger_mode="once",
            **quiet,
        ).then(
            run, inputs=text, outputs=[message, results, status], concurrency_limit=1, **quiet
        ).then(finish, outputs=controls, queue=False, **quiet).then(js=_REVEAL_RESULTS_JS, fn=None)

        def reset(value: str = ""):
            return value, "", render.initial()

        clear.click(reset, outputs=[text, message, results], queue=False, **quiet)
        for name, button in samples.items():
            button.click(
                lambda sample=SAMPLES[name]: reset(sample),
                outputs=[text, message, results],
                queue=False,
                **quiet,
            )
        text.change(
            fn=None, inputs=text, outputs=counter, js=_COUNTER_JS % settings.max_chars, **quiet
        )

        timer = gr.Timer(1)
        gr.on([app.load, timer.tick], poll_status, outputs=[status, timer], queue=False, **quiet)
    return app
