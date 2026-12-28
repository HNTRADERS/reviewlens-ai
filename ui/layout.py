"""Page structure and event wiring."""

import logging
from pathlib import Path

import gradio as gr

from reviewlens import InvalidInputError
from reviewlens.config import Settings

from . import render
from .engine import AnalysisEngine, CapacityError, EngineState
from .samples import SAMPLES

logger = logging.getLogger("reviewlens.ui")

CSS_PATH = Path(__file__).with_name("styles.css")
TITLE = "ReviewLens AI"

THEME = gr.themes.Base(
    primary_hue="indigo",
    neutral_hue="gray",
    font=[gr.themes.GoogleFont("Schibsted Grotesk"), "system-ui", "sans-serif"],
)

# The design is light only, so a dark system theme must not restyle the widgets.
FORCE_LIGHT_JS = "() => document.body.classList.remove('dark')"

_COUNTER_JS = """(text) => {
  const limit = %d, used = [...(text || '').trim()].length, over = used - limit;
  const n = (value) => value.toLocaleString('en-US');
  return over > 0
    ? `<div class="rl-counter" data-over>${n(used)} of ${n(limit)} characters. ` +
      `Remove ${n(over)} to analyze.</div>`
    : `<div class="rl-counter">${n(used)} of ${n(limit)} characters</div>`;
}"""

# On narrow screens the results are below the input, so bring them into view.
_REVEAL_RESULTS_JS = """() => {
  if (window.innerWidth > 900 || document.querySelector('.rl-input-error')) return;
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.getElementById('results')
    ?.scrollIntoView({behavior: still ? 'auto' : 'smooth', block: 'start'});
}"""


def build_app(engine: AnalysisEngine, settings: Settings | None = None) -> gr.Blocks:
    """Build the page around ``engine``. The caller decides when to start loading."""
    settings = settings or Settings()

    def begin():
        """Lock the controls and show progress before the slow work starts."""
        return (
            "",
            render.loading(engine.state),
            gr.update(interactive=False),
            gr.update(value="Analyzing", interactive=False),
            *[gr.update(interactive=False)] * (1 + len(SAMPLES)),
        )

    def run(text: str):
        """Return (input message, results, status) for ``text``."""
        try:
            message, results = "", render.report(engine.analyze(text))
        except InvalidInputError as error:
            message, results = render.input_error(str(error)), render.initial()
        except CapacityError as error:
            message, results = "", render.capacity(str(error))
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
        with gr.Row(elem_classes="rl-header"):
            gr.HTML(render.BRAND)
            gr.HTML(render.NAVIGATION)
            status = gr.HTML(render.status(engine.state))
        gr.HTML(render.INTRO)

        with gr.Row(elem_classes="rl-workspace", elem_id="analyzer"):
            with gr.Column(elem_classes="rl-input", min_width=0):
                text = gr.Textbox(
                    label="Feedback",
                    placeholder="Paste or type feedback here",
                    lines=9,
                    max_lines=14,
                    elem_classes="rl-text",
                )
                counter = gr.HTML(render.counter(settings.max_chars))
                message = gr.HTML("")
                with gr.Row(elem_classes="rl-actions"):
                    analyze = gr.Button("Analyze", variant="primary", elem_id="analyze")
                    clear = gr.Button("Clear", elem_id="clear")
                gr.HTML('<p class="rl-samples-label">Or try an example</p>')
                with gr.Row(elem_classes="rl-samples"):
                    samples = {name: gr.Button(name, size="sm") for name in SAMPLES}
            with gr.Column(elem_classes="rl-results", elem_id="results", min_width=0):
                results = gr.HTML(render.initial())

        gr.HTML(render.about(settings))

        quiet = {"show_progress": "hidden", "api_visibility": "private"}
        controls = [text, analyze, clear, *samples.values()]

        # "once" drops repeat clicks until ``begin`` has disabled the controls.
        gr.on(
            [analyze.click, text.submit],
            begin,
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
