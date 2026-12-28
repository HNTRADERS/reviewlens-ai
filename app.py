"""ReviewLens AI entry point, used locally and by Hugging Face Spaces."""

import os

from reviewlens.logging_config import configure_logging
from ui.engine import AnalysisEngine
from ui.layout import CSS_PATH, FORCE_LIGHT_JS, THEME, build_app

configure_logging()

# Set by Hugging Face on ZeroGPU Spaces only.
on_zero_gpu = os.getenv("SPACES_ZERO_GPU", "").lower() in {"1", "t", "true"}

if on_zero_gpu:
    from ui.zerogpu import ZeroGPUAnalyzer

    engine = AnalysisEngine(ZeroGPUAnalyzer, preloaded=True)
else:
    engine = AnalysisEngine()

demo = build_app(engine)

if __name__ == "__main__":
    if not on_zero_gpu:
        engine.start()
    demo.launch(
        theme=THEME,
        css_paths=CSS_PATH,
        js=FORCE_LIGHT_JS,
        footer_links=[],
        run_history=False,  # on by default; the page promises feedback is not saved
    )
