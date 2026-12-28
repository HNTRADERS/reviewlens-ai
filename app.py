"""ReviewLens AI entry point, used locally and by Hugging Face Spaces."""

from reviewlens.logging_config import configure_logging
from ui.engine import AnalysisEngine
from ui.layout import CSS_PATH, FORCE_LIGHT_JS, THEME, build_app

configure_logging()
engine = AnalysisEngine()
demo = build_app(engine)

if __name__ == "__main__":
    engine.start()
    demo.launch(
        theme=THEME,
        css_paths=CSS_PATH,
        js=FORCE_LIGHT_JS,
        footer_links=[],
        run_history=False,  # on by default; the page promises feedback is not saved
    )
