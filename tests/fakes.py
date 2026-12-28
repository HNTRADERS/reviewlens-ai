"""Lightweight stand-ins for the real models."""

from reviewlens.models import LazyModel

LONG_TEXT = (
    "The professors explain difficult ideas clearly and the lectures are well organised. "
    "However, the registration portal crashes every semester and nobody answers the phone. "
    "The library is quiet and well stocked, although it closes far too early in the evening. "
    "I hope the university fixes these problems before next year."
)


class FakeModel:
    max_input_tokens = 512

    def __init__(self, error=None):
        self.error = error
        self.calls = 0

    def count_tokens(self, text):
        return len(text.split())

    def _record_call(self):
        self.calls += 1
        if self.error:
            raise self.error


class FakeSentimentModel(FakeModel):
    """Scores by cue word so different segments can get different labels."""

    def __init__(self, overall=None, error=None):
        super().__init__(error)
        self.overall = overall

    def predict(self, texts):
        self._record_call()
        scores = [self._score(text) for text in texts]
        if self.overall:
            scores[0] = self.overall
        return scores

    @staticmethod
    def _score(text):
        if "good" in text:
            return {"positive": 0.9, "neutral": 0.08, "negative": 0.02}
        if "bad" in text:
            return {"positive": 0.02, "neutral": 0.08, "negative": 0.9}
        return {"positive": 0.1, "neutral": 0.8, "negative": 0.1}


class FakeTopicModel(FakeModel):
    """The last candidate always wins, so ranking must reorder the input."""

    def score(self, text, candidates, template):
        self._record_call()
        total = sum(range(1, len(candidates) + 1))
        return {c: i / total for i, c in enumerate(candidates, start=1)}


class FakeSummaryModel(FakeModel):
    def __init__(self, output="lectures are clear. the portal crashes.", error=None):
        super().__init__(error)
        self.output = output
        self.limits = None

    def generate(self, text, *, min_tokens, max_tokens):
        self._record_call()
        self.limits = (min_tokens, max_tokens)
        return self.output


def lazy(model):
    return LazyModel("fake", lambda: model)
