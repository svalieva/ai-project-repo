"""What the app uses: load_model() and predict(). No training happens here."""
import pickle

import numpy as np

from . import CATEGORIES
from .features import tokenize
from .text import clean

DEFAULT_PATH = "models/model.pkl"
THRESHOLD = 0.5   # below this confidence low_confidence=True and the app asks the user to choose


class Pipeline:
    """Text preparation settings + a trained model, saved together in one file."""

    def __init__(self, model, units="words", drop_digits=False, drop_amounts=False, name=""):
        self.model = model
        self.units = units
        self.drop_digits = drop_digits
        self.drop_amounts = drop_amounts
        self.name = name

    def tokens(self, texts):
        return [tokenize(t, self.units, self.drop_digits, drop_amounts=self.drop_amounts)
                for t in texts]

    def fit(self, texts, labels, val=None):
        y = [CATEGORIES.index(c) for c in labels]
        v = None
        if val is not None:
            v = (self.tokens(val[0]), [CATEGORIES.index(c) for c in val[1]])
        self.model.fit(self.tokens(texts), y, v)
        # words seen in training; the app warns when none of the input words is known
        self.vocab = {w for t in texts for w in clean(t)}
        return self

    def predict_proba(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return self.model.predict_proba(self.tokens(texts))

    def predict_labels(self, texts):
        return [CATEGORIES[i] for i in np.argmax(self.predict_proba(texts), axis=1)]


def save_model(pipeline, path=DEFAULT_PATH):
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)


def load_model(path=DEFAULT_PATH):
    """Load the trained model from file. Only open model files you created yourself."""
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(model, text, threshold=THRESHOLD):
    """Return {"category", "confidence", "top3", "low_confidence"} for one text.

    category is always the most probable class (= top3[0]). If its probability is
    below `threshold`, low_confidence is True and the app asks the user to pick
    from top3 or choose another category by hand.
    """
    p = model.predict_proba([text])[0]
    order = np.argsort(-p)[:3]
    top3 = [[CATEGORIES[i], round(float(p[i]), 4)] for i in order]
    best, conf = top3[0]
    return {
        "category": best,
        "confidence": conf,
        "top3": top3,
        "low_confidence": conf < threshold,
    }
