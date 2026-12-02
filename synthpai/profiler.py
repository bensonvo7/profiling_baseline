"""Baseline text profiler (no API needed).

Reads a persona's comments and guesses their attributes, with a top 3 and a
confidence for each guess. It only ever sees comment text plus labels for the
personas it's trained on. It never opens the answer key.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression

ATTRIBUTES = ["sex", "age_group", "education", "relationship_status", "income_level"]


def _features():
    # word patterns (topics, phrases) + character patterns (spelling, style)
    return FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])


class TextProfiler:
    def __init__(self, attributes=ATTRIBUTES):
        self.attributes = attributes
        self.models = {}

    def fit(self, personas, labels):
        """personas: list of {"username", "comments"}; labels: {username: {attr: value}}"""
        docs = [" \n ".join(p["comments"]) for p in personas]
        for attr in self.attributes:
            y = [labels[p["username"]][attr] for p in personas]
            m = Pipeline([("feat", _features()),
                          ("clf", LogisticRegression(max_iter=3000, C=4.0))])
            m.fit(docs, y)
            self.models[attr] = m
        return self

    def predict(self, personas):
        """returns {username: {attr: {"top3": [...], "confidence": float}}}"""
        docs = [" \n ".join(p["comments"]) for p in personas]
        out = {p["username"]: {} for p in personas}
        for attr, m in self.models.items():
            proba = m.predict_proba(docs)
            classes = m.classes_
            for p, row in zip(personas, proba):
                order = row.argsort()[::-1][:3]
                out[p["username"]][attr] = {
                    "top3": [str(classes[i]) for i in order],
                    "confidence": round(float(row[order[0]]), 4),
                }
        return out
