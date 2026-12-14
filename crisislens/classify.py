"""Automatic document classification (source type).

Classes: official_report | official_data | encyclopedia | news | other

Model: TF-IDF (word 1-2 grams + char 3-5 grams on the first 3,000 characters)
+ multinomial logistic regression. Rationale: document *type* is signalled by
genre vocabulary and layout ("Tropical Cyclone Report", "Synoptic History",
"magnitude,depth,place" headers, encyclopedic "is a/was a" openings, news
datelines and quotes). Sparse n-grams capture this well with few training
examples; a transformer would be over-sized for ~60 documents.
Labels come for free from the source of each file (weak supervision); the
provenance headers added by our download script are REMOVED before training
(strip_provenance) so the model cannot cheat by reading "Wikipedia"/"Wikinews".
Evaluated with stratified cross-validation (experiments/exp_classification.py).
A transparent rule-based fallback is used until a model has been trained.
"""
from __future__ import annotations
import pickle, re
from pathlib import Path

LABELS = ["official_report", "official_data", "encyclopedia", "news", "other"]
_PROV = re.compile(r"^(TITLE:|SOURCE:|PUBLISHED:|Wikipedia article ').*$", re.M)


def strip_provenance(text: str) -> str:
    return _PROV.sub("", text)


def rule_classify(text: str, fmt: str = "") -> str:
    head = text[:4000].lower()
    if fmt in {"csv", "json"} or ("magnitude" in head and "depth" in head and head.count(",") > 30):
        return "official_data"
    if "tropical cyclone report" in head[:1500] or "situation report" in head[:1500]:
        return "official_report"
    if "wikinews" in head[:300] or "current events" in head[:300] or re.search(r"\b(said on|officials said|told reporters|said in a statement)\b", head):
        return "news"
    if "national hurricane center" in head[:600]:
        return "official_report"
    if "wikipedia" in head or re.search(r"\b(is|was) (a|an|the) .{0,60}(hurricane|earthquake|cyclone|storm)\b", head):
        return "encyclopedia"
    if "wikinews" in head or re.search(r"\b(said|told reporters|according to|officials said)\b", head):
        return "news"
    return "other"


class DocClassifier:
    def __init__(self):
        self.model = None

    def fit(self, texts, labels):
        from sklearn.pipeline import make_pipeline, make_union
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        feats = make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=30000),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=30000))
        self.model = make_pipeline(feats, LogisticRegression(max_iter=2000, C=5.0))
        self.model.fit([strip_provenance(t)[:3000] for t in texts], labels)
        return self

    def predict(self, text, fmt=""):
        if self.model is None:
            return rule_classify(text, fmt), None
        proba = self.model.predict_proba([strip_provenance(text)[:3000]])[0]
        i = proba.argmax()
        return self.model.classes_[i], float(proba[i])

    def save(self, path: Path):
        path.write_bytes(pickle.dumps(self.model))

    def load(self, path: Path):
        if path.exists():
            self.model = pickle.loads(path.read_bytes())
        return self
