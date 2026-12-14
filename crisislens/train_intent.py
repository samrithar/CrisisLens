"""Fine-tune a small transformer for query-intent classification and compare
with baselines.

Task: intent in {exact_lookup, semantic, temporal, relational, comparative};
the intent drives retriever weighting and decomposition in the router.

Architecture: all-MiniLM-L6-v2 encoder (6 layers, hidden 384, 22.7M params)
+ linear classification head on the [CLS]/first-token representation
(AutoModelForSequenceClassification), full fine-tuning, AdamW lr 5e-5,
4 epochs, batch 16, max_len 64. Justification: queries are short, so a
6-layer distilled encoder has enough capacity; it runs < 10 ms/query on CPU,
which matters because the router runs on every query. MiniLM was distilled
from a larger model with deep self-attention distillation (Wang et al. 2020),
and its sentence-level pretraining gives good sentence representations.

Baselines: (1) hand-written rules (retrieval/engine.py:rule_intent),
           (2) TF-IDF (word 1-2gram) + logistic regression.

Data: templated training queries about OTHER disasters (Katrina, Haiyan, Gorkha,
...) - none of the five corpus events appear in training, so the classifier must
learn the *form* of a question, not memorise our evaluation events. The script
asserts zero exact overlap with eval/queries.json and reports the maximum
character-4-gram similarity between training and evaluation queries.
Evaluation: (a) held-out split of the training distribution,
            (b) the 50+ evaluation queries (out-of-distribution phrasing).

Usage: python -m crisislens.train_intent [--epochs 4]
"""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["exact_lookup", "semantic", "temporal", "relational", "comparative"]

EVENTS = ["Hurricane Katrina", "Hurricane Maria", "Hurricane Harvey", "Typhoon Haiyan", "Cyclone Idai", "Hurricane Dorian",
          "the Gorkha earthquake", "the Haiti earthquake", "the Tohoku earthquake", "the Sichuan earthquake", "Hurricane Irma",
          "Cyclone Freddy", "the Libya floods", "Storm Daniel", "the Pakistan floods", "Hurricane Otis", "Typhoon Rai"]
PLACES = ["Louisiana", "Puerto Rico", "Texas", "the Philippines", "Mozambique", "the Bahamas", "Lima", "Port-au-Prince",
          "Miyagi", "Derna", "Sindh", "Acapulco", "Malawi", "Florida Keys", "Mississippi", "Leyte", "Japan", "Peru"]
METRICS = ["deaths", "fatalities", "people killed", "people missing", "injuries", "displaced people", "damage in dollars",
           "homes destroyed", "the death toll", "evacuations", "casualties", "buildings collapsed"]
TOPICS = ["the flooding", "the storm surge", "building collapses", "the slow rescue response", "the power outages",
          "the landslides", "the high death toll", "poor forecasts", "the aftershocks", "the dam failure", "the infrastructure damage"]
ORGS = ["the Red Cross", "FEMA", "UNICEF", "the WHO", "the army", "local authorities", "the UN", "NGOs", "the coast guard"]
MONTH = ["January", "March", "May", "July", "August", "September", "October", "November"]

TRAIN_TEMPLATES = {
    "exact_lookup": ["{m} {e}", "Give me the number of {m} in {e}.", "Tell me how many {m} {e} caused",
                     "what is the total of {m} for {e}", "{e}: official {m} figure", "Find the exact \"{m}\" count for {e} in {p}",
                     "Look up {m} recorded in {p} after {e}", "{e} {m} {p}", "show {m} from {e}",
                     "Which figure was given for {m} in {e}?", "what magnitude was {e}", "how strong were the winds of {e}"],
    "semantic":     ["Why was {e} so destructive?", "Explain what caused {t} during {e}.", "What made {t} so severe in {e}?",
                     "Describe {t} after {e}", "What factors contributed to {t} in {e}?", "Summarise the reasons for {t} in {p}",
                     "how did {t} affect people in {p}", "What lessons were learned from {t} in {e}?",
                     "What were the consequences of {t}?", "Discuss the impact of {t} on {p}"],
    "temporal":     ["How did the {m} of {e} evolve over the following weeks?", "{e} {m} timeline",
                     "What were the first reported {m} for {e}?", "How many {m} had been reported for {e} by {mo} {d}?",
                     "Show how estimates of {m} changed after {e}", "initial versus later {m} figures for {e}",
                     "how much did the {m} of {e} rise after the first days", "Was the {m} count for {e} revised later?",
                     "what was known about {m} in {e} as of {mo} {d}", "track the updates of {m} after {e}"],
    "relational":   ["Which organisations helped in {p} after {e}?", "Who coordinated relief in {p}?",
                     "What did {o} do in response to {e}?", "How was {o} involved in {e}?", "Which agency issued warnings for {e}?",
                     "Who deployed rescue teams to {p}?", "{o} and {e} response", "Where did {e} make landfall?",
                     "Which groups delivered aid to {p}?", "What is the link between {o} and the relief effort in {p}?"],
    "comparative":  ["{e} vs {e2} {m}", "Which caused more {m}: {e} or {e2}?", "Contrast {m} in {e} with {e2}",
                     "Were there more {m} in {p} than in {p2}?", "Rank {p} and {p2} by {m}", "Between {e} and {e2}, which was deadlier?",
                     "difference in {m} between {p} and {p2}", "{e} or {e2}: higher {m}?",
                     "How does {e} compare with {e2} in terms of {m}?", "Put {p} and {p2} side by side on {m}",
                     "Which place had the most {m} in {e}?", "Which region suffered the highest {m} from {e}?"],
}


def make_train(n_per=120, seed=7):
    rnd = random.Random(seed)
    data = []
    for lab, ts in TRAIN_TEMPLATES.items():
        seen, tries = set(), 0
        while len(seen) < n_per and tries < 20000:
            tries += 1
            e, e2 = rnd.sample(EVENTS, 2); p, p2 = rnd.sample(PLACES, 2)
            s = rnd.choice(ts).format(e=e, e2=e2, p=p, p2=p2, m=rnd.choice(METRICS), t=rnd.choice(TOPICS),
                                      o=rnd.choice(ORGS), mo=rnd.choice(MONTH), d=rnd.randint(1, 28))
            if rnd.random() < 0.3:
                s = s.lower()
            seen.add(s)
        data += [(s, lab) for s in seen]
    rnd.shuffle(data)
    return data


def char_ngram_sim(a, B, n=4):
    def ng(s):
        s = s.lower()
        return {s[i:i + n] for i in range(len(s) - n + 1)}
    A = ng(a)
    return max(len(A & ng(b)) / max(1, len(A | ng(b))) for b in B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--base", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", default=str(ROOT / "models/intent_minilm"))
    args = ap.parse_args()
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from crisislens.retrieval.engine import analyse, rule_intent

    data = make_train()
    X, y = [d[0] for d in data], [d[1] for d in data]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    evq = json.loads((ROOT / "eval/queries.json").read_text()) if (ROOT / "eval/queries.json").exists() else []
    Xev = [q["query"] for q in evq]
    yev = [q["intent"] for q in evq]
    overlap = set(x.lower() for x in X) & set(x.lower() for x in Xev)
    assert not overlap, f"train/eval leakage: {overlap}"
    sims = [char_ngram_sim(q, X) for q in Xev] if Xev else [0]
    res = {"n_train": len(Xtr), "n_test_in_dist": len(Xte), "n_eval_ood": len(Xev),
           "train_eval_exact_overlap": 0, "max_char4gram_jaccard_eval_vs_train": round(max(sims), 3),
           "mean_char4gram_jaccard_eval_vs_train": round(float(np.mean(sims)), 3)}

    def evaluate(name, pred_fn):
        r = {}
        for split, XX, yy in (("in_dist", Xte, yte), ("eval_ood", Xev, yev)):
            if not XX:
                continue
            t0 = time.perf_counter(); p = [pred_fn(x) for x in XX]; dt = (time.perf_counter() - t0) / len(XX) * 1000
            r[split] = {"accuracy": round(accuracy_score(yy, p), 4), "macro_f1": round(f1_score(yy, p, average="macro"), 4),
                        "ms_per_query": round(dt, 2)}
            if split == "eval_ood":
                r[split]["report"] = classification_report(yy, p, output_dict=True, zero_division=0)
        res[name] = r
        print(name, {k: (v["accuracy"], v["macro_f1"]) for k, v in r.items()})

    evaluate("rules", lambda q: rule_intent(analyse(q)))
    lr = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=2000, C=10))
    lr.fit(Xtr, ytr)
    evaluate("tfidf_logreg", lambda q: lr.predict([q])[0])

    # ---- transformer fine-tuning
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    ytr_i = torch.tensor([LABELS.index(l) for l in ytr])
    steps = args.epochs * ((len(Xtr) + 15) // 16)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, (steps - s) / steps))
    t0 = time.perf_counter()
    model.train()
    curve = []
    for ep in range(args.epochs):
        idx = np.random.permutation(len(Xtr)); tot = 0
        for b in range(0, len(idx), 16):
            bi = idx[b:b + 16]
            enc = tok([Xtr[i] for i in bi], padding=True, truncation=True, max_length=64, return_tensors="pt")
            out = model(**enc, labels=ytr_i[bi])
            out.loss.backward(); opt.step(); sched.step(); opt.zero_grad()
            tot += out.loss.item() * len(bi)
        curve.append(round(tot / len(Xtr), 4))
        print(f"epoch {ep+1} loss {curve[-1]}")
    res["transformer_train"] = {"base": args.base, "epochs": args.epochs, "loss_curve": curve,
                                "train_seconds": round(time.perf_counter() - t0, 1),
                                "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
    model.eval()

    @torch.no_grad()
    def pred(q):
        enc = tok(q, return_tensors="pt", truncation=True, max_length=64)
        return LABELS[int(model(**enc).logits.argmax())]
    evaluate("minilm_finetuned", pred)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out); tok.save_pretrained(args.out)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/intent.json").write_text(json.dumps(res, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
