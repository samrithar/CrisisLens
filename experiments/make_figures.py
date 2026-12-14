"""Figures for the report from results/*.json (skips any result file that is missing)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
R, F = ROOT / "results", ROOT / "results/figures"
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C = ["#2a6f97", "#61a5c2", "#a9d6e5", "#e07a5f", "#81b29a", "#f2cc8f"]


def load(n):
    p = R / n
    return json.loads(p.read_text()) if p.exists() else None


m = load("eval_main.json")
if m:
    k = max(m["retrieval"], key=int)
    tab = m["retrieval"][k]
    names = list(tab)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.bar(names, [tab[s][f"recall@{k}"] for s in names], color=C[0])
    ax.set_ylabel(f"Recall@{k}"); ax.set_ylim(0, 1); ax.set_title("Retrieval strategies")
    fig.tight_layout(); fig.savefig(F / "retrieval.png", dpi=160)
    a = m["answers"]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(list(a)[::-1], [a[s]["accuracy"] for s in list(a)[::-1]], color=[C[3] if s == "naive_rag" else C[0] if s == "full" else C[1] for s in list(a)[::-1]])
    ax.set_xlim(0, 1); ax.set_xlabel("Answer accuracy (all 50+ queries)"); ax.set_title("Baseline, full system and ablations")
    fig.tight_layout(); fig.savefig(F / "ablation.png", dpi=160)
for name, x, ys, title in (("resources_chunk_size.json", "chunk_words", ["accuracy", "recall@5_adaptive"], "Chunk size"),
                           ("resources_depth.json", "k", ["accuracy", "attribution"], "Retrieval depth k")):
    d = load(name)
    if d:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        for i, y in enumerate(ys):
            ax.plot([r[x] for r in d], [r[y] for r in d], marker="o", color=C[i], label=y)
        ax2 = ax.twinx(); ax2.plot([r[x] for r in d], [r["ms_median"] for r in d], "--", color=C[3], label="median ms")
        ax2.set_ylabel("latency (ms)"); ax.set_xlabel(x); ax.set_ylim(0, 1); ax.set_title(title); ax.legend(loc="lower left", fontsize=8)
        fig.tight_layout(); fig.savefig(F / name.replace(".json", ".png"), dpi=160)
v = load("verifier.json")
if v:
    systems = [s for s in v if isinstance(v[s], dict) and "accuracy_by_type" in v[s]]
    types = list(v[systems[0]]["accuracy_by_type"])
    fig, ax = plt.subplots(figsize=(7, 3))
    w = 0.8 / len(systems)
    for i, s in enumerate(systems):
        ax.bar([j + i * w for j in range(len(types))], [v[s]["accuracy_by_type"][t] for t in types], w, label=s, color=C[i])
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(types))]); ax.set_xticklabels(types); ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuracy"); ax.set_title("Verifier accuracy by perturbation type"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(F / "verifier.png", dpi=160)
print("figures ->", F, [p.name for p in F.iterdir()])
