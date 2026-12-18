"""
Evaluate the face-recognition pipeline on LFW.

    python -m scripts.evaluate --dataset "D:\\dwonload\\project\\lfw_funneled"
    python -m scripts.evaluate --pairs pairs.txt          # official LFW pairs file
    python -m scripts.evaluate --n-pairs 600 --max-ids 150   # quicker run

Experiments
-----------
1. Verification   - is a pair of photos the same person?
                    ROC curve, AUC, EER, accuracy, TAR@FAR, best threshold
2. Face quality   - does accuracy drop for low-quality faces?
                    accuracy per quality group + accuracy when the system
                    rejects the lowest-quality queries
3. Identification - search a probe photo in a gallery (the real use case)
                    Rank-1 / Rank-5 / CMC curve, and an ablation:
                    1 vs 2 enrolment photos, "max" vs "template" fusion

Outputs (in results/): metrics.json, results.md and PNG plots.
Embeddings are cached in results/embedding_cache.pkl, so re-runs are fast.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

import config  # noqa: E402

Embedding = Optional[Tuple[np.ndarray, float]]  # (embedding, quality) or None


# =================================================================== data
def scan_dataset(root: Path) -> Dict[str, List[str]]:
    people = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        imgs = sorted(str(f) for f in folder.iterdir()
                      if f.suffix.lower() in config.ALLOWED_EXTENSIONS)
        if imgs:
            people[folder.name] = imgs
    return people


def load_lfw_pairs(pairs_file: Path, root: Path) -> List[Tuple[str, str, int]]:
    """Parse the official LFW pairs.txt (3 fields = same, 4 fields = different)."""
    def img(name, idx):
        return str(root / name / f"{name}_{int(idx):04d}.jpg")

    pairs = []
    for line in pairs_file.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 3:
            pairs.append((img(parts[0], parts[1]), img(parts[0], parts[2]), 1))
        elif len(parts) == 4:
            pairs.append((img(parts[0], parts[1]), img(parts[2], parts[3]), 0))
    return pairs


def make_pairs(people: Dict[str, List[str]], n_pairs: int,
               seed: int = 42) -> List[Tuple[str, str, int]]:
    """Balanced random pairs (half same-person, half different-person)."""
    rng = random.Random(seed)
    multi = [n for n, imgs in people.items() if len(imgs) >= 2]
    names = list(people)
    pairs, seen = [], set()
    while sum(p[2] for p in pairs) < n_pairs // 2:
        n = rng.choice(multi)
        a, b = rng.sample(people[n], 2)
        if (a, b) not in seen and (b, a) not in seen:
            seen.add((a, b))
            pairs.append((a, b, 1))
    while len(pairs) < n_pairs:
        n1, n2 = rng.sample(names, 2)
        a, b = rng.choice(people[n1]), rng.choice(people[n2])
        if (a, b) not in seen:
            seen.add((a, b))
            pairs.append((a, b, 0))
    rng.shuffle(pairs)
    return pairs


# =================================================================== embeddings
class EmbeddingCache:
    def __init__(self, path: Path, embed_fn: Callable[[str], Embedding]):
        self.path, self.embed_fn = path, embed_fn
        self.data: Dict[str, Embedding] = {}
        if path.exists():
            with open(path, "rb") as f:
                self.data = pickle.load(f)

    def get(self, img: str) -> Embedding:
        if img not in self.data:
            self.data[img] = self.embed_fn(img)
        return self.data[img]

    def warm(self, imgs: Sequence[str], desc: str) -> None:
        from tqdm import tqdm
        todo = [i for i in dict.fromkeys(imgs) if i not in self.data]
        for i, img in enumerate(tqdm(todo, desc=desc)):
            self.get(img)
            if i % 200 == 199:
                self.save()
        self.save()

    def save(self) -> None:
        with open(self.path, "wb") as f:
            pickle.dump(self.data, f)


def insightface_embedder() -> Callable[[str], Embedding]:
    from core.face_engine import FaceEngineError, extract_face, get_model
    model = get_model()

    def embed(img: str) -> Embedding:
        try:
            face = extract_face(img, model=model)
            return face.embedding.astype(np.float32), float(face.quality.score)
        except (FaceEngineError, OSError):
            return None
    return embed


# =================================================================== metrics
def verification_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))

    # threshold that maximises accuracy
    candidates = np.unique(scores)
    accs = [((scores >= t) == labels).mean() for t in candidates]
    best = int(np.argmax(accs))

    def tar_at(far):
        ok = np.where(fpr <= far)[0]
        return float(tpr[ok[-1]]) if len(ok) else 0.0

    return {
        "num_pairs": int(len(labels)),
        "auc": float(roc_auc_score(labels, scores)),
        "eer": float((fpr[eer_idx] + fnr[eer_idx]) / 2),
        "eer_threshold": float(thr[eer_idx]),
        "accuracy": float(accs[best]),
        "best_threshold": float(candidates[best]),
        "tar_at_far_1e-2": tar_at(1e-2),
        "tar_at_far_1e-3": tar_at(1e-3),
        "_roc": (fpr, tpr),
    }


def quality_analysis(scores, labels, qualities, threshold, n_bins=3) -> dict:
    """Accuracy per quality group and with low-quality rejection."""
    pred = scores >= threshold
    correct = pred == labels
    edges = np.quantile(qualities, np.linspace(0, 1, n_bins + 1))
    groups = []
    names = ["Low", "Medium", "High"] if n_bins == 3 else [f"Q{i+1}" for i in range(n_bins)]
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (qualities >= lo) & ((qualities <= hi) if i == n_bins - 1 else (qualities < hi))
        if mask.any():
            groups.append({"group": names[i], "quality_range": [float(lo), float(hi)],
                           "pairs": int(mask.sum()),
                           "accuracy": float(correct[mask].mean())})

    order = np.argsort(qualities)  # lowest quality first
    rejection = []
    for frac in (0.0, 0.05, 0.10, 0.20, 0.30):
        keep = order[int(frac * len(order)):]
        rejection.append({"rejected_fraction": frac,
                          "accuracy": float(correct[keep].mean())})
    return {"groups": groups, "rejection": rejection}


def identification(people: Dict[str, List[str]], cache: EmbeddingCache,
                   enroll: int, strategy: str, ids: List[str],
                   probes_per_id: int, max_rank: int = 10) -> dict:
    """Gallery = first `enroll` photos of each identity, probes = later photos."""
    from core.face_engine import l2_normalize

    gallery_rows, gallery_ids, probes = [], [], []
    for gid, name in enumerate(ids):
        imgs = people[name]
        enrolled = [cache.get(p) for p in imgs[:enroll]]
        enrolled = [e[0] for e in enrolled if e is not None]
        if not enrolled:
            continue
        for e in enrolled:
            gallery_rows.append(e)
            gallery_ids.append(gid)
        for p in imgs[enroll: enroll + probes_per_id]:
            e = cache.get(p)
            if e is not None:
                probes.append((e[0], gid))

    if not probes:
        return {}
    G = l2_normalize(np.asarray(gallery_rows))
    gallery_ids = np.asarray(gallery_ids)
    n_ids = len(ids)
    templates = np.zeros((n_ids, G.shape[1]), np.float32)
    np.add.at(templates, gallery_ids, G)
    present = np.bincount(gallery_ids, minlength=n_ids) > 0
    templates = l2_normalize(templates)

    ranks = []
    for emb, true_id in probes:
        q = l2_normalize(emb)
        if strategy == "template":
            s = templates @ q
        else:
            s = np.full(n_ids, -np.inf, np.float32)
            np.maximum.at(s, gallery_ids, G @ q)
        s[~present] = -np.inf
        ranks.append(int((s > s[true_id]).sum()) + 1)
    ranks = np.asarray(ranks)
    cmc = [float((ranks <= r).mean()) for r in range(1, max_rank + 1)]
    return {"enroll_photos": enroll, "strategy": strategy,
            "gallery_identities": int(present.sum()), "num_probes": int(len(ranks)),
            "rank1": cmc[0], "rank5": cmc[min(4, max_rank - 1)], "cmc": cmc}


# =================================================================== plots
def make_plots(out: Path, ver: dict, scores, labels, qual: dict, cmc_runs: List[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr, tpr = ver["_roc"]
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot(fpr, tpr, lw=2, label=f"ArcFace (AUC = {ver['auc']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_xlabel("False Accept Rate (log scale)")
    ax.set_ylabel("True Accept Rate")
    ax.set_title("ROC curve - LFW verification")
    ax.legend(loc="lower right")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    bins = np.linspace(min(scores.min(), -0.2), 1, 60)
    ax.hist(scores[labels == 1], bins, alpha=.6, label="Same person")
    ax.hist(scores[labels == 0], bins, alpha=.6, label="Different person")
    ax.axvline(ver["best_threshold"], color="k", ls="--",
               label=f"Best threshold = {ver['best_threshold']:.3f}")
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Number of pairs")
    ax.set_title("Similarity score distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "score_distribution.png", dpi=150)
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    g = qual["groups"]
    a1.bar([x["group"] for x in g], [x["accuracy"] * 100 for x in g],
           color=["#d9534f", "#f0ad4e", "#5cb85c"][: len(g)])
    a1.set_ylim(min(x["accuracy"] * 100 for x in g) - 3, 100)
    a1.set_ylabel("Verification accuracy (%)")
    a1.set_title("Accuracy by face-quality group")
    r = qual["rejection"]
    a2.plot([x["rejected_fraction"] * 100 for x in r], [x["accuracy"] * 100 for x in r], "o-")
    a2.set_xlabel("Lowest-quality pairs rejected (%)")
    a2.set_ylabel("Accuracy on remaining (%)")
    a2.set_title("Quality-aware rejection")
    a2.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "quality_vs_accuracy.png", dpi=150)
    plt.close(fig)

    if cmc_runs:
        fig, ax = plt.subplots(figsize=(5, 4))
        for run in cmc_runs:
            ax.plot(range(1, len(run["cmc"]) + 1), np.array(run["cmc"]) * 100, "o-", ms=3,
                    label=f"{run['enroll_photos']} photo(s), {run['strategy']}")
        ax.set_xlabel("Rank")
        ax.set_ylabel("Identification rate (%)")
        ax.set_title("CMC curve - gallery search")
        ax.legend()
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(out / "cmc_curve.png", dpi=150)
        plt.close(fig)


def write_markdown(out: Path, m: dict) -> None:
    v, q = m["verification"], m["quality"]
    lines = ["# Evaluation results", "",
             f"Model: `{m['model']}` · Dataset: LFW · Pairs: {v['num_pairs']} "
             f"(skipped, no face: {m['skipped_pairs']})", "",
             "## Verification", "",
             "| Accuracy | AUC | EER | TAR@FAR=1% | TAR@FAR=0.1% | Best threshold |",
             "|---|---|---|---|---|---|",
             f"| {v['accuracy']*100:.2f}% | {v['auc']:.4f} | {v['eer']*100:.2f}% | "
             f"{v['tar_at_far_1e-2']*100:.2f}% | {v['tar_at_far_1e-3']*100:.2f}% | "
             f"{v['best_threshold']:.3f} |", "",
             "## Effect of face quality", "",
             "| Quality group | Pairs | Accuracy |", "|---|---|---|"]
    lines += [f"| {g['group']} | {g['pairs']} | {g['accuracy']*100:.2f}% |" for g in q["groups"]]
    lines += ["", "| Low-quality pairs rejected | Accuracy |", "|---|---|"]
    lines += [f"| {r['rejected_fraction']*100:.0f}% | {r['accuracy']*100:.2f}% |"
              for r in q["rejection"]]
    if m.get("identification_ablation"):
        lines += ["", "## Identification (gallery search)", "",
                  "| Enrolment photos | Fusion | Identities | Probes | Rank-1 | Rank-5 |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {r['enroll_photos']} | {r['strategy']} | {r['gallery_identities']} | "
                  f"{r['num_probes']} | {r['rank1']*100:.2f}% | {r['rank5']*100:.2f}% |"
                  for r in m["identification_ablation"]]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =================================================================== main
def run(people, pairs, cache, out: Path, max_ids: int, probes_per_id: int,
        seed: int = 42, model_name: str = config.MODEL_NAME) -> dict:
    # ---- 1. verification
    cache.warm([p for a, b, _ in pairs for p in (a, b)], "Embedding pair images")
    scores, labels, quals, skipped = [], [], [], 0
    for a, b, y in pairs:
        ea, eb = cache.get(a), cache.get(b)
        if ea is None or eb is None:
            skipped += 1
            continue
        scores.append(float(np.dot(ea[0], eb[0])))
        labels.append(y)
        quals.append(min(ea[1], eb[1]))
    scores, labels, quals = map(np.asarray, (scores, labels, quals))
    ver = verification_metrics(scores, labels)

    # ---- 2. quality
    qual = quality_analysis(scores, labels, quals, ver["best_threshold"])

    # ---- 3. identification ablation (identities with >= 3 photos, same probes)
    rng = random.Random(seed)
    eligible = [n for n, imgs in people.items() if len(imgs) >= 3]
    ids = sorted(rng.sample(eligible, min(max_ids, len(eligible))))
    needed = [p for n in ids for p in people[n][: 2 + probes_per_id]]
    cache.warm(needed, "Embedding gallery/probe images")
    ablation = []
    for enroll, strategy in ((1, "max"), (2, "max"), (2, "template")):
        # photos 1..enroll go to the gallery; probes are ALWAYS photos 3, 4, ...
        # so every setting is tested on exactly the same probe images
        split = {n: people[n][:enroll] + people[n][2: 2 + probes_per_id] for n in ids}
        res = identification(split, cache, enroll, strategy, ids, probes_per_id)
        if res:
            ablation.append(res)

    metrics = {"model": model_name, "skipped_pairs": skipped,
               "verification": {k: v for k, v in ver.items() if not k.startswith("_")},
               "quality": qual,
               "identification": ablation[-1] if ablation else {},
               "identification_ablation": ablation}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_markdown(out, metrics)
    make_plots(out, ver, scores, labels, qual, ablation)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate on LFW")
    ap.add_argument("--dataset", type=Path, default=config.DATASET_DIR)
    ap.add_argument("--pairs", type=Path, default=None, help="official LFW pairs.txt (optional)")
    ap.add_argument("--n-pairs", type=int, default=1000)
    ap.add_argument("--max-ids", type=int, default=300)
    ap.add_argument("--probes-per-id", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.dataset.is_dir():
        sys.exit(f"Dataset folder not found: {args.dataset}")
    out = config.RESULTS_DIR
    people = scan_dataset(args.dataset)
    pairs = (load_lfw_pairs(args.pairs, args.dataset) if args.pairs
             else make_pairs(people, args.n_pairs, args.seed))
    print(f"Identities: {len(people)} | pairs: {len(pairs)}")

    cache = EmbeddingCache(out / "embedding_cache.pkl", insightface_embedder())
    m = run(people, pairs, cache, out, args.max_ids, args.probes_per_id, args.seed)

    v = m["verification"]
    print(f"\nAccuracy {v['accuracy']*100:.2f}% | AUC {v['auc']:.4f} | "
          f"EER {v['eer']*100:.2f}% | best threshold {v['best_threshold']:.3f}")
    for r in m["identification_ablation"]:
        print(f"Enrol {r['enroll_photos']} ({r['strategy']}): "
              f"Rank-1 {r['rank1']*100:.2f}%  Rank-5 {r['rank5']*100:.2f}%")
    print(f"\nResults written to {out}")
    print(f"Tip: set MATCH_THRESHOLD in config.py to {v['best_threshold']:.3f}")


if __name__ == "__main__":
    main()
