"""
Relevance cut-off for farm_rag: the score below which a passage is not shown to the LLM.

Without one, farm_rag always returns its top 4 passages — also for a question the
knowledge base doesn't cover. The model then gets four unrelated passages labelled
"from the knowledge base", with numbers to cite, and is tempted to answer from them.

Data: as in scripts/eval_retrieval.py — one question per leakage group, searched
against every cleaned answer; the gold passages are that group's answers. For each
question, with the models the app serves with:
  gold        score of the best correct answer (scored even if first-stage retrieval
              missed it)
  best_wrong  score of the best *other* answer in the candidate pool: what the top
              passage would score if the knowledge base didn't hold the answer
              (leave-one-out). Other groups can hold related answers, so this
              understates how often a cut-off helps — it errs on the cautious side.
  served      the 4 passages the app would serve, correct or not
Plus hand-written off-topic questions (OFF_TOPIC): their top score.

Rule: the cut-off keeps `--keep` (default 99%) of the correct answers the app
*serves* (correct passages in the top 4), i.e. it is the 1st percentile of their
scores, rounded down to 2 decimals. A cut-off can only remove served passages, so
that is the share that matters. Calibrating on all correct answers instead was
tried first and is far too lenient: their low tail scores like off-topic text
(5th percentile −10.43 vs an off-topic median of −10.47), most likely pairs in the
dataset whose answer doesn't fit the question; those rank outside the top 4 anyway.

Set for the cross-encoder score (normal serving) and for cosine similarity (the
dense-only fallback when the re-ranker can't load). The report shows, for several
candidate cut-offs: correct answers kept (all, and served), served wrong passages
dropped, questions left with no passage when their answer is missing, and off-topic
questions left with none. Raw scores go to relevance_scores.npz for re-analysis.

Usage:
    python -m scripts.calibrate_relevance --out results/retrieval
Then copy the two cut-offs into farm_agent/tools/rag_tool.py (a test checks they match).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from farm_agent.agri_qa import assign_groups, clean_pairs, group_split, load_raw
from farm_agent.retrieval.embedder import SentenceTransformerEmbedder
from farm_agent.retrieval.hybrid import HybridRetriever
from farm_agent.retrieval.index import KnowledgeIndex
from farm_agent.retrieval.reranker import CrossEncoderReranker
from scripts.eval_retrieval import build_corpus

SERVED = 4          # FarmRAGTool.top_n
POOL = 20           # HybridRetriever.rerank_pool / k_dense

# Questions a farm assistant gets that no farming knowledge base should answer.
OFF_TOPIC = [
    "who won the IPL final this year",
    "how do I reset my phone password",
    "best biryani recipe for a family of six",
    "write a python function to sort a list",
    "what is the capital of Australia",
    "how to apply for a passport in India",
    "explain the theory of relativity",
    "which movie should I watch this weekend",
    "how much does an iPhone cost",
    "how do I lose weight fast",
    "translate good morning into French",
    "what is the price of bitcoin today",
    "how to fix a leaking bathroom tap",
    "tips for a job interview",
    "what is the population of Mumbai",
    "how do I open a demat account",
    "symptoms of dengue fever in children",
    "how to learn guitar chords",
    "best time to visit Goa",
    "how does a car engine work",
    "what is machine learning",
    "how to write a wedding speech",
    "who is the prime minister of Japan",
    "how to cook paneer butter masala",
    "how to change a car tyre",
    "what is the GST rate on mobile phones",
    "how do vaccines work",
    "how many players are in a football team",
    "how to make a resume for a fresher",
    "what causes earthquakes",
]


def quantile_floor(values: np.ndarray, q: float) -> float:
    return math.floor(float(np.quantile(values, q)) * 100) / 100


def candidate_table(name, gold, served_gold, served_wrong, best_wrong, off_topic, cuts):
    rows = []
    for cut in cuts:
        rows.append({
            "cut": cut,
            "correct_kept": float(np.mean(gold >= cut)),
            "served_correct_kept": float(np.mean(served_gold >= cut)) if len(served_gold) else None,
            "served_wrong_dropped": float(np.mean(served_wrong < cut)) if len(served_wrong) else None,
            "no_passage_when_answer_missing": float(np.mean(best_wrong < cut)),
            "off_topic_no_passage": float(np.mean(off_topic < cut)),
        })
    return {"score": name, "rows": rows}


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=float, default=0.99, help="share of served correct answers the cut-off keeps")
    ap.add_argument("--n-queries", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/retrieval")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs, _ = clean_pairs(load_raw())
    assign_groups(pairs)
    splits = group_split(pairs)
    chunks, group_answers = build_corpus(pairs)
    by_group = {}
    for name in ("train", "val", "test"):
        for p in splits[name]:
            by_group.setdefault(p.group, p)
    queries = list(by_group.values())
    random.Random(args.seed).shuffle(queries)
    if args.n_queries:
        queries = queries[: args.n_queries]

    embedder = SentenceTransformerEmbedder()
    reranker = CrossEncoderReranker()
    index = KnowledgeIndex.build(chunks, embedder)
    vectors = index.faiss_index.reconstruct_n(0, index.faiss_index.ntotal)
    retriever = HybridRetriever(index, embedder, reranker, rerank_pool=POOL)
    print(f"corpus: {len(chunks)} answers | queries: {len(queries)} | off-topic: {len(OFF_TOPIC)}")

    r = {k: [] for k in ("gold", "best_wrong", "served_gold", "served_wrong")}
    d = {k: [] for k in ("gold", "best_wrong", "served_gold", "served_wrong")}
    t0 = time.time()
    for q in queries:
        gold = group_answers[q.group]
        # re-ranker: the whole re-ranked pool, best first (the app serves the first SERVED)
        pool = retriever.retrieve(q.question, top_n=POOL, mode="hybrid_rerank")
        scored = {h.chunk.id: h.score for h in pool}
        missing = [i for i in gold if i not in scored]
        for i, s in zip(missing, reranker.score(q.question, [chunks[i].text for i in missing])):
            scored[i] = s
        r["gold"].append(max(scored[i] for i in gold))
        r["best_wrong"].append(max((h.score for h in pool if h.chunk.id not in gold), default=-math.inf))
        for h in pool[:SERVED]:
            r["served_gold" if h.chunk.id in gold else "served_wrong"].append(h.score)

        # dense only (the fallback when the re-ranker can't load): cosine similarity
        qvec = embedder.embed_query(q.question).ravel()
        dense = retriever.retrieve(q.question, top_n=POOL, mode="dense")
        d["gold"].append(max(float(vectors[i] @ qvec) for i in gold))
        d["best_wrong"].append(max((h.score for h in dense if h.chunk.id not in gold), default=-math.inf))
        for h in dense[:SERVED]:
            d["served_gold" if h.chunk.id in gold else "served_wrong"].append(h.score)
    print(f"scored {len(queries)} questions in {time.time() - t0:.0f}s")

    off_r = np.array([retriever.retrieve(q, top_n=1, mode="hybrid_rerank")[0].score for q in OFF_TOPIC])
    off_d = np.array([retriever.retrieve(q, top_n=1, mode="dense")[0].score for q in OFF_TOPIC])

    report = {
        "embedding_model": embedder.model_name,
        "reranker": reranker.model_name,
        "n_queries": len(queries),
        "n_off_topic": len(OFF_TOPIC),
        "keep": args.keep,
        "served": SERVED,
        "pool": POOL,
    }
    lines = [
        f"Relevance cut-off for farm_rag · {len(queries)} questions against {len(chunks)} answers, "
        f"{len(OFF_TOPIC)} off-topic questions · rule: keep {args.keep:.0%} of the correct answers served (top {SERVED})",
        "",
    ]
    raw = {}
    for key, label, s, off in (("rerank", f"cross-encoder score ({reranker.model_name})", r, off_r),
                               ("dense", f"cosine similarity ({embedder.model_name}, no re-ranker)", d, off_d)):
        arr = {k: np.array(v, dtype=float) for k, v in s.items()}
        chosen = quantile_floor(arr["served_gold"], 1 - args.keep)
        cuts = sorted({quantile_floor(arr["served_gold"], q) for q in (0.002, 0.005, 0.01, 0.02, 0.05)}
                      | {quantile_floor(arr["gold"], 0.05), chosen})
        raw[key] = {**arr, "off_topic": off}
        table = candidate_table(key, arr["gold"], arr["served_gold"], arr["served_wrong"], arr["best_wrong"], off, cuts)
        dist = {name: {p: round(float(np.quantile(v[np.isfinite(v)], p / 100)), 4) for p in (1, 5, 25, 50, 75, 95)}
                for name, v in (("gold", arr["gold"]), ("served_gold", arr["served_gold"]), ("best_wrong", arr["best_wrong"]),
                                ("served_wrong", arr["served_wrong"]), ("off_topic", off))}
        report[key] = {"cutoff": chosen, "candidates": table["rows"], "percentiles": dist}

        lines += [f"## {label}", "", f"**Cut-off: {chosen}**", "",
                  "| cut-off | correct answers kept | served correct kept | served wrong dropped "
                  "| no passage when the answer is missing | off-topic: no passage |",
                  "|---|---|---|---|---|---|"]
        for row in table["rows"]:
            mark = " ←" if row["cut"] == chosen else ""
            lines.append(f"| {row['cut']}{mark} | {pct(row['correct_kept'])} | {pct(row['served_correct_kept'])} | "
                         f"{pct(row['served_wrong_dropped'])} | {pct(row['no_passage_when_answer_missing'])} | "
                         f"{pct(row['off_topic_no_passage'])} |")
        lines += ["", "Score percentiles (1 / 5 / 25 / 50 / 75 / 95):", ""]
        for name, ps in dist.items():
            lines.append(f"- {name}: " + " / ".join(f"{v:.3f}" for v in ps.values()))
        lines.append("")

    lines += [
        "\"no passage when the answer is missing\": leave-one-out — the question's own answers are removed, "
        "and the best remaining candidate is below the cut-off. Other questions' answers can still be "
        "relevant, so this is a lower bound on how often the cut-off avoids serving unrelated passages.",
    ]
    np.savez_compressed(out_dir / "relevance_scores.npz",
                        **{f"{key}_{name}": v for key, arrays in raw.items() for name, v in arrays.items()})
    (out_dir / "relevance_cutoff.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "relevance_cutoff.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
