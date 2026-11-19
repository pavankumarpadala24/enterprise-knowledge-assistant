import argparse
import json
from pathlib import Path

from agent import KnowledgeAgent
from config import settings
from index_store import HybridIndex
from reranker import Reranker


def is_relevant(chunk, item):
    if chunk.source != item["expected_source"]:
        return False
    keyword = item.get("expected_keyword")
    return keyword is None or keyword.lower() in chunk.text.lower()


def reciprocal_rank(retrieved, item):
    for rank, chunk in enumerate(retrieved, start=1):
        if is_relevant(chunk, item):
            return 1.0 / rank
    return 0.0


def hit(retrieved, item):
    return any(is_relevant(chunk, item) for chunk in retrieved)


def evaluate_retrieval(index, reranker, questions, top_k):
    strategies = {
        "dense": lambda query: [
            index.chunks[position] for position in index.dense_search(query, top_k)
        ],
        "hybrid": lambda query: index.hybrid_search(query, top_k),
        "hybrid_rerank": lambda query: reranker.rerank(
            query, index.hybrid_search(query, settings.fused_candidates), top_k
        ),
    }
    report = {}
    for name, retrieve in strategies.items():
        hits = 0
        reciprocal_total = 0.0
        for item in questions:
            retrieved = retrieve(item["question"])
            hits += int(hit(retrieved, item))
            reciprocal_total += reciprocal_rank(retrieved, item)
        report[name] = {
            f"hit_rate@{top_k}": round(hits / len(questions), 3),
            f"mrr@{top_k}": round(reciprocal_total / len(questions), 3),
        }
    return report


def evaluate_groundedness(agent, questions):
    grounded_count = 0
    for number, item in enumerate(questions, start=1):
        result = agent.ask(item["question"])
        grounded_count += int(result["grounded"])
        print(f"{number}/{len(questions)} grounded={result['grounded']}", flush=True)
    return round(grounded_count / len(questions), 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="data/eval/questions.json")
    parser.add_argument("--top-k", type=int, default=settings.rerank_top_k)
    parser.add_argument("--with-agent", action="store_true")
    arguments = parser.parse_args()

    questions = json.loads(Path(arguments.questions).read_text(encoding="utf-8"))
    index = HybridIndex.load(settings.index_dir)
    reranker = Reranker()
    report = evaluate_retrieval(index, reranker, questions, arguments.top_k)
    if arguments.with_agent:
        agent = KnowledgeAgent(index, reranker)
        report["groundedness_rate"] = evaluate_groundedness(agent, questions)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
