"""Source and response checks. No model, network or index required."""
from collections import Counter
import re


def citation_indices(answer):
    return {int(x) for x in re.findall(r"\[(\d{1,6})\]", answer)}


def valid_citations(result):
    indices = citation_indices(result["answer"])
    citations = result.get("citations", [])
    return bool(indices) and 0 not in indices and indices == {c["index"] for c in citations}


def rate(count, total):
    return round(count / total, 4) if total else None


def summarize(pairs):
    counts = Counter()
    for item, response in pairs:
        counts["total"] += 1
        status = response["outcome"]
        counts[status] += 1
        if item.get("expect_abstention"):
            counts["negative_cases"] += 1
            counts["correct_abstentions"] += status == "abstained"
        else:
            counts["positive_cases"] += 1
            counts["positive_answered"] += status == "answered"
        if status == "answered":
            valid = valid_citations(response)
            counts["grounded"] += valid and response.get("grounded") is True
            counts["valid_references"] += valid
            if item.get("expected_source"):
                counts["source_cases"] += 1
                counts["source_match"] += valid and any(
                    c["source"] == item["expected_source"] for c in response["citations"])
        if item.get("answer_pattern"):
            counts["reference_cases"] += 1
            answer = re.sub(r"\[\d+\]", "", response["answer"])
            counts["reference_hits"] += status == "answered" and bool(
                re.search(item["answer_pattern"], answer, re.IGNORECASE))
    return {
        "total": counts["total"],
        "outcomes": {k: counts[k] for k in ("answered", "abstained", "blocked", "smalltalk")},
        "answer_rate_on_answerable": rate(counts["positive_answered"], counts["positive_cases"]),
        "grounded_among_answers": rate(counts["grounded"], counts["answered"]),
        "grounded_yield": rate(counts["grounded"], counts["total"]),
        "valid_citation_indices_among_answers": rate(counts["valid_references"], counts["answered"]),
        "expected_source_among_labeled_answers": rate(counts["source_match"], counts["source_cases"]),
        "reference_pattern_match": rate(counts["reference_hits"], counts["reference_cases"]),
        "abstention_on_unanswerable": rate(counts["correct_abstentions"], counts["negative_cases"]),
    }
