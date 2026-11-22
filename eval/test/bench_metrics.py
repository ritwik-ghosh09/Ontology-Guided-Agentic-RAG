"""GraphRAG-Bench-style LLM-judge metrics, re-implemented synchronously.

Adopted from https://github.com/GraphRAG-Bench/GraphRAG-Benchmark.git
(Evaluation/metrics/*.py) — mathematical logic only:

- evidence F1 / recall   (metrics/evidence_recall.py):  LLM classifies each
  gold evidence sentence as attributed (1) / not (0) to the retrieved
  context -> evidence_recall = mean(attributed); the F1 counterpart judges
  the pipeline's OWN retrieved evidence statements against the gold set
  -> precision, and F1 = 2PR/(P+R).
- answer correctness      (metrics/answer_accuracy.py): statement extraction
  from answer + ground truth, TP/FP/FN classification, F-beta (beta=1) —
  combined 0.75/0.25 with a semantic-similarity term (cosine, scaled to
  [0,1]).
- answer coverage        (metrics/coverage.py): reference facts extracted
  from the gold answer, each checked as covered (1/0) in the response.
- faithfulness           (metrics/faithfulness.py): answer decomposed into
  atomic statements, each judged 1/0 as supported by the retrieved context.
- context relevance      (metrics/context_relevance.py): 0/1/2 rating of the
  retrieved context's ability to answer the question, averaged over two
  independent ratings, scaled to [0,1].

All prompts follow the GraphRAG-Bench originals (trimmed to keep token
costs bounded); all calls go through the pipeline's own multi-provider
failover client (agents.llm), so any judge model on any provider works.
"""

from __future__ import annotations

import json
import math
import re
from typing import Optional

from pydantic import BaseModel, Field

from agents.llm import get_llm

# --------------------------------------------------------------------------- #
# Shared JSON handling
# --------------------------------------------------------------------------- #


def _extract_json(text: str):
    """Robust JSON extraction (GraphRAG-Bench JSONHandler logic)."""
    if not text:
        return None
    # strip <think> blocks (reasoning models wrap output)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # direct parse
    for candidate in (
        text,
        re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip(),
    ):
        try:
            return json.loads(candidate)
        except Exception:  # noqa: BLE001
            pass
    # first {...} or [...] block
    for op, cl in (("{", "}"), ("[", "]")):
        i, j = text.find(op), text.rfind(cl)
        if i != -1 and j > i:
            try:
                return json.loads(text[i : j + 1])
            except Exception:  # noqa: BLE001
                pass
    # last resort: Markdown bold leaked into the JSON (gpt-oss, 2026-10-19:
    # `**"reason**": ...`) — strip the markers and parse once more
    if "**" in text:
        return _extract_json(text.replace("**", ""))
    return None


class _LlmJudge:
    """Synchronous wrapper over the failover client for judge prompts."""

    def __init__(self, model: str, temperature: float = 0.0):
        self.llm = get_llm()
        self.model = model
        self.temperature = temperature

    def ask(self, prompt: str, timeout: float = 240.0) -> Optional[str]:
        # wall_budget >= timeout so a slow-but-alive judge lane (NIM
        # deepseek under load: 7-112 s measured) is never cut off early
        return self.llm.text(
            self.model, "You are a careful evaluator. Follow the output "
            "format requested in the prompt exactly.",
            prompt, temperature=self.temperature, timeout=timeout,
            wall_budget=max(150.0, timeout),
        )

    def ask_json(self, prompt: str, retries: int = 2, timeout: float = 240.0):
        for _ in range(retries + 1):
            raw = self.ask(prompt, timeout=timeout)
            if raw:
                parsed = _extract_json(raw)
                if parsed is not None:
                    return parsed
        return None


# --------------------------------------------------------------------------- #
# Metric 1 — evidence recall + precision + F1 (GraphRAG-Bench evidence_recall.py)
# --------------------------------------------------------------------------- #

EVIDENCE_ATTR_PROMPT = """### Task
You are given a list of evidences and a Context. For each evidence, determine whether it can be attributed to the Context.

Respond ONLY with a JSON object containing a "classifications" list. Each item should include:
- "statement": the exact evidence string
- "reason": a brief explanation (1 sentence)
- "attributed": 1 if the evidence can be attributed to the Context, otherwise 0

### Actual Input
Context: "{context}"

Evidence: {evidence}

Question: "{question}" (for reference only)

### Your Response:
"""


def compute_evidence_recall_precision_f1(
    judge: _LlmJudge,
    question: str,
    contexts: list[str],
    gold_evidence: list[str],
    retrieved_evidence: list[str],
) -> dict:
    """GraphRAG-Bench evidence metric as F1.

    recall    = share of GOLD evidence sentences attributable to the
                retrieved context (their evidence_recall, unchanged).
    precision = share of the pipeline's RETRIEVED evidence statements
                attributable to the GOLD evidence/context of truth
                (same classification logic, mirrored sides).
    F1        = harmonic mean.
    """
    ctx = "\n".join(contexts)[:20000]
    gold = [e for e in gold_evidence if e and e.strip()]
    retr = [e for e in retrieved_evidence if e and e.strip()]

    recall = None
    if ctx.strip() and gold:
        out = judge.ask_json(
            EVIDENCE_ATTR_PROMPT.format(
                context=ctx, evidence=json.dumps(gold, ensure_ascii=False),
                question=question,
            )
        )
        cls = _validate_classifications(out)
        if cls:
            recall = sum(c["attributed"] for c in cls) / len(cls)

    precision = None
    if retr:
        gold_ctx = "\n".join(gold)[:20000] if gold else ""
        if gold_ctx.strip():
            out = judge.ask_json(
                EVIDENCE_ATTR_PROMPT.format(
                    context=gold_ctx,
                    evidence=json.dumps(retr, ensure_ascii=False),
                    question=question,
                )
            )
            cls = _validate_classifications(out)
            if cls:
                precision = sum(c["attributed"] for c in cls) / len(cls)
        else:
            precision = 0.0

    if recall is None and precision is None:
        f1 = None
    elif recall is None:
        f1 = None
    elif precision is None:
        f1 = None
    elif recall + precision > 0:
        f1 = 2 * recall * precision / (recall + precision)
    else:
        f1 = 0.0
    return {
        "evidence_recall": recall, "evidence_precision": precision,
        "evidence_f1": f1,
    }


def _validate_classifications(parsed) -> list[dict]:
    if not parsed:
        return []
    if isinstance(parsed, dict):
        parsed = parsed.get("classifications", [parsed])
    if not isinstance(parsed, list):
        return []
    out = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        if "attributed" in item:
            try:
                out.append({
                    "statement": str(item.get("statement", "")),
                    "attributed": int(item["attributed"]) if
                    str(item["attributed"]).strip() in {"0", "1", "1.0", "0.0"}
                    else 1 if item["attributed"] else 0,
                })
            except Exception:  # noqa: BLE001
                continue
    return out


# --------------------------------------------------------------------------- #
# Metric 2 — answer correctness (answer_accuracy.py)
# --------------------------------------------------------------------------- #

STATEMENT_GENERATOR_PROMPT = """Given a question and an answer, analyze the complexity of each sentence in the answer. Break down each sentence into one or more fully understandable statements. Ensure that no pronouns are used in any statement. Format the outputs as JSON.

Example Input:
Question: Who was Albert Einstein and what is he best known for?
Answer: He was a German-born theoretical physicist, widely acknowledged to be one of the greatest and most influential physicists of all time. He was best known for developing the theory of relativity, he also made important contributions to the development of the theory of quantum mechanics.

Example Output:
["Albert Einstein was a German-born theoretical physicist.", "Albert Einstein is recognized as one of the greatest and most influential physicists of all time.","Albert Einstein was best known for developing the theory of relativity.","Albert Einstein also made important contributions to the development of the theory of quantum mechanics."]

Input Text:
Question: {question}
Answer: {answer}

Generated Statements:
"""

CORRECTNESS_PROMPT = """Given a ground truth and an answer statements, analyze each statement and classify them in one of the following categories: TP (true positive): statements that are present in answer that are also directly supported by the one or more statements in ground truth, FP (false positive): statements present in the answer but not directly supported by any statement in ground truth, FN (false negative): statements found in the ground truth but not present in answer. Each statement can only belong to one of the categories. Provide a reason for each classification.

Current Analysis:
Question: {question}
Answer Statements: {answer}
Ground Truth Statements: {ground_truth}

Respond ONLY with JSON: {{"TP": [{{"statement": "...", "reason": "..."}}], "FP": [...], "FN": [...]}}
"""


DYNAMIC_CAP_MIN_CHARS = 2500


def dynamic_answer_cap(answers: list[str]) -> Optional[int]:
    """Character limit for the generated answers a judge reads, set per answer
    list (one capture): the mean length of its non-empty answers, or no limit
    (None) when even the longest answer is below 2,500 chars. Pass the result
    as ``max_answer_chars`` / ``max_response_chars`` to the answer metrics."""
    lens = [len(a) for a in answers if (a or "").strip()]
    if not lens or max(lens) < DYNAMIC_CAP_MIN_CHARS:
        return None
    return round(sum(lens) / len(lens))


def _generate_statements(judge: _LlmJudge, question: str, answer: str,
                         max_answer_chars: Optional[int] = 3000) -> list[str]:
    if not (answer or "").strip():
        return []
    out = judge.ask_json(
        STATEMENT_GENERATOR_PROMPT.format(
            question=question[:500], answer=answer[:max_answer_chars]
        )
    )
    if isinstance(out, list):
        return [str(s).strip() for s in out if str(s).strip()]
    if isinstance(out, dict):
        for key in ("statements", "answers", "items", "list", "output", "result"):
            v = out.get(key)
            if isinstance(v, list):
                return [str(s).strip() for s in v if str(s).strip()]
    return []


_EMB = None


def semantic_similarity(a: str, b: str,
                        max_chars: Optional[int] = 3000) -> Optional[float]:
    """Cosine of jina-v3 ``text-matching`` embeddings (the pipeline's local
    model), clipped to [0, 1]: the semantic term of GraphRAG-Bench answer
    correctness. ``max_chars`` bounds each text (None: no limit). None when
    the embedder is unavailable."""
    global _EMB
    if not (a or "").strip() or not (b or "").strip():
        return 0.0
    try:
        if _EMB is None:
            from retrieval.embeddings import DenseEmbedder

            _EMB = DenseEmbedder()
        va, vb = _EMB._embed([a[:max_chars], b[:max_chars]], "text-matching")
        num = sum(x * y for x, y in zip(va, vb))
        den = math.sqrt(sum(x * x for x in va)) * math.sqrt(sum(y * y for y in vb))
        return max(0.0, min(1.0, num / den)) if den else 0.0
    except Exception:  # noqa: BLE001
        return None


def fbeta_score(tp: int, fp: int, fn: int, beta: float = 1.0) -> float:
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    return (1 + beta**2) * (precision * recall) / (
        (beta**2 * precision) + recall + 1e-10
    )


def compute_answer_correctness(
    judge: _LlmJudge,
    question: str,
    answer: str,
    ground_truth: str,
    semantic_sim: Optional[float] = None,
    weights=(0.75, 0.25),
    stats: Optional[dict] = None,
    max_answer_chars: Optional[int] = 3000,
) -> Optional[float]:
    """GraphRAG-Bench answer correctness: 0.75 * factuality F1 + 0.25 *
    semantic similarity (jina-v3 text-matching cosine of answer and ground
    truth). Without an embedder the score is the factuality F1 alone.

    ``stats`` (optional dict) receives the statement counts ``tp`` / ``fp`` /
    ``fn`` (None when the classification failed) and ``semantic_sim`` — the
    2Wiki Joint score builds the answer precision / recall from them.

    ``max_answer_chars`` bounds the generated answer the judge and the
    embedder read (None: no limit; see ``dynamic_answer_cap``)."""
    ans_stmts = _generate_statements(judge, question, answer,
                                     max_answer_chars=max_answer_chars)
    gt_stmts = _generate_statements(judge, question, ground_truth)
    counts = None
    if not ans_stmts and not gt_stmts:
        factuality = 1.0
        counts = (0, 0, 0)
    elif not gt_stmts:
        factuality = 0.0
        counts = (0, len(ans_stmts), 0)
    else:
        out = judge.ask_json(
            CORRECTNESS_PROMPT.format(
                question=question, answer=json.dumps(ans_stmts, ensure_ascii=False),
                ground_truth=json.dumps(gt_stmts, ensure_ascii=False),
            )
        )
        if isinstance(out, dict) and all(
            isinstance(out.get(k), list) for k in ("TP", "FP", "FN")
        ):
            counts = (len(out["TP"]), len(out["FP"]), len(out["FN"]))
            factuality = fbeta_score(*counts)
        else:
            factuality = 0.0
    if semantic_sim is None:
        semantic_sim = semantic_similarity(answer, ground_truth,
                                           max_chars=max_answer_chars)
    if stats is not None:
        stats.update(dict(zip(("tp", "fp", "fn"), counts or (None,) * 3)),
                     factuality=float(factuality), semantic_sim=semantic_sim)
    if semantic_sim is None:
        return float(factuality)
    return float(
        weights[0] * factuality + weights[1] * semantic_sim
    )


# --------------------------------------------------------------------------- #
# Metric 3 — answer coverage (coverage.py)
# --------------------------------------------------------------------------- #

FACT_EXTRACTION_PROMPT = """You are given a question and a reference answer. Break down the reference answer into a list of distinct factual statements (facts) that could be independently verified.
Output them as a JSON list of strings under the 'facts' field.

### Actual Input
Question: "{question}"
Reference Answer: "{reference}"

### Your Response:
"""

FACT_COVERAGE_PROMPT = """### Task
For each factual statement from the reference, determine if it's covered in the response.
Respond ONLY with a JSON object containing a "classifications" list. Each item has:
- "statement": the exact fact from reference
- "attributed": 1 if covered, 0 if not

### Actual Input
Question: "{question}"
Response: "{response}"
Reference Facts: {facts}

### Your Response:
"""


def compute_coverage(
    judge: _LlmJudge, question: str, reference: str, response: str,
    max_response_chars: Optional[int] = 3000,
) -> Optional[float]:
    """GraphRAG-Bench coverage: share of gold-answer facts covered by the response.

    ``max_response_chars`` bounds the response shown to the judge (None: no
    limit; see ``dynamic_answer_cap``)."""
    if not (reference or "").strip():
        return 1.0
    facts_out = judge.ask_json(
        FACT_EXTRACTION_PROMPT.format(
            question=question, reference=reference[:3000]
        )
    )
    facts = []
    if isinstance(facts_out, dict):
        facts = [str(f) for f in facts_out.get("facts", []) if str(f).strip()]
    elif isinstance(facts_out, list):
        facts = [str(f) for f in facts_out if str(f).strip()]
    if not facts:
        return None
    out = judge.ask_json(
        FACT_COVERAGE_PROMPT.format(
            question=question, response=(response or "")[:max_response_chars],
            facts=json.dumps(facts, ensure_ascii=False),
        )
    )
    cls = _validate_classifications(out)
    if not cls:
        return None
    return sum(c["attributed"] for c in cls) / len(cls)


# --------------------------------------------------------------------------- #
# Metric 4 — faithfulness (faithfulness.py)
# --------------------------------------------------------------------------- #

FAITHFULNESS_EVALUATION_PROMPT = """Your task is to judge the faithfulness of a series of statements based on a given context. For each statement you must return verdict as 1 if the statement can be directly inferred based on the context or 0 if the statement can not be directly inferred based on the context.

Respond ONLY with a JSON list. Each item: {{"statement": "...", "reason": "...", "verdict": 0 or 1}}

Current Analysis:
Context: {context}
Statements: {statements}
"""


def compute_faithfulness(
    judge: _LlmJudge, question: str, answer: str, contexts: list[str],
    max_answer_chars: Optional[int] = 3000, max_context_chars: int = 10000,
    max_statement_chars: int = 5000,
) -> Optional[float]:
    """GraphRAG-Bench faithfulness: share of answer statements supported by context.

    The ``max_*`` limits bound what the judge sees (defaults as before);
    ``max_answer_chars`` None reads the whole answer (see
    ``dynamic_answer_cap``)."""
    statements = _generate_statements(judge, question, answer,
                                      max_answer_chars=max_answer_chars)
    if not statements:
        return 1.0 if not (answer or "").strip() else None
    ctx = "\n".join(contexts)
    if not ctx.strip():
        return 0.0
    out = judge.ask_json(
        FAITHFULNESS_EVALUATION_PROMPT.format(
            context=ctx[:max_context_chars],
            statements=json.dumps(statements, ensure_ascii=False)[:max_statement_chars],
        )
    )
    if not isinstance(out, list):
        out = [out] if isinstance(out, dict) else []
    verdicts = []
    for item in out:
        if isinstance(item, dict) and "verdict" in item:
            v = item["verdict"]
            verdicts.append(1 if v in (1, "1", True, 1.0, "true", "True") else 0)
    if not verdicts:
        return None
    return sum(verdicts) / len(verdicts)


# --------------------------------------------------------------------------- #
# Metric 5 — context relevance (context_relevance.py)
# --------------------------------------------------------------------------- #

CONTEXT_RELEVANCE_PROMPT = """### Instructions
You are a world class expert designed to evaluate the relevance score of a Context in order to answer the Question.
Your task is to determine if the Context contains proper information to answer the Question.
Do not rely on your previous knowledge about the Question.
Use only what is written in the Context and in the Question.

Scoring rules:
0. If the context does not contain any relevant information to answer the question, score 0.
1. If the context partially contains relevant information to answer the question, score 1.
2. If the context fully contains relevant information to answer the question, score 2.

Output format:
You must output strictly in JSON format with a single key "score".
No explanation, no additional text.

Example:
Question: What is the capital of France?
Context: Paris is the capital of France.
Output:
{{ "score": 2 }}

Now evaluate the following:
Question: {question}
Context: {context}
"""


def compute_context_relevance(
    judge: _LlmJudge, question: str, contexts: list[str], n_ratings: int = 2
) -> Optional[float]:
    """GraphRAG-Bench context relevance: avg of two 0/1/2 ratings, scaled /2."""
    if not (question or "").strip():
        return 0.0
    ctx = "\n".join(contexts) if isinstance(contexts, list) else (contexts or "")
    if not ctx.strip() or ctx.strip() in question:
        return 0.0
    scores = []
    for _ in range(n_ratings):
        out = judge.ask_json(
            CONTEXT_RELEVANCE_PROMPT.format(
                question=question, context=ctx[:20000]
            )
        )
        v = None
        if isinstance(out, dict):
            v = out.get("score", out.get("rating"))
        elif isinstance(out, list) and out and isinstance(out[0], (int, float)):
            v = out[0]
        if v is None and isinstance(out, (int, float)):
            v = out
        try:
            v = float(v)
            if 0 <= v <= 2:
                scores.append(v / 2)
        except (TypeError, ValueError):
            continue
    if not scores:
        return None
    return sum(scores) / len(scores)
