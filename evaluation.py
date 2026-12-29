"""Evaluate the same answer and evidence using independent metric implementations."""
import asyncio
import os
from math import isfinite

from rag import CASES, DOCUMENTS, answer

# Fixed metric names avoid high-cardinality Prometheus labels.
METRICS = {
    "deepeval": ("answer_relevancy", "faithfulness", "context_precision", "context_recall"),
    "ragas": ("faithfulness", "context_precision", "context_recall"),
}


def deepeval_scores(question, result, reference):
    from deepeval.metrics import (AnswerRelevancyMetric, FaithfulnessMetric,
                                 ContextualPrecisionMetric, ContextualRecallMetric)
    from deepeval.test_case import LLMTestCase
    model = os.environ["JUDGE_MODEL"]
    case = LLMTestCase(input=question, actual_output=result.text,
                       expected_output=reference, retrieval_context=result.contexts)
    types = (AnswerRelevancyMetric, FaithfulnessMetric, ContextualPrecisionMetric, ContextualRecallMetric)
    scores = {}
    for name, cls in zip(METRICS["deepeval"], types):
        metric = cls(model=model, async_mode=False)
        metric.measure(case)
        scores[name] = float(metric.score)
    return scores


async def _ragas_scores(question, result, reference):
    from langchain_openai import ChatOpenAI
    from ragas import SingleTurnSample
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall
    judge = LangchainLLMWrapper(ChatOpenAI(model=os.environ["JUDGE_MODEL"],
                                           temperature=0, timeout=30, max_retries=0))
    sample = SingleTurnSample(user_input=question, response=result.text,
                              retrieved_contexts=result.contexts, reference=reference)
    types = (Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall)
    scores = {}
    for name, cls in zip(METRICS["ragas"], types):
        scores[name] = float(await cls(llm=judge).single_turn_ascore(sample, timeout=90))
    return scores


def ragas_scores(question, result, reference):
    return asyncio.run(_ragas_scores(question, result, reference))


def evaluate_suite(observe, *, generate=False):
    """Run only the fixed synthetic cases; publish real scores, never placeholders."""
    report = []
    for question, target in CASES:
        result = answer(question, generate=generate)
        reference = DOCUMENTS[target]
        for framework, evaluator in (("deepeval", deepeval_scores), ("ragas", ragas_scores)):
            try:
                scores = evaluator(question, result, reference)
                if set(scores) != set(METRICS[framework]):
                    raise ValueError("Unexpected metric set")
                if not all(isfinite(v) and 0 <= v <= 1 for v in scores.values()):
                    raise ValueError("Invalid judge scores")
                for metric, score in scores.items():
                    observe(framework, metric, score)
                report.append({"framework": framework, "case": target, "scores": scores})
            except Exception as exc:
                # No prompt text or provider exception body in the response.
                report.append({"framework": framework, "case": target,
                               "error": type(exc).__name__})
    return report
