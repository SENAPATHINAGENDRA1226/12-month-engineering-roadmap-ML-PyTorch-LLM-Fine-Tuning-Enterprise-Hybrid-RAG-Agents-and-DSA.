"""Starter answer-quality checks; provide an LLM and dataset to run evaluations."""

import json
import os
from pathlib import Path

import pytest
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase


@pytest.fixture(scope="module")
def golden_dataset():
    dataset_path = Path(__file__).with_name("golden_dataset.json")
    return json.loads(dataset_path.read_text(encoding="utf-8"))


@pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="Set OPENAI_API_KEY and connect generated agent outputs to run DeepEval.",
)
@pytest.mark.parametrize("case_index", [0, 1, 2])
def test_answer_quality(golden_dataset, case_index):
    sample = golden_dataset[case_index]
    test_case = LLMTestCase(
        input=sample["question"],
        actual_output="TODO: replace with the answer produced by the agent.",
        expected_output=sample["ground_truth"],
        retrieval_context=[],
    )
    metrics = [
        FaithfulnessMetric(threshold=0.7),
        AnswerRelevancyMetric(threshold=0.7),
    ]
    for metric in metrics:
        metric.measure(test_case)
        assert metric.score >= metric.threshold, (
            f"{metric.__class__.__name__} score {metric.score} "
            f"is below threshold {metric.threshold}"
        )
