import pytest
import os
import json
from llm_judge.models import TestCase, TestSuite, JudgingMode
from llm_judge.providers import MockLLMProvider
from llm_judge.evaluator import LLMEvaluator


@pytest.fixture
def mock_evaluator(tmp_path):
    provider = MockLLMProvider()
    return LLMEvaluator(judge_provider=provider, log_dir=str(tmp_path / "logs"))


def test_pointwise_evaluation(mock_evaluator):
    tc = TestCase(
        id="test-1",
        input="Explain gravity",
        model_output="Gravity is a fundamental force that attracts objects with mass toward each other."
    )
    verdict = mock_evaluator.evaluate_pointwise(tc, mode=JudgingMode.POINTWISE)
    assert verdict.test_case_id == "test-1"
    assert verdict.overall_score >= 1.0 and verdict.overall_score <= 5.0
    assert len(verdict.per_criterion_scores) > 0
    assert verdict.passed is True


def test_pairwise_evaluation(mock_evaluator):
    tc = TestCase(
        id="test-2",
        input="Write code for fibonacci",
        model_output="def fib(n): return n if n <= 1 else fib(n-1) + fib(n-2)",
        model_output_b="def fib(n): pass"
    )
    verdict = mock_evaluator.evaluate_pairwise(tc, check_position_bias=True)
    assert verdict.winner in ["Model A", "Model B", "Tie"]
    assert isinstance(verdict.position_flip_detected, bool)


def test_robust_json_parsing_variations(mock_evaluator):
    # Test valid JSON
    res1 = mock_evaluator.robust_json_parse('{"overall_score": 4.5}')
    assert res1["overall_score"] == 4.5

    # Test markdown code block JSON
    res2 = mock_evaluator.robust_json_parse('Here is the output:\n```json\n{"overall_score": 5.0}\n```')
    assert res2["overall_score"] == 5.0

    # Test JSON with trailing commas (repaired)
    res3 = mock_evaluator.robust_json_parse('{"overall_score": 3.0,}')
    assert res3["overall_score"] == 3.0

    # Test complete invalid garbage string fallback
    res4 = mock_evaluator.robust_json_parse('Not JSON at all!')
    assert "overall_score" in res4
    assert res4["passed"] is False
