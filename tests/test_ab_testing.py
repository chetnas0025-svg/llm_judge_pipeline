import pytest
from llm_judge.models import TestCase, TestSuite
from llm_judge.providers import MockLLMProvider
from llm_judge.evaluator import LLMEvaluator
from llm_judge.ab_testing import ABTestingEngine


def test_ab_comparison(tmp_path):
    provider = MockLLMProvider()
    evaluator = LLMEvaluator(judge_provider=provider, log_dir=str(tmp_path / "logs"))
    ab_engine = ABTestingEngine(evaluator)

    suite = TestSuite(
        suite_id="ab-suite",
        name="A/B Test Suite",
        test_cases=[
            TestCase(id="ab-1", input="Task 1", model_output="Good answer A", model_output_b="Bad answer B"),
            TestCase(id="ab-2", input="Task 2", model_output="Good answer A", model_output_b="Bad answer B")
        ]
    )

    report = ab_engine.compare_configurations(suite, "Prompt v1", "Prompt v2")
    assert report.total_pairs == 2
    assert report.win_rate_a >= 0.0
    assert report.declared_winner != ""
    assert report.recommendation != ""
