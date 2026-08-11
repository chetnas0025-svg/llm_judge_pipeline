import pytest
from llm_judge.models import TestCase
from llm_judge.providers import MockLLMProvider
from llm_judge.evaluator import LLMEvaluator
from llm_judge.validator import JudgeValidator


@pytest.fixture
def validator_setup(tmp_path):
    provider = MockLLMProvider()
    evaluator = LLMEvaluator(judge_provider=provider, log_dir=str(tmp_path / "logs"))
    validator = JudgeValidator(evaluator)
    return validator


def test_human_gold_validation(validator_setup):
    gold_cases = [
        TestCase(id="g1", input="2+2?", model_output="4", human_gold_score=5.0),
        TestCase(id="g2", input="Capital of France?", model_output="Paris", human_gold_score=5.0),
        TestCase(id="g3", input="Capital of France?", model_output="Tokyo", human_gold_score=1.0)
    ]
    metrics = validator_setup.validate_against_human_gold(gold_cases)
    assert metrics.total_test_cases == 3
    assert metrics.percent_agreement >= 0.0
    assert metrics.cohen_kappa >= -1.0 and metrics.cohen_kappa <= 1.0


def test_test_retest_consistency(validator_setup):
    cases = [TestCase(id="c1", input="Hello", model_output="Hi there!")]
    consistency = validator_setup.measure_test_retest_consistency(cases, passes=2)
    assert consistency == 1.0  # Mock provider is 100% deterministic
