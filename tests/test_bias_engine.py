import pytest
from llm_judge.models import TestCase, PointwiseVerdict, JudgingMode
from llm_judge.providers import MockLLMProvider
from llm_judge.evaluator import LLMEvaluator
from llm_judge.bias_engine import BiasMitigationEngine


@pytest.fixture
def bias_setup(tmp_path):
    # Provider with simulated position bias enabled
    biased_provider = MockLLMProvider(simulate_position_bias=True, simulate_length_bias=True)
    evaluator = LLMEvaluator(judge_provider=biased_provider, log_dir=str(tmp_path / "logs"))
    engine = BiasMitigationEngine(judge_provider=biased_provider, evaluator=evaluator)
    return engine, evaluator


def test_position_bias_detection(bias_setup):
    engine, evaluator = bias_setup
    test_cases = [
        TestCase(
            id="p-1",
            input="Compare A and B",
            model_output="Option 1 text",
            model_output_b="Option 2 text"
        )
    ]
    flip_rate, details = engine.run_position_bias_check(test_cases)
    assert flip_rate >= 0.0
    assert len(details) == 1
    assert details[0]["flip_detected"] is True  # Flipped because position bias always favors first option!


def test_score_clustering_entropy(bias_setup):
    engine, _ = bias_setup
    scores = [1.0, 2.0, 3.0, 4.0, 5.0]
    res = engine.calculate_score_clustering(scores)
    assert res["entropy"] > 0.0
    assert res["std_dev"] > 0.0
