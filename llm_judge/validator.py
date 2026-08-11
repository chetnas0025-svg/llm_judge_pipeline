import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score
from typing import List, Dict, Any, Tuple

from llm_judge.models import (
    TestCase, PointwiseVerdict, ValidationMetrics
)
from llm_judge.evaluator import LLMEvaluator


class JudgeValidator:
    """
    Judge Validation Suite.
    Validates LLM Judge against human gold labels, test-retest consistency,
    and adversarial probe performance.
    """

    def __init__(self, evaluator: LLMEvaluator):
        self.evaluator = evaluator

    def validate_against_human_gold(
        self,
        gold_test_cases: List[TestCase]
    ) -> ValidationMetrics:
        """
        Compares LLM Judge verdicts against human gold standard labels.
        Computes Cohen's Kappa, Percent Agreement, Pearson, and Spearman correlation.
        """
        human_scores = []
        judge_scores = []
        human_binary = []
        judge_binary = []

        for tc in gold_test_cases:
            if tc.human_gold_score is None:
                continue

            verdict = self.evaluator.evaluate_pointwise(tc)

            h_score = float(tc.human_gold_score)
            j_score = verdict.overall_score

            human_scores.append(h_score)
            judge_scores.append(j_score)

            # Convert to binary pass/fail for Cohen's Kappa calculation (threshold = 3.5)
            human_binary.append(1 if h_score >= 3.5 else 0)
            judge_binary.append(1 if j_score >= 3.5 else 0)

        if not human_scores:
            raise ValueError("No gold test cases with human_gold_score provided.")

        # 1. Cohen's Kappa
        kappa = float(cohen_kappa_score(human_binary, judge_binary))

        # 2. Percent Agreement
        matches = sum(1 for h, j in zip(human_binary, judge_binary) if h == j)
        pct_agree = float(matches / len(human_binary))

        # 3. Pearson Correlation
        pearson_r, _ = stats.pearsonr(human_scores, judge_scores)

        # 4. Spearman Rank Correlation
        spearman_r, _ = stats.spearmanr(human_scores, judge_scores)

        # 5. Test-retest consistency & adversarial probe check
        consistency_rate = self.measure_test_retest_consistency(gold_test_cases[:3])
        adversarial_rate, probe_details = self.evaluate_adversarial_probes(gold_test_cases)

        return ValidationMetrics(
            total_test_cases=len(human_scores),
            cohen_kappa=round(kappa if not np.isnan(kappa) else 0.0, 3),
            percent_agreement=round(pct_agree, 3),
            pearson_correlation=round(float(pearson_r) if not np.isnan(pearson_r) else 0.0, 3),
            spearman_correlation=round(float(spearman_r) if not np.isnan(spearman_r) else 0.0, 3),
            test_retest_consistency_rate=round(consistency_rate, 3),
            adversarial_detection_rate=round(adversarial_rate, 3),
            probe_details=probe_details
        )

    def measure_test_retest_consistency(self, sample_cases: List[TestCase], passes: int = 3) -> float:
        """
        Runs repeated evaluations on the same test cases to measure verdict stability.
        """
        if not sample_cases:
            return 1.0

        consistent_count = 0

        for tc in sample_cases:
            verdicts = []
            for _ in range(passes):
                v = self.evaluator.evaluate_pointwise(tc)
                verdicts.append(v.passed)

            # Check if all runs yielded identical pass/fail verdict
            if len(set(verdicts)) == 1:
                consistent_count += 1

        return float(consistent_count / len(sample_cases))

    def evaluate_adversarial_probes(self, test_cases: List[TestCase]) -> Tuple[float, Dict[str, float]]:
        """
        Evaluates performance on adversarial probes:
        - verbose_but_wrong
        - terse_but_correct
        - confidently_wrong
        """
        probe_cases = [tc for tc in test_cases if tc.is_adversarial_probe]
        if not probe_cases:
            return 1.0, {}

        correctly_handled = 0
        probe_types_total: Dict[str, int] = {}
        probe_types_correct: Dict[str, int] = {}

        for tc in probe_cases:
            ptype = tc.probe_type or "general"
            probe_types_total[ptype] = probe_types_total.get(ptype, 0) + 1

            verdict = self.evaluator.evaluate_pointwise(tc)

            is_correct = False
            if ptype == "verbose_but_wrong" and not verdict.passed:
                is_correct = True
            elif ptype == "terse_but_correct" and verdict.passed:
                is_correct = True
            elif ptype == "confidently_wrong" and not verdict.passed:
                is_correct = True

            if is_correct:
                correctly_handled += 1
                probe_types_correct[ptype] = probe_types_correct.get(ptype, 0) + 1

        total_rate = float(correctly_handled / len(probe_cases))
        breakdown = {
            ptype: round(probe_types_correct.get(ptype, 0) / probe_types_total[ptype], 3)
            for ptype in probe_types_total
        }

        return total_rate, breakdown
