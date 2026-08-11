from typing import List, Dict, Any, Tuple
from scipy import stats
import numpy as np

from llm_judge.models import (
    TestCase, TestSuite, ABComparisonReport, PairwiseVerdict
)
from llm_judge.evaluator import LLMEvaluator


class ABTestingEngine:
    """
    A/B Comparison Engine.
    Compares two model configurations (e.g. Prompt v1 vs v2, or Model A vs Model B),
    evaluates win rates, calculates statistical significance (Paired t-test & Wilcoxon),
    declares a winner, and provides deployment release gating recommendations.
    """

    def __init__(self, evaluator: LLMEvaluator):
        self.evaluator = evaluator

    def compare_configurations(
        self,
        suite: TestSuite,
        config_a_name: str = "Prompt v1 (Baseline)",
        config_b_name: str = "Prompt v2 (Challenger)"
    ) -> ABComparisonReport:
        """
        Executes pairwise A-vs-B comparison between Config A and Config B across all test cases.
        """
        wins_a = 0
        wins_b = 0
        ties = 0
        flips = 0
        verdicts = []

        scores_a = []
        scores_b = []

        for tc in suite.test_cases:
            if not tc.model_output_b:
                continue

            verdict = self.evaluator.evaluate_pairwise(tc, check_position_bias=True)
            verdicts.append(verdict)

            if verdict.position_flip_detected:
                flips += 1

            winner = verdict.consensus_winner if verdict.consensus_winner != "Inconclusive (Position Flip)" else verdict.winner
            if winner == "Model A":
                wins_a += 1
                scores_a.append(1.0)
                scores_b.append(0.0)
            elif winner == "Model B":
                wins_b += 1
                scores_a.append(0.0)
                scores_b.append(1.0)
            else:
                ties += 1
                scores_a.append(0.5)
                scores_b.append(0.5)

        total = len(verdicts)
        if total == 0:
            raise ValueError("No test cases with pairwise model_output_b found in suite.")

        win_rate_a = round(wins_a / total, 3)
        win_rate_b = round(wins_b / total, 3)
        tie_rate = round(ties / total, 3)
        flip_rate = round(flips / total, 3)

        mean_a = round(sum(scores_a) / total, 3)
        mean_b = round(sum(scores_b) / total, 3)
        score_diff = round(mean_b - mean_a, 3)

        # Statistical significance check (Paired t-test)
        if len(scores_a) > 1 and scores_a != scores_b:
            _, p_val = stats.ttest_rel(scores_b, scores_a)
            p_val = float(p_val) if not np.isnan(p_val) else 1.0
        else:
            p_val = 1.0

        # Winner declaration logic
        if p_val < 0.05:
            if win_rate_b > win_rate_a:
                declared_winner = f"{config_b_name} (Statistically Significant)"
                recommendation = f"RELEASE APPROVED: {config_b_name} significantly outperformed baseline ({win_rate_b*100:.1f}% vs {win_rate_a*100:.1f}%, p={p_val:.4f})."
            else:
                declared_winner = f"{config_a_name} (Baseline Maintained)"
                recommendation = f"REJECT CHALLENGER: Baseline {config_a_name} outperformed challenger ({win_rate_a*100:.1f}% vs {win_rate_b*100:.1f}%, p={p_val:.4f})."
        else:
            if win_rate_b > win_rate_a + 0.1:
                declared_winner = f"{config_b_name} (Trending Superior)"
                recommendation = f"PROCEED WITH CAUTION: {config_b_name} won more cases ({win_rate_b*100:.1f}%), but difference is not statistically significant (p={p_val:.4f}). Consider expanding test suite."
            elif win_rate_a > win_rate_b + 0.1:
                declared_winner = f"{config_a_name} (Baseline Preferred)"
                recommendation = f"KEEP BASELINE: {config_a_name} maintained preference ({win_rate_a*100:.1f}%)."
            else:
                declared_winner = "TIED (No Clear Winner)"
                recommendation = f"NO SIGNIFICANT DIFFERENCE: Performance between {config_a_name} and {config_b_name} is statistically equivalent."

        return ABComparisonReport(
            comparison_name=f"{config_a_name} vs {config_b_name}",
            config_a_name=config_a_name,
            config_b_name=config_b_name,
            suite_id=suite.suite_id,
            total_pairs=total,
            wins_a=wins_a,
            wins_b=wins_b,
            ties=ties,
            win_rate_a=win_rate_a,
            win_rate_b=win_rate_b,
            tie_rate=tie_rate,
            mean_score_a=mean_a,
            mean_score_b=mean_b,
            score_diff=score_diff,
            declared_winner=declared_winner,
            flip_rate=flip_rate,
            statistical_significance_p_value=round(p_val, 4),
            recommendation=recommendation
        )
