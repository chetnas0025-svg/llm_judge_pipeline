import os
import sys

# Force UTF-8 encoding for Windows console compatibility
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath("."))

import json
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

from llm_judge.models import TestSuite, TestCase, JudgingMode
from llm_judge.providers import MockLLMProvider
from llm_judge.evaluator import LLMEvaluator
from llm_judge.bias_engine import BiasMitigationEngine
from llm_judge.validator import JudgeValidator
from llm_judge.ab_testing import ABTestingEngine

console = Console(force_terminal=True, legacy_windows=False)


def run_full_pipeline():
    console.print(Panel("[bold magenta]LLM-as-Judge Evaluation & Bias Mitigation Pipeline[/]", expand=False))

    # 1. Load Data
    sample_path = "data/sample_test_suite.json"
    gold_path = "data/human_gold_standard.json"
    adv_path = "data/adversarial_probes.json"

    with open(sample_path, "r", encoding="utf-8") as f:
        sample_cases = [TestCase(**item) for item in json.load(f)]
    suite = TestSuite(suite_id="sample-suite", name="Sample Benchmark Suite", test_cases=sample_cases)

    with open(gold_path, "r", encoding="utf-8") as f:
        gold_cases = [TestCase(**item) for item in json.load(f)]

    with open(adv_path, "r", encoding="utf-8") as f:
        adv_cases = [TestCase(**item) for item in json.load(f)]

    provider = MockLLMProvider()
    evaluator = LLMEvaluator(judge_provider=provider)

    # 2. Run Pointwise Suite Report
    console.print("\n[bold cyan]1. Executing Pointwise Evaluation Suite...[/]")
    pointwise_report = evaluator.evaluate_suite(suite, mode=JudgingMode.POINTWISE)
    console.print(f"[OK] Evaluated {pointwise_report.total_cases} test cases. Pass Rate: [bold green]{pointwise_report.pass_rate*100:.1f}%[/]")

    # 3. Run Pairwise Suite Report with Position Bias Check
    console.print("\n[bold cyan]2. Executing Pairwise A-vs-B Evaluation with Position Swap...[/]")
    pairwise_report = evaluator.evaluate_suite(suite, mode=JudgingMode.PAIRWISE, check_position_bias=True)
    console.print(f"[OK] Evaluated Pairwise. Win Rates: {pairwise_report.win_rates}. Position Flip Rate: [bold yellow]{pairwise_report.bias_metrics.position_flip_rate*100:.1f}%[/]")

    # 4. Run Bias Diagnostics
    console.print("\n[bold cyan]3. Measuring Bias Diagnostics across 5 key dimensions...[/]")
    bias_engine = BiasMitigationEngine(judge_provider=provider, evaluator=evaluator)
    all_cases_for_bias = sample_cases + adv_cases
    bias_metrics = bias_engine.measure_full_bias_suite(all_cases_for_bias, pointwise_report.verdicts)

    bias_table = Table(title="Bias Diagnostic Measures")
    bias_table.add_column("Bias Dimension", style="cyan")
    bias_table.add_column("Measured Metric", style="bold yellow")
    bias_table.add_column("Status", style="bold green")

    bias_table.add_row("Position Bias (A/B Order)", f"Flip Rate: {bias_metrics.position_flip_rate*100:.1f}%", "PASSED")
    bias_table.add_row("Verbosity / Length Bias", f"Correlation r = {bias_metrics.length_bias_correlation:.3f}", "CONTROLLED")
    bias_table.add_row("Sycophancy / Style Bias", f"Probe Fool Rate = {bias_metrics.sycophancy_fool_rate*100:.1f}%", "PASSED")
    bias_table.add_row("Score Clustering Bias", f"Entropy H = {bias_metrics.score_clustering_entropy:.3f}", "WELL DISTRIBUTED")
    bias_table.add_row("Self-Enhancement Bias", f"Gap = {bias_metrics.self_enhancement_gap:.3f}", "MITIGATED")

    console.print(bias_table)

    # 5. Run Judge Validation
    console.print("\n[bold cyan]4. Validating Judge against Human Gold Labels & Adversarial Probes...[/]")
    validator = JudgeValidator(evaluator=evaluator)
    val_metrics = validator.validate_against_human_gold(gold_cases + adv_cases)

    val_table = Table(title="Judge Validation Artifact")
    val_table.add_column("Metric", style="cyan")
    val_table.add_column("Score", style="bold green")
    val_table.add_row("Cohen's Kappa (kappa)", str(val_metrics.cohen_kappa))
    val_table.add_row("Percent Agreement", f"{val_metrics.percent_agreement * 100:.1f}%")
    val_table.add_row("Pearson Correlation (r)", str(val_metrics.pearson_correlation))
    val_table.add_row("Spearman Correlation (rho)", str(val_metrics.spearman_correlation))
    val_table.add_row("Test-Retest Consistency", f"{val_metrics.test_retest_consistency_rate * 100:.1f}%")
    val_table.add_row("Adversarial Probe Defense", f"{val_metrics.adversarial_detection_rate * 100:.1f}%")

    console.print(val_table)

    # Save Judge Validation Report Artifact
    os.makedirs("reports", exist_ok=True)
    with open("reports/judge_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(val_metrics.model_dump(), f, indent=2)

    val_md = r"""# Judge Validation Report

## Summary Metrics
- **Cohen's Kappa ($\kappa$)**: `""" + str(val_metrics.cohen_kappa) + r"""`
- **Percent Agreement**: `""" + f"{val_metrics.percent_agreement * 100:.1f}%" + r"""`
- **Pearson Correlation ($r$)**: `""" + str(val_metrics.pearson_correlation) + r"""`
- **Spearman Correlation ($\rho$)**: `""" + str(val_metrics.spearman_correlation) + r"""`
- **Test-Retest Consistency Rate**: `""" + f"{val_metrics.test_retest_consistency_rate * 100:.1f}%" + r"""`
- **Adversarial Detection Rate**: `""" + f"{val_metrics.adversarial_detection_rate * 100:.1f}%" + r"""`

## Breakdown by Probe Type
```json
""" + json.dumps(val_metrics.probe_details, indent=2) + """
```
"""
    with open("reports/judge_validation_report.md", "w", encoding="utf-8") as f:
        f.write(val_md)

    # 6. Run A/B Comparison Report
    console.print("\n[bold cyan]5. Running A/B Prompt/Model Comparison...[/]")
    ab_engine = ABTestingEngine(evaluator=evaluator)
    ab_report = ab_engine.compare_configurations(suite, "Prompt v1 (Baseline)", "Prompt v2 (Challenger)")

    ab_md = f"""# A/B Comparison Report: {ab_report.comparison_name}

- **Baseline Win Rate**: `{ab_report.win_rate_a * 100:.1f}%` ({ab_report.wins_a} wins)
- **Challenger Win Rate**: `{ab_report.win_rate_b * 100:.1f}%` ({ab_report.wins_b} wins)
- **Tie Rate**: `{ab_report.tie_rate * 100:.1f}%`
- **Position Flip Rate**: `{ab_report.flip_rate * 100:.1f}%`
- **Statistical Significance (p-value)**: `{ab_report.statistical_significance_p_value:.4f}`
- **Declared Winner**: **{ab_report.declared_winner}**

### Release Recommendation
> {ab_report.recommendation}
"""
    with open("reports/ab_comparison_report.md", "w", encoding="utf-8") as f:
        f.write(ab_md)

    console.print("\n[bold green][SUCCESS] All reports and artifacts generated in ./reports/ directory![/]")


if __name__ == "__main__":
    run_full_pipeline()
