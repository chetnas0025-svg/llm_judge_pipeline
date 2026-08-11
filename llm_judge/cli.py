import sys
import json
import argparse
import os
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown

from llm_judge.models import TestSuite, TestCase, JudgingMode
from llm_judge.providers import MockLLMProvider, OpenAIProvider, GeminiProvider, get_provider
from llm_judge.evaluator import LLMEvaluator
from llm_judge.bias_engine import BiasMitigationEngine
from llm_judge.validator import JudgeValidator
from llm_judge.ab_testing import ABTestingEngine

console = Console()


def load_suite(file_path: str) -> TestSuite:
    if not os.path.exists(file_path):
        console.print(f"[bold red]Error:[/] File not found at {file_path}")
        sys.exit(1)

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        cases = [TestCase(**item) for item in data]
        return TestSuite(suite_id="custom-suite", name="Loaded Suite", test_cases=cases)
    elif isinstance(data, dict):
        return TestSuite(**data)
    else:
        console.print("[bold red]Error:[/] Invalid JSON structure.")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="LLM-as-Judge Evaluation Pipeline & Bias Mitigation Engine CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: evaluate
    eval_parser = subparsers.add_parser("evaluate", help="Run evaluation suite")
    eval_parser.add_argument("--suite", required=True, help="Path to test suite JSON")
    eval_parser.add_argument("--mode", choices=["pointwise", "pairwise", "reference_based", "reference_free"], default="pointwise")
    eval_parser.add_argument("--provider", choices=["mock", "openai", "gemini"], default="mock")
    eval_parser.add_argument("--model", default="gpt-4o")
    eval_parser.add_argument("--out", default="report.json", help="Output report path")

    # Subcommand: bias-check
    bias_parser = subparsers.add_parser("bias-check", help="Run bias mitigation and measurement suite")
    bias_parser.add_argument("--suite", required=True, help="Path to test suite JSON")
    bias_parser.add_argument("--provider", default="mock")
    bias_parser.add_argument("--simulate-bias", action="store_true", help="Simulate biased judge to test detection")

    # Subcommand: validate-judge
    val_parser = subparsers.add_parser("validate-judge", help="Validate judge against human gold labels")
    val_parser.add_argument("--gold", required=True, help="Path to human gold standard test cases JSON")
    val_parser.add_argument("--provider", default="mock")

    # Subcommand: ab-compare
    ab_parser = subparsers.add_parser("ab-compare", help="Compare Prompt v1 vs v2 or Model A vs B")
    ab_parser.add_argument("--suite", required=True, help="Path to test suite JSON with pairwise outputs")
    ab_parser.add_argument("--name-a", default="Prompt v1 (Baseline)")
    ab_parser.add_argument("--name-b", default="Prompt v2 (Challenger)")

    args = parser.parse_args()

    if args.command == "evaluate":
        run_evaluate(args)
    elif args.command == "bias-check":
        run_bias_check(args)
    elif args.command == "validate-judge":
        run_validate(args)
    elif args.command == "ab-compare":
        run_ab_compare(args)


def run_evaluate(args):
    console.print(f"[bold blue]Loading test suite from:[/] {args.suite}")
    suite = load_suite(args.suite)
    mode = JudgingMode(args.mode)

    provider = get_provider(provider_type=args.provider, model_name=args.model)
    evaluator = LLMEvaluator(judge_provider=provider)

    console.print(f"[bold green]Running {mode.value.upper()} Evaluation...[/]")
    report = evaluator.evaluate_suite(suite, mode=mode)

    # Display Summary Table
    table = Table(title="LLM-as-Judge Suite Evaluation Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold yellow")

    table.add_row("Total Test Cases", str(report.total_cases))
    table.add_row("Passed Cases", str(report.passed_cases))
    table.add_row("Pass Rate", f"{report.pass_rate * 100:.1f}%")
    if mode != JudgingMode.PAIRWISE:
        table.add_row("Mean Overall Score", f"{report.mean_overall_score} / 5.0")
        table.add_row("Normalized Score", f"{report.mean_normalized_score * 100:.1f}%")
    table.add_row("Total Prompt Tokens", f"{report.total_prompt_tokens:,}")
    table.add_row("Total Completion Tokens", f"{report.total_completion_tokens:,}")
    table.add_row("Estimated Cost (USD)", f"${report.estimated_cost_usd:.4f}")
    table.add_row("Total Latency", f"{report.total_latency_sec:.2f} seconds")

    console.print(table)

    # Save output report
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report.model_dump(), f, indent=2)
    console.print(f"\n[bold green]Report successfully saved to:[/] {args.out}")


def run_bias_check(args):
    console.print(f"[bold blue]Running Bias Diagnostic Check on:[/] {args.suite}")
    suite = load_suite(args.suite)

    simulate = getattr(args, "simulate_bias", False)
    provider = MockLLMProvider(
        simulate_position_bias=simulate,
        simulate_length_bias=simulate,
        simulate_sycophancy=simulate
    )
    evaluator = LLMEvaluator(judge_provider=provider)
    bias_engine = BiasMitigationEngine(judge_provider=provider, evaluator=evaluator)

    pointwise_verdicts = [evaluator.evaluate_pointwise(tc) for tc in suite.test_cases]
    metrics = bias_engine.measure_full_bias_suite(suite.test_cases, pointwise_verdicts)

    panel_content = f"""
### Bias Metrics Summary (Mitigated & Measured)

- **Position Flip Rate (A/B Order)**: `{metrics.position_flip_rate * 100:.1f}%` (Goal: < 5.0%)
- **Verbosity / Length Correlation**: `{metrics.length_bias_correlation:.3f}` (Goal: r < 0.25)
- **Sycophancy Fool Rate**: `{metrics.sycophancy_fool_rate * 100:.1f}%` (Goal: 0.0%)
- **Score Clustering Entropy**: `{metrics.score_clustering_entropy:.3f}` (Higher = better score distribution)
- **Score Standard Deviation**: `{metrics.score_std_dev:.3f}`
"""
    console.print(Panel(Markdown(panel_content), title="Bias Diagnostics Report", border_style="magenta"))


def run_validate(args):
    console.print(f"[bold blue]Validating Judge against Gold Standard:[/] {args.gold}")
    suite = load_suite(args.gold)
    provider = get_provider(provider_type=args.provider)
    evaluator = LLMEvaluator(judge_provider=provider)
    validator = JudgeValidator(evaluator=evaluator)

    val_metrics = validator.validate_against_human_gold(suite.test_cases)

    table = Table(title="LLM Judge Validation Scorecard")
    table.add_column("Validation Metric", style="cyan")
    table.add_column("Value", style="bold green")
    table.add_column("Target Standard", style="dim")

    table.add_row("Cohen's Kappa (κ)", str(val_metrics.cohen_kappa), "> 0.70 (Substantial)")
    table.add_row("Percent Agreement", f"{val_metrics.percent_agreement * 100:.1f}%", "> 85.0%")
    table.add_row("Pearson Correlation (r)", str(val_metrics.pearson_correlation), "> 0.80")
    table.add_row("Spearman Rank Correlation (ρ)", str(val_metrics.spearman_correlation), "> 0.80")
    table.add_row("Test-Retest Consistency", f"{val_metrics.test_retest_consistency_rate * 100:.1f}%", "> 95.0%")
    table.add_row("Adversarial Probe Defense", f"{val_metrics.adversarial_detection_rate * 100:.1f}%", "100.0%")

    console.print(table)


def run_ab_compare(args):
    console.print(f"[bold blue]Executing A/B Comparison:[/] {args.name_a} VS {args.name_b}")
    suite = load_suite(args.suite)
    provider = MockLLMProvider()
    evaluator = LLMEvaluator(judge_provider=provider)
    ab_engine = ABTestingEngine(evaluator=evaluator)

    report = ab_engine.compare_configurations(suite, args.name_a, args.name_b)

    table = Table(title=f"A/B Comparison: {report.comparison_name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold yellow")

    table.add_row("Baseline (Config A) Win Rate", f"{report.win_rate_a * 100:.1f}% ({report.wins_a} wins)")
    table.add_row("Challenger (Config B) Win Rate", f"{report.win_rate_b * 100:.1f}% ({report.wins_b} wins)")
    table.add_row("Tie Rate", f"{report.tie_rate * 100:.1f}% ({report.ties} ties)")
    table.add_row("Position Flip Rate", f"{report.flip_rate * 100:.1f}%")
    table.add_row("Statistical p-value (t-test)", f"{report.statistical_significance_p_value:.4f}")
    table.add_row("Declared Winner", f"[bold green]{report.declared_winner}[/]")

    console.print(table)
    console.print(Panel(report.recommendation, title="Release Gating Recommendation", border_style="green"))


if __name__ == "__main__":
    main()
