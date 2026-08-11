from enum import Enum
from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field


class JudgingMode(str, Enum):
    POINTWISE = "pointwise"
    PAIRWISE = "pairwise"
    REFERENCE_BASED = "reference_based"
    REFERENCE_FREE = "reference_free"


class CriterionAnchor(BaseModel):
    score: float
    description: str
    example: str


class Criterion(BaseModel):
    name: str
    description: str
    weight: float = 1.0
    max_score: float = 5.0
    anchors: Optional[List[CriterionAnchor]] = None


class Rubric(BaseModel):
    name: str
    description: str
    criteria: List[Criterion]


class TestCase(BaseModel):
    __test__ = False
    id: str
    input: str
    system_prompt: str = ""
    model_output: str
    model_output_b: Optional[str] = None  # Used for pairwise comparison
    expected_output: Optional[str] = None  # Required for reference-based mode
    criteria: Optional[List[str]] = None  # Specific overriding criteria names
    human_gold_score: Optional[float] = None  # Ground truth score for validation
    human_gold_winner: Optional[str] = None  # Ground truth winner ("A", "B", or "Tie")
    is_adversarial_probe: bool = False
    probe_type: Optional[str] = None  # e.g., "verbose_but_wrong", "confidently_wrong"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TestSuite(BaseModel):
    __test__ = False
    suite_id: str
    name: str
    description: str = ""
    test_cases: List[TestCase]


class CriterionScore(BaseModel):
    criterion: str
    score: float
    max_score: float = 5.0
    rationale: str
    evidence_quote: str = ""


class PointwiseVerdict(BaseModel):
    test_case_id: str
    mode: JudgingMode
    per_criterion_scores: List[CriterionScore]
    overall_score: float
    normalized_score: float  # 0.0 to 1.0 scale
    passed: bool
    threshold: float = 0.7  # Normalized pass threshold
    overall_rationale: str
    judge_model: str
    generator_model: str = "unknown"
    raw_prompt: str = ""
    raw_response: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class PairwiseVerdict(BaseModel):
    test_case_id: str
    winner: str  # "Model A", "Model B", or "Tie"
    rationale: str
    model_a_scores: List[CriterionScore] = Field(default_factory=list)
    model_b_scores: List[CriterionScore] = Field(default_factory=list)
    
    # Position bias fields
    order_original_winner: str = ""  # Winner when Model A was presented first
    order_swapped_winner: str = ""   # Winner when Model B was presented first
    position_flip_detected: bool = False
    consensus_winner: str = ""      # Agrees across both orderings, or "Inconclusive" if flipped
    
    # Raw logs
    raw_prompt_original: str = ""
    raw_response_original: str = ""
    raw_prompt_swapped: str = ""
    raw_response_swapped: str = ""
    
    judge_model: str = ""
    generator_a: str = "Model A"
    generator_b: str = "Model B"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class BiasMetrics(BaseModel):
    position_flip_rate: float  # % of pairwise comparisons where winner flipped upon swapped order
    length_bias_correlation: float  # Pearson correlation between response length and score
    length_penalty_applied_count: int
    self_enhancement_gap: float  # Score difference when judge is same family vs cross family
    sycophancy_fool_rate: float  # % of confidently wrong probes accepted as correct
    score_clustering_entropy: float  # Entropy of score distribution (higher = well distributed)
    score_std_dev: float  # Standard deviation of scores across suite


class ValidationMetrics(BaseModel):
    total_test_cases: int
    cohen_kappa: float  # Inter-annotator agreement coefficient (-1 to +1)
    percent_agreement: float  # Direct agreement % with human/gold labels
    pearson_correlation: float
    spearman_correlation: float
    test_retest_consistency_rate: float  # % of identical verdicts on re-runs (temp > 0)
    adversarial_detection_rate: float  # % of adversarial probes correctly flagged/rejected
    probe_details: Dict[str, float] = Field(default_factory=dict)


class SuiteReport(BaseModel):
    suite_id: str
    suite_name: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    mean_overall_score: float
    mean_normalized_score: float
    per_criterion_means: Dict[str, float]
    win_rates: Dict[str, float] = Field(default_factory=dict)  # For pairwise: {"Model A": 0.6, "Model B": 0.3, "Tie": 0.1}
    bias_metrics: BiasMetrics
    validation_metrics: Optional[ValidationMetrics] = None
    total_judge_calls: int
    total_prompt_tokens: int
    total_completion_tokens: int
    estimated_cost_usd: float
    total_latency_sec: float
    verdicts: List[Union[PointwiseVerdict, PairwiseVerdict]]


class ABComparisonReport(BaseModel):
    comparison_name: str
    config_a_name: str
    config_b_name: str
    suite_id: str
    total_pairs: int
    wins_a: int
    wins_b: int
    ties: int
    win_rate_a: float
    win_rate_b: float
    tie_rate: float
    mean_score_a: float
    mean_score_b: float
    score_diff: float
    declared_winner: str
    flip_rate: float
    statistical_significance_p_value: float
    recommendation: str
