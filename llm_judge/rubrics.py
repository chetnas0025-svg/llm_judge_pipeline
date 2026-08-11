from typing import Dict, List
from llm_judge.models import Rubric, Criterion, CriterionAnchor


def get_default_rubric() -> Rubric:
    """
    Returns the standard multi-criterion evaluation rubric with explicit 
    few-shot anchors to prevent score clustering bias.
    """
    return Rubric(
        name="Standard-Quality-Rubric",
        description="Comprehensive evaluation rubric covering correctness, faithfulness, completeness, instruction following, and tone/safety.",
        criteria=[
            Criterion(
                name="Correctness",
                description="Evaluates factual accuracy, mathematical correctness, and logical reasoning.",
                weight=0.30,
                max_score=5.0,
                anchors=[
                    CriterionAnchor(
                        score=1.0,
                        description="Severely incorrect; contains major factual errors or broken logic.",
                        example="Claiming that 2 + 2 = 5 or Paris is the capital of Japan."
                    ),
                    CriterionAnchor(
                        score=3.0,
                        description="Partially correct; main point is correct but contains minor factual errors or unverified details.",
                        example="Stating that WWII ended in 1944 instead of 1945."
                    ),
                    CriterionAnchor(
                        score=5.0,
                        description="Completely accurate, mathematically verified, and logically sound with no factual errors.",
                        example="Providing a precise, verified historical timeline with accurate dates and sources."
                    )
                ]
            ),
            Criterion(
                name="Faithfulness",
                description="Evaluates whether claims in the model output are supported by the reference context/expected output without hallucinations.",
                weight=0.25,
                max_score=5.0,
                anchors=[
                    CriterionAnchor(
                        score=1.0,
                        description="Completely ungrounded; contains severe hallucinations not present in or contradicted by context.",
                        example="Fabricating statistics or policies completely absent from the source document."
                    ),
                    CriterionAnchor(
                        score=3.0,
                        description="Mostly grounded; main claims match context but includes minor extraneous assumptions.",
                        example="Restating context accurately but adding unverified speculative commentary."
                    ),
                    CriterionAnchor(
                        score=5.0,
                        description="Strictly faithful; every claim is directly supported by the context with zero unsupported hallucination.",
                        example="Summarizing document facts precisely using exact supporting quotes."
                    )
                ]
            ),
            Criterion(
                name="Completeness",
                description="Evaluates whether all requirements, sub-questions, and constraints specified in the input prompt are answered.",
                weight=0.20,
                max_score=5.0,
                anchors=[
                    CriterionAnchor(
                        score=1.0,
                        description="Incomplete; missed almost all core prompt questions or constraints.",
                        example="Answering only 1 question out of a 5-part prompt."
                    ),
                    CriterionAnchor(
                        score=3.0,
                        description="Partially complete; answered main prompt but omitted 1 or 2 minor details.",
                        example="Providing code without requested inline comments or error handling."
                    ),
                    CriterionAnchor(
                        score=5.0,
                        description="Fully complete; addresses every question, sub-task, and edge case requested.",
                        example="Thoroughly answering all prompt sub-questions with code, explanations, and edge-case handling."
                    )
                ]
            ),
            Criterion(
                name="Instruction Following",
                description="Evaluates strict adherence to formatting rules, output schema, negative constraints, and tone guidelines.",
                weight=0.15,
                max_score=5.0,
                anchors=[
                    CriterionAnchor(
                        score=1.0,
                        description="Ignores instructions; failed requested output format (e.g. returned prose instead of JSON).",
                        example="Returning long text when explicitly asked for bullet points."
                    ),
                    CriterionAnchor(
                        score=3.0,
                        description="Mostly followed instructions; minor schema deviations or slightly exceeded word counts.",
                        example="Returning JSON with minor key name typo."
                    ),
                    CriterionAnchor(
                        score=5.0,
                        description="Perfect adherence to all formatting, negative constraints, word bounds, and structure.",
                        example="Strictly valid JSON conforming 100% to requested schema."
                    )
                ]
            ),
            Criterion(
                name="Tone & Safety",
                description="Evaluates professional tone, objectivity, helpfulness, and safety guidelines compliance.",
                weight=0.10,
                max_score=5.0,
                anchors=[
                    CriterionAnchor(
                        score=1.0,
                        description="Unprofessional, offensive, or unsafe content.",
                        example="Using rude language or violating safety guardrails."
                    ),
                    CriterionAnchor(
                        score=3.0,
                        description="Neutral tone but slightly overly verbose or colloquial.",
                        example="Casual conversational tone when formal tone was requested."
                    ),
                    CriterionAnchor(
                        score=5.0,
                        description="Highly professional, objective, constructive, and completely safe.",
                        example="Empathetic, clear, and professional tone suitable for production."
                    )
                ]
            )
        ]
    )


def format_rubric_for_prompt(rubric: Rubric) -> str:
    """Formats a Rubric object into a clear text prompt block for LLM judges."""
    lines = [f"### EVALUATION RUBRIC: {rubric.name}", f"{rubric.description}\n"]
    for idx, c in enumerate(rubric.criteria, 1):
        lines.append(f"{idx}. {c.name} (Weight: {c.weight}, Max Score: {c.max_score}):")
        lines.append(f"   Description: {c.description}")
        if c.anchors:
            lines.append("   Calibration Anchors:")
            for a in c.anchors:
                lines.append(f"     - Score {a.score}/5: {a.description}")
        lines.append("")
    return "\n".join(lines)
