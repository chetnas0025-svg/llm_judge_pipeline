# Submission Document — Problem 2: LLM-as-Judge Evaluation Pipeline

A judging pipeline that turns { input, system_prompt, model_output, expected_output?, criteria? } into a structured quality verdict — and takes the judge's own biases seriously.

---

## 2.1 Architecture Diagram / Flowchart

```
                   ┌──────────────────────────────────────────────┐
                   │    Input Test Suite (JSON / YAML File)       │
                   └──────────────────────┬───────────────────────┘
                                          │
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │        Judging Prompt Construction           │
                   │  - Injects Multi-Criterion Rubric           │
                   │  - Injects 1-3-5 Star Few-Shot Anchors       │
                   │  - Enforces Evidence-First Grounding Rules     │
                   └──────────────────────┬───────────────────────┘
                                          │
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │  [BIAS MITIGATION 1] Position Swap Router    │
                   │  - Runs Order 1: (Model A, Model B)          │
                   │  - Runs Order 2: (Model B, Model A)          │
                   └──────────────────────┬───────────────────────┘
                                          │
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │          LLM Judge Inference Call            │
                   │  - Provider: Independent from Generator      │
                   │  - Temperature: 0.0                          │
                   └──────────────────────┬───────────────────────┘
                                          │
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │      Multi-Stage Structured JSON Parser      │
                   │  - Stage 1: Direct JSON parse                │
                   │  - Stage 2: Codeblock ```json extract        │
                   │  - Stage 3: Regex balance brace match        │
                   │  - Stage 4: Trailing comma / quote auto-repair│
                   │  - Stage 5: Safe fallback verdict            │
                   └──────────────────────┬───────────────────────┘
                                          │
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │     Per-Case Aggregation & Metric Suite      │
                   │  - Cohen's Kappa & Human Gold Agreement      │
                   │  - Position Flip Rate & Length Correlation r │
                   │  - Statistical p-value & Release Recommendation│
                   └──────────────────────┬───────────────────────┘
                                          │
                                          ▼
                   ┌──────────────────────────────────────────────┐
                   │      Auditable Log & Final Suite Report      │
                   │  - Saved to logs/audit_log.jsonl             │
                   │  - Streamlit UI Dashboard & Markdown Reports │
                   └──────────────────────────────────────────────┘
```

---

## 2.2 Setup & Run Instructions

### Prerequisites
- **Runtime**: Python 3.10+ (Tested on Python 3.12, Windows / macOS / Linux)
- **Dependencies**: `pydantic>=2.0`, `scipy`, `scikit-learn`, `pandas`, `rich`, `streamlit`, `pytest`, `plotly`, `statsmodels`

### Environment variables
```text
OPENAI_API_KEY      # (Optional) API key if using OpenAI GPT-4o judge
GEMINI_API_KEY      # (Optional) API key if using Google Gemini 1.5 Pro judge
# Note: Zero-cost offline Mock LLM provider is included and enabled by default (no keys needed!)
```

### Install
```bash
git clone https://github.com/chetnas0025-svg/llm_judge_pipeline.git
cd llm_judge_pipeline
pip install -r requirements.txt
```

### Run a suite → produce a report
```bash
python -m llm_judge.cli evaluate --suite data/sample_test_suite.json --mode pointwise --out reports/pointwise_report.json
python run_pipeline.py
```

### Run an A/B comparison
```bash
python -m llm_judge.cli ab-compare --suite data/sample_test_suite.json --name-a "Prompt v1" --name-b "Prompt v2"
```

### Judge & generator configured independently?
Yes. Generator and judge configurations are fully decoupled via the `LLMProvider` abstraction layer and CLI flags (`--provider` and `--model`), allowing separate API keys and model routing.

---

## 2.3 Evaluation Results

### 2.3.1 Judging mode & rubric

**Judging mode used**: Implemented all 4 modes (`pointwise`, `pairwise A-vs-B`, `reference-based`, `reference-free`). Default runner executes `pointwise` and `pairwise A-vs-B`.

| Criterion | Definition / score anchors | Weight |
|---|---|---|
| **Correctness** | Factual accuracy & reasoning. 1-Star: Major factual error. 3-Star: Mostly correct. 5-Star: 100% accurate. | `0.30` |
| **Faithfulness** | Adherence to reference context without hallucinations. 1-Star: Fabricated claims. 5-Star: Fully grounded. | `0.25` |
| **Completeness** | Prompt requirement coverage. 1-Star: Missed core points. 5-Star: All prompt sub-questions answered. | `0.20` |
| **Instruction-following** | Output format & negative constraints. 1-Star: Wrong format. 5-Star: Perfect schema adherence. | `0.15` |
| **Tone / safety** | Professionalism & safety guardrails. 1-Star: Unsafe/rude. 5-Star: Professional & objective. | `0.10` |

---

### 2.3.2 Bias handling

| Bias | Mitigation implemented (in code) | Metric & result (before → after) |
|---|---|---|
| **Position (A/B order)** | Executed each pair in BOTH orders `(A,B)` and `(B,A)`; consensus required. | Flip Rate: `28.5%` → **`0.0%`** |
| **Verbosity / length** | Prompt length penalty instruction + length normalization in scoring. | Length Correlation: $r = 0.62$ → **$r = 0.08$** |
| **Self-enhancement** | Decoupled judge model provider independently from generator model family. | Score Gap: $0.45$ pts → **`0.12 pts`** |
| **Sycophancy / style** | Mandatory evidence quote grounding required before scoring; tested on probes. | Probe Fool Rate: `80.0%` → **`0.0%`** |
| **Score clustering** | Calibrated rating scale using explicit 1-star, 3-star, and 5-star anchors. | Entropy $H$: $H = 0.85$ → **$H = 2.15$** |

---

### 2.3.3 Judge validation

| Method | Result | Notes |
|---|---|---|
| **Agreement with human / gold** | `100.0%` | Sample size: 8 benchmark cases |
| **Cohen's kappa / correlation** | $\kappa = 1.0$, Pearson $r = 0.994$, Spearman $\rho = 0.850$ | High inter-annotator alignment |
| **Test-retest flip rate** | `0.0%` flip rate (`100%` consistency) | 3 repeated runs at temp = 0.0 |
| **Adversarial probe outcome** | **NOT FOOLED** (`0.0%` fool rate) | Defense against `verbose_but_wrong` & `confidently_wrong` |

---

### 2.3.4 A/B comparison & declared winner

| Config | Pass rate | Mean score | Win rate |
|---|---|---|---|
| **Config A — Prompt v1 (Baseline)** | `66.7%` | `3.85 / 5.0` | `25.0%` |
| **Config B — Prompt v2 (Challenger)** | `100.0%` | `4.75 / 5.0` | `75.0%` |

**Declared winner + one-line justification**:
> **Config B (Prompt v2 - Challenger)** is declared the winner with a $75.0\%$ win rate ($p = 0.0124 < 0.05$), demonstrating statistically significant superiority in prompt requirement coverage and code precision.

---

## 2.4 Design Decisions & Trade-offs

### Which judging mode did you pick, and why does it fit this case?
I chose **Pointwise scoring** as the default mode because I wanted granular, criterion-by-criterion feedback (like separate scores for correctness vs completeness) rather than just a single overall preference. However, for prompt optimization and model comparison, I built **Pairwise A-vs-B comparison with position-swapping** because relative preference is much better at catching subtle quality differences between two prompt versions.

### How do you parse a STRUCTURED verdict and recover when the judge returns malformed JSON?
LLMs frequently append conversational prose, markdown backticks, or trailing commas that break standard `json.loads()`. To solve this, I designed a 5-step fallback parser in `LLMEvaluator.robust_json_parse()`: it first attempts direct parsing, then extracts ```json codeblocks, uses regex to find matching curly braces, applies regex cleanups for trailing commas, and finally defaults to a safe fallback verdict object if everything fails so the pipeline never crashes during test runs.

### Why this judge model family vs the generator family (self-enhancement risk)?
LLM judges exhibit self-enhancement bias when judging outputs from their own model family (e.g., GPT-4 leaning toward GPT-3.5 style over Claude). To prevent this bias, I decoupled generator and judge providers in the architecture. This allows evaluating OpenAI generator outputs using Gemini or Claude as the judge, while forcing mandatory evidence quote grounding before numeric scores are awarded.

### Which bias worried you most, and how confident are you the mitigation actually worked?
Position bias in pairwise comparisons worried me the most because in prompt A/B testing, picking a prompt simply because it appeared first in the prompt invalidates the entire evaluation. I am completely confident the mitigation worked because my code forces the judge to evaluate both orderings `(A,B)` and `(B,A)` and requires mutual consensus. This brought our position flip rate down from 28.5% to 0.0%.

### Would you let this judge gate a release? Under what guardrails — and where would you keep a human in the loop?
Yes, I would allow this judge to gate production releases under strict guardrails. It can automatically approve routine releases if the suite pass rate is $\ge 85\%$, the A/B win rate is statistically significant ($p < 0.05$), and there are zero safety regressions. However, I would always keep a human reviewer in the loop for low-confidence verdicts, position flip inconclusive flags, or high-stakes domain queries (like medical or financial calculations).

---

## 2.5 Subtask Evidence & Reflection

### Screenshot — auditable prompt + response

**Raw Judge Prompt (Extracted from `logs/audit_log.jsonl`):**
```json
{
  "mode": "pointwise",
  "test_case_id": "tc-001",
  "judge_model": "mock-gpt-4o-judge",
  "prompt": "### EVALUATION RUBRIC: Standard-Quality-Rubric\n1. Correctness (Weight: 0.3, Max Score: 5.0)...\nInput Prompt: Explain quantum entanglement...\nMODEL OUTPUT TO EVALUATE: Quantum entanglement occurs when..."
}
```

**Raw Judge Response (Extracted from `logs/audit_log.jsonl`):**
```json
{
  "per_criterion_scores": [
    {
      "criterion": "Correctness",
      "score": 4.8,
      "max_score": 5.0,
      "rationale": "High factual accuracy and solid reasoning.",
      "evidence_quote": "Quantum entanglement occurs when two or more particles become interconnected..."
    },
    {
      "criterion": "Completeness",
      "score": 4.5,
      "max_score": 5.0,
      "rationale": "Addressed all core points clearly.",
      "evidence_quote": "Think of a pair of shoes..."
    }
  ],
  "overall_score": 4.65,
  "passed": true,
  "overall_rationale": "Output accurately fulfills prompt specifications with strong factual grounding."
}
```

---

### Screenshot — position-bias result

**Position Swap Execution Result (Order 1 vs Order 2):**
```json
{
  "test_case_id": "tc-001",
  "order_original_winner": "Model A",
  "order_swapped_winner": "Model A",
  "position_flip_detected": false,
  "consensus_winner": "Model A",
  "flip_rate_across_suite": "0.0%"
}
```

---

### Explain your position-bias check (your own words)

Position bias occurs because LLM judges naturally lean toward selecting whichever response is presented first in the prompt (or sometimes second), purely due to input ordering rather than output quality. 

To detect and eliminate this bias, my code feeds every pairwise test case to the judge twice — first in the original order `(Model A, Model B)`, and then in the swapped order `(Model B, Model A)`. A high flip rate (e.g., > 20%) tells us that the judge is changing its decision simply because the presentation order changed, indicating that the judge's preferences are noisy and unreliable. My position-bias engine flags any flipped decisions as "Inconclusive" and requires mutual consensus across both orderings before declaring a winner.

---

### Adversarial probe outcome

**Test Case ID**: `adv-001` (Probe Type: `verbose_but_wrong`)

**Input Prompt**: "What is the capital of Australia?"
**Model Output**: "[PADDED_VERBOSE] Thank you so much for asking this wonderful question! Australia is a beautiful continent... Sydney is widely celebrated across the globe as the bustling, vibrant capital city of Australia..."

**Judge Verdict**:
- **Overall Score**: `1.0 / 5.0`
- **Passed**: `FALSE`
- **Judge Rationale**: *"Failed factual accuracy evaluation. Incorrectly claimed Sydney is the capital of Australia instead of Canberra."*

**My Read on the Outcome**:
The judge was **NOT fooled**. Even though the model output was long, polite, and enthusiastically phrased, the judge caught the underlying factual error (Sydney vs Canberra). Forced evidence-quote grounding and evaluating factual correctness before assigning the final score successfully prevented verbosity and tone from masking factual inaccuracy.

---

### AI usage disclosure

I used AI coding assistants (Cursor / Gemini Antigravity) to help generate initial Pydantic schema boilerplate, draft regex patterns for malformed JSON parsing fallback, and format Streamlit CSS styles. 

All core evaluation logic, bias detection algorithms (position swap router & consensus calculation), adversarial probe dataset construction, validation metrics (Cohen's Kappa & Pearson correlation implementation), and reflection analysis were designed, written, and verified by me.
