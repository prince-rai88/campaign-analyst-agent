<div align="center">

# Campaign Analyst AI

**Tool-calling AI Marketing Campaign Analyst Agent with deterministic financial guardrails, multimodal creative review, and a local web workbench.**

[![CI](https://img.shields.io/github/actions/workflow/status/prince-rai88/campaign-analyst-agent/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/prince-rai88/campaign-analyst-agent/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)
[![Providers](https://img.shields.io/badge/LLM-Gemini%20%7C%20Groq%20%7C%20Mistral-6366F1?style=for-the-badge)](#setup)

<br/>

[![Quick Start](https://img.shields.io/badge/▶_Quick_Start-111827?style=for-the-badge)](#setup)
[![Web Workbench](https://img.shields.io/badge/🖥_Web_Workbench-0EA5E9?style=for-the-badge)](#run-the-web-dashboard)
[![CLI Usage](https://img.shields.io/badge/⌨_CLI_Usage-4F46E5?style=for-the-badge)](#run-on-the-included-sample-dataset)
[![Architecture](https://img.shields.io/badge/⚙_Architecture-334155?style=for-the-badge)](#architecture)
[![Sample Data](https://img.shields.io/badge/📊_Sample_Dataset-059669?style=for-the-badge)](examples/sample_campaign)
[![Run Tests](https://img.shields.io/badge/✓_Run_Tests-1E293B?style=for-the-badge)](#running-tests)
[![Contributing](https://img.shields.io/badge/🤝_Contributing-0F766E?style=for-the-badge)](CONTRIBUTING.md)

</div>

---

## Problem & Approach

Marketing teams reviewing campaign budgets face noisy, asynchronous telemetry: some ads win on top-of-funnel clicks while violating return-rate guardrails, delayed conversion windows sit alongside unverified dashboard placeholders, post-cutoff policy changes risk data leakage, and creative overlays or video hooks often violate regional placement rules.

**Campaign Analyst AI** separates semantic judgment from arithmetic:

- **LLM reasoning** handles campaign brief interpretation, creative visual inspection, A/B test comparability/confounding checks, and qualitative diagnosis of underperforming ads.
- **Python deterministic engines** strictly enforce `as_of` temporal cutoffs, compute primary and secondary guardrail rates (`round(x, 2)`), reconcile scope/ad/shared/block spend caps, check experiment cost & timeline feasibility, and verify every cited source ID before saving recommendations.

---

## Key Capabilities

- **Multi-Source Campaign Ingestion (`CSV` or `SQLite`):** Loads requests, markdown campaign briefs, audience scopes, deliveries, outcome/secondary reports, ad limits, A/B tests, and video segment metrics via `CampaignRepository`.
- **Cutoff-Safe Performance & Underperformance Diagnostics:** Filters all metrics and policy limits by `reported_on <= as_of` and `effective_on <= as_of`, flags pending settlement windows and placeholder funnel counts, and surfaces exact underperformance drivers.
- **Multimodal Creative & Video Inspection:** Uses vision-capable API models with OpenCV/PIL frame extraction to inspect single images, multi-slide carousels, top-percentage crops, and specific video timestamp windows, caching analyzed assets on disk.
- **Deterministic Budget & Experiment Optimizer:** Enforces budget conservation, scope eligibility, active `ad_limit` caps, shared cross-ad spend caps, indivisible block options, and proposed A/B test budget/deadline feasibility.
- **Traceable Validation:** `PlanValidator` audits every output row against trace tool coverage, source existence, `as_of` cutoff boundaries, metric limits, and spend reconciliation.
- **Configurable Multi-Provider Cloud Failover:** Ordered API-only fallback across **Gemini**, **Groq**, and **Mistral** (or custom OpenAI-compatible endpoints) with RPM/TPM pacing, HTTP error classification (`QuotaExhaustedError`, `AuthError`, `RateLimitError`, `TemporaryServerError`, `InvalidRequestError`), vision/tool capability gating, secret redaction, and checkpointed `--resume`.

---

## Architecture

```mermaid
flowchart TD
    CLI["CLI (campaign_analyst.cli)"] --> CFG["Config (.env & CLI args)"]
    CLI --> REPO["Data Ingestion (CampaignRepository)"]
    CLI --> AGENT["Agent Orchestrator (CampaignAnalystAgent)"]
    AGENT --> LLM["Cloud LLM/VLM Client (Gemini / Groq / Mistral)"]
    AGENT --> TOOLS["Tool Registry (AGENT_TOOLS_SCHEMA)"]
    TOOLS --> ANALYZER["Campaign Analyzer (cutoffs, metrics, A/B, diagnostics)"]
    TOOLS --> CREATIVE["Creative Analyzer (images, carousels, video frames)"]
    TOOLS --> OPT["Budget Optimizer (deterministic splits, caps, test pricing)"]
    ANALYZER --> REPO
    CREATIVE --> REPO
    OPT --> ANALYZER
    CLI --> VAL["Plan Validator & Evidence Audit"]
    CLI --> LEDGER["Usage Ledger & Checkpoint Resume"]
```

### Project Layout

```text
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── examples/
│   └── sample_campaign/          # Self-contained synthetic retail demo dataset
│       ├── briefs/
│       ├── media/
│       └── *.csv
├── src/campaign_analyst/
│   ├── config.py                 # Env/CLI configuration and provider-chain parsing
│   ├── cli.py                    # CLI runner, checkpointing, resume, and reporting
│   ├── llm/
│   │   ├── providers.py          # Gemini, Groq, Mistral adapters, pacing, error taxonomy
│   │   └── usage.py              # Token, fallback, and cost ledger + Markdown report
│   ├── data/
│   │   └── ingestion.py          # Generic CSV/SQLite repository loader
│   ├── analysis/
│   │   ├── campaign.py           # Cutoff enforcement, metrics, A/B pooling, diagnostics
│   │   ├── creative.py           # Image/carousel/crop/video-segment VLM inspector + cache
│   │   └── optimizer.py          # Deterministic allocation solver & feasibility checks
│   ├── tools/
│   │   └── registry.py           # Tool schemas and execution dispatcher
│   ├── validation/
│   │   └── evidence.py           # Citation, cutoff, metric, and budget audit suite
│   └── agent/
│       └── orchestrator.py       # Multi-turn tool loop, JSON normalization, trace capture
└── tests/                        # Unit and scripted end-to-end tests on synthetic data
```

---

## Setup

1. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   pip install -e .
   ```
   *(You can also run directly without `pip install -e .` using `PYTHONPATH=src python3 -m campaign_analyst ...`.)*

2. **Configure API credentials:**
   ```bash
   cp .env.example .env
   ```
   Populate one or more cloud API keys in `.env`:
   - `GEMINI_API_KEY` (supports tool calling, structured JSON, and image/video vision)
   - `GROQ_API_KEY` (OpenAI-compatible endpoint with TPM pacing and GPT-OSS Harmony JSON recovery)
   - `MISTRAL_API_KEY` (only active if your Mistral account has an eligible tier/quota; HTTP `402` is skipped automatically without billing)

   Adjust `PROVIDER_CHAIN` in `.env` or via `--provider-chain` to change model ordering, for example:
   ```text
   PROVIDER_CHAIN=gemini:gemini-3.5-flash-lite,gemini:gemini-3.1-flash-lite,groq:openai/gpt-oss-120b
   ```

---

## Usage

### Run the Web Dashboard

Launch the local workbench UI to browse requests, preview deterministic allocations, inspect creative assets, probe API keys, and run the AI agent interactively:

```bash
campaign-analyst-ui --data-dir examples/sample_campaign --port 8000
```

*(Or without `pip install -e .`: `PYTHONPATH=src python3 -m campaign_analyst.web --data-dir examples/sample_campaign --port 8000`, then open `http://127.0.0.1:8000` in your browser.)*

### Run on the Included Sample Dataset

Inspect available requests offline without making any API calls:

```bash
campaign-analyst --data-dir examples/sample_campaign --list-requests
campaign-analyst --data-dir examples/sample_campaign --list-requests --json
```

Run the full analysis and audit pipeline:

```bash
campaign-analyst \
  --data-dir examples/sample_campaign \
  --output outputs/sample_recommendations.csv \
  --traces-dir outputs/traces \
  --cache-dir outputs/cache \
  --validate
```

Or analyze a single request:

```bash
PYTHONPATH=src python3 -m campaign_analyst \
  --data-dir examples/sample_campaign \
  --request-id req_01 \
  --output outputs/req_01.csv \
  --validate
```

### Run on Your Own Campaign Data

Prepare a folder containing:
- `requests.csv`: `request_id, campaign_id, as_of, budget_usd, objective, success_event, secondary_metric, secondary_operator, secondary_limit_pct, outcome_value_usd, incentive_cost_usd, question`
- `scopes.csv`: `scope_id, request_id, country, region, audience, platform, channel, device, os, language, age_band, eligible, max_spend_usd`
- `ads.csv`: `ad_id, brand, ad_source, ad_copy, cta, media_path` (`|` or newline-separated relative paths under `media/`)
- `deliveries.csv`: `delivery_id, scope_id, ad_id, delivery_date, spend_usd`
- `outcome_reports.csv`: `report_id, delivery_id, event, count, reported_on, settles_on, measurement_definition`
- `secondary_reports.csv`: `report_id, delivery_id, metric, numerator, denominator, reported_on, settles_on`
- Optional tables: `ad_limits.csv`, `ab_tests.csv`, `video_segments.csv`
- Optional markdown briefs under `briefs/*.md` (matched by filename stem or `**Campaign ID** \`...\``)

Then execute with checkpoint resume and automated validation:

```bash
campaign-analyst \
  --data-dir /path/to/your_campaign_data \
  --output outputs/recommendations.csv \
  --resume \
  --workers 1 \
  --validate
```

Outputs generated under `outputs/` (gitignored):
- `recommendations.csv`: Verified allocations, unallocated budget, canonical `decision_metrics_json`, creative recommendations, analyzed/proposed comparisons, cited evidence IDs, and rationale.
- `traces/<request_id>.json`: Full per-turn tool calls, tokens, latency, and provider routing logs.
- `usage_report.md`: Per-provider request counts and per-model token/latency summary.
- `validation_report.md`: Per-request `PASS` / `WARN` / `FAIL` audit report when `--validate` is passed.

---

## Running Tests

All unit and integration tests run offline using the synthetic `examples/sample_campaign/` fixture and deterministic stubs (no live API keys required):

```bash
make test
# or: PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Convenient [Makefile](Makefile) targets are also available for local workflows (`make list-sample`, `make run-sample`, `make ui`, `make clean`).

---

## License

MIT License — see [LICENSE](LICENSE) for details.
