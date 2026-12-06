# HOMAS — Human-Orchestrated Multi-Agent System

Implementation for the master's thesis *AI-Augmented Software Project
Management: A Human-Orchestrated Multi-Agent Framework*
(Selma Đozić, International Burch University, 2026).

## What this evaluates

Whether **orchestration** and **human involvement** improve defect triage
decisions, compared against a single agent and against conventional text
classification.

No model is trained or fine-tuned. Every configuration calls the same
pre-trained language model under identical settings. The manipulation is
architectural: how many agents, whether a coordinating layer exists, and
whether a human decides where the hierarchy disagrees with itself.

### Configurations compared

| Arm | Structure | Confidence from | Human |
|---|---|---|---|
| `trivial` | always the majority class | — | no |
| `sklearn` | TF-IDF + logistic regression | class probability | no |
| `A0` | one agent, no delegation | self-consistency over k samples | no |
| `ROUTER` | the intake agent alone, for measuring routing | sample agreement | no |
| `B` | Router → 4 orchestrators → functional agents | agent/orchestrator agreement | no |
| `C` | identical to B | agent/orchestrator agreement | decides where they disagree |

`A0 → B` isolates the effect of hierarchy. `B → C` isolates the effect of
the human: both run the same code path and differ at one branch, where
an orchestrator disagrees with its agent.

## Architecture

```
                         ┌──────────────┐
                         │  Human (PM)  │   decides only where the
                         └──────┬───────┘   hierarchy disagrees
                                │ escalation
                         ┌──────┴───────┐
                         │   Router     │   predicts the component;
                         └──────┬───────┘   domain follows from it
            ┌───────────┬───────┴───────┬────────────┐
       ┌────┴────┐ ┌────┴─────┐ ┌───────┴──┐ ┌───────┴──┐
       │Core VCS │ │Integra-  │ │Client &  │ │ General  │  orchestrators
       │  lead   │ │tions lead│ │ UX lead  │ │  lead    │
       └────┬────┘ └────┬─────┘ └───────┬──┘ └───────┬──┘
            └───────────┴───────┬───────┴────────────┘
                   ┌────────────┴────────────┐
            ┌──────┴───────┐        ┌────────┴────────┐
            │Severity agent│        │Resolution agent │  functional agents
            └──────────────┘        └─────────────────┘
```

Agents are declared in `agents/*.toml` and turned into prompts at run
time. There are two functional definitions and four orchestrators, but
eight functional agents at run time: the domain is injected into the
prompt, so what varies between domains is the orchestrator's context and
never a hand-written variant of the functional prompt.

Each functional agent sees reference examples filtered to the fields its
own label needs (`sees_reference_fields`). The severity agent never
learns which component or outcome earlier reports received. This is the
context-narrowing hypothesis made executable and therefore measurable.

The TOML format is shared with the Gemini CLI subagents in the
NotesKeeper application from which this architecture derives, but the
mechanism is not: these files are data read by the Python harness, not
definitions interpreted by a CLI.

## Corpus

Atlassian's public Sourcetree for Windows Jira tracker, via Kaggle
(`cesaranasco/jira-dataset`), data through early 2024.

**1,000 unique issues.** The published file contains 49,000 rows, but
each issue is replicated 49 times, differing only in `Last Viewed`.
Five further data-quality defects are documented in the thesis notes.

| Label | Labelled | Classes | Majority-class baseline |
|---|---|---|---|
| severity | 862 | 3 | 39.8% |
| component | 994 | 16 | 40.1% |
| resolution_class | 338 | 4 (collapsed from 11) | 40.8% |

`priority` is excluded as a target: 88.6% of values are "Low", leaving no
measurable headroom. It is retained as agent input and as evidence that
Jira fields decay when unmaintained.

## Episodes

An **episode** is one triage question with a known answer. Part of a real
issue is shown; the labels a human triager assigned are hidden; the
answer is scored against them.

- Shown: summary, description, type, reporter, date, attachment flag, the
  valid label sets, and 20 reference examples
- Hidden: severity, component, domain, resolution class
- Reference examples are **time-truncated** — each must have been
  *resolved* before the target issue was *created* — and stratified
  across severity × resolution class. Recency alone proved badly biased:
  spam closes within hours while real defects take a median of 125 days,
  so the most recently resolved issues before any given date were almost
  entirely junk.

**75 episodes: 15 development, 60 held-out.** Disjoint issues, asserted
in code, fixed seed. Development episodes are used freely while
building. The held-out set is run once, when the system is finished;
those numbers go in the results chapter.

## Pipeline

```
data/GFG_FINAL.csv
   │  m0_extract.py          clean, derive labels, compute baselines
   ▼
Postgres: issues, issue_links, label_stats
   │  m1_build_episodes.py   sample, split shown/hidden, freeze
   ▼
episodes/episodes.jsonl   +   Postgres: episodes, baseline_scores
   │
   ├─ m1_sklearn_baseline.py   trivial and trained-classifier arms
   └─ m2_runner.py             agent arms (A0, ROUTER, B, C)
            │                        │ Arm C escalations
            │                        ▼
            │                  homas_ui.py  ──►  human decision
            ▼
     runs/*.jsonl  +  Postgres: runs, agent_calls, blackboard, approvals
            │
            ├─ m1_score.py             accuracy, kappa, macro-F1, calibration
            ├─ analyse_override.py     did the orchestrator's override help?
            └─ analyse_escalations.py  agent vs orchestrator vs human
```

Only `m2_runner.py` makes API calls.

## Setup

Requires PostgreSQL 16 and Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas sqlalchemy "psycopg[binary]" scikit-learn \
            google-genai python-dotenv fastapi uvicorn

createdb homas

cat > .env <<'EOF'
GEMINI_API_KEY=your-key
DATABASE_URL=postgresql+psycopg://youruser@localhost:5432/homas
EOF
```

Download `GFG_FINAL.csv` from Kaggle into `data/`.

## Running

```bash
# corpus and episodes (no API calls)
python m0_extract.py --csv data/GFG_FINAL.csv
python m1_build_episodes.py
python m1_sklearn_baseline.py

# autonomous arms
python m2_runner.py --arm A0     --split dev
python m2_runner.py --arm ROUTER --split dev --k 3
python m2_runner.py --arm B      --split dev

# HOMAS: start the interface first, then the run
uvicorn homas_ui:app --port 8000                           # terminal 1
python m2_runner.py --arm C --split dev --interface web    # terminal 2
# or --interface cli to decide at the terminal instead

# scoring and analysis
python m1_score.py --split dev \
  --predictions "runs/*_dev_r1_*.jsonl" runs/baselines_dev.jsonl
python analyse_override.py
python analyse_escalations.py
```

Add `--dry-run` to the first two to inspect without writing, and
`--preview` to `m2_runner.py` to print a built prompt without calling the
API.

The approval interface is a single-purpose decision queue, not a
dashboard: one pending escalation at a time, the agent's and
orchestrator's judgements side by side, and controls to accept either or
supply a different value. The human is deliberately **not** shown the
reference examples the agents worked from, so the comparison measures
independent judgement rather than the same evidence reconsidered.

Two latencies are recorded per decision: `latency_seconds`, the time the
run was blocked, and `decision_seconds`, the time the card was on screen.

## Model

`models/gemini-3.5-flash-lite`, pinned and recorded against every run.

Gemma 4 31B was benchmarked and rejected: 146 s per call against 3 s,
with repeated 503 responses, despite a 14,400/day quota against 500. A
quota that cannot be consumed within the available time is not usable
capacity. Measured cost is roughly 1,013 input and 33 output tokens per
call.

## Results so far

Development set, 15 episodes. **Directional only** — the confidence
interval at n=15 is roughly ±25 points, and nothing here is reportable
until the held-out set has run.

| Label | trivial | sklearn | A0 | ROUTER | B |
|---|---|---|---|---|---|
| severity | 33.3% | 33.3% | **60.0%** | — | 53.3% |
| component | 26.7% | 46.7% | **53.3%** | 46.7% | 46.7% |
| domain | 26.7% | 53.3% | 60.0% | 60.0% | 60.0% |
| resolution_class | 27.3% | **36.4%** | 36.4% | — | 18.2% |

Cohen's kappa is the informative figure, since accuracy rewards guessing
the common class. On severity: A0 0.400 against sklearn's 0.137
cross-validated. On domain: B 0.471, A0 0.451, sklearn 0.331.

**Five findings so far**, all pending confirmation on the held-out set:

1. **Specialisation works.** Recovering each agent's judgement from the
   call log before review, the narrow-context severity agent scores
   **73.3%** against the single agent's 60.0%.
2. **But conditionally.** The same narrowing *harms* resolution
   prediction (20% against 36.4%). Severity is judged from the report
   alone; outcome depends on signals the filtering removed.
3. **Hierarchical review initially destroyed accuracy.** The orchestrator
   overruled 47% of severity judgements and was wrong 86% of the times it
   did, systematically downgrading, because it reviewed without seeing
   the team's labelling precedents. After supplying them the override
   rate fell to 18% and the harm disappeared. The Arm B column above
   predates that fix; the complete re-run is pending.
4. **The hierarchy costs less, not more.** Arm B uses 3,731 tokens per
   episode against A0's 4,850, and 37% less API time, because each agent
   receives a narrower context.
5. **Self-consistency confidence is unusable.** For A0 and the Router,
   agreement across repeated samples of one agent was uncorrelated or
   inversely correlated with correctness — the structural argument for a
   reviewer holding a different vantage point.

## Layout

```
m0_extract.py              CSV → Postgres
m1_build_episodes.py       episode construction
m1_sklearn_baseline.py     trivial + trained-classifier arms
m1_score.py                shared scoring for every arm
m2_runner.py               the harness: all agent arms
homas_ui.py                approval interface for Arm C
analyse_override.py        orchestrator override, helped or hurt
analyse_escalations.py     the human's contribution on escalated cases
agents/                    agent definitions in TOML
episodes/episodes.jsonl    the frozen episode set
runs/                      predictions, one file per run
schema.sql                 database schema
```

`data/`, `.env`, `.venv/` and the held-out baseline predictions are
untracked.

## Status

M0 corpus · M1 episodes, scorer, baselines · M2 harness and Arm A0 ·
M3 Router and Arm B · M4 Arm C and approval interface — built.

Next: pilot, then the held-out run across all arms, then analysis.