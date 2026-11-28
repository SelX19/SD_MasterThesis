# SD_MasterThesis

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
whether a human approves low-confidence decisions.

### Configurations compared

| Arm | Structure | Confidence from | Human |
|---|---|---|---|
| `trivial` | always the majority class | — | no |
| `sklearn` | TF-IDF + logistic regression | class probability | no |
| `A0` | one agent, no delegation | self-consistency over k samples | no |
| `B` | Router → 4 domain orchestrators → functional agents | agent/orchestrator agreement | no |
| `C` | identical to B | agent/orchestrator agreement | approves below threshold |

`A0 → B` isolates the effect of hierarchy. `B → C` isolates the effect of
the human, since both use identical agent definitions and differ only in
whether the escalation gate is active.

## Corpus

Atlassian's public Sourcetree for Windows Jira tracker, via Kaggle
(`cesaranasco/jira-dataset`), data through early 2024.

**1,000 unique issues.** The published file contains 49,000 rows, but each
issue is replicated 49 times, differing only in `Last Viewed`. Five
further data-quality defects are documented in the thesis notes.

Labels used, with the accuracy of always guessing the commonest class:

| Label | Labelled | Classes | Baseline |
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
agent's answer is scored against them.

- Shown: summary, description, type, reporter, date, attachment flag, the
  valid label sets, and 20 reference examples
- Hidden: severity, component, domain, resolution class
- Reference examples are time-truncated — each must have been *resolved*
  before the target issue was *created*, so nothing from after the
  decision point can leak in

**75 episodes: 15 development, 60 held-out.** Disjoint issues, asserted in
code. Development episodes are used freely while building. The held-out
set is run once, when the system is finished; those numbers go in the
results chapter. Tuning on the episodes you report would invalidate them.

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
   └─ m2_runner.py             agent arms (A0, B, C)
            ▼
     runs/*.jsonl  +  Postgres: runs, agent_calls
            │  m1_score.py     accuracy, kappa, macro-F1, calibration
            ▼
     Postgres: results
```

Only `m2_runner.py` makes API calls.

## Setup

Requires PostgreSQL 16 and Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas sqlalchemy "psycopg[binary]" scikit-learn \
            google-genai python-dotenv

createdb homas

cat > .env <<'EOF'
GEMINI_API_KEY=your-key
DATABASE_URL=postgresql+psycopg://youruser@localhost:5432/homas
EOF
```

Download `GFG_FINAL.csv` from Kaggle into `data/`.

## Reproducing

```bash
python m0_extract.py --csv data/GFG_FINAL.csv        # corpus
python m1_build_episodes.py                          # episodes (seeded)
python m1_sklearn_baseline.py                        # baselines
python m2_runner.py --arm A0 --split dev             # an agent arm
python m1_score.py --predictions runs/A0_dev_r1.jsonl --split dev
```

Add `--dry-run` to the first two to inspect without writing.

## Model

`models/gemini-3.5-flash-lite`, pinned and recorded against every run.

Gemma 4 31B was benchmarked and rejected: 146 s per call against 3 s,
with repeated 503 responses, despite a 14,400/day quota against 500. A
quota that cannot be consumed in the available time is not usable
capacity. Measured cost is roughly 1,013 input and 33 output tokens per
call.

## Results so far

Arm A0 on the development set (15 episodes, 75 calls, zero parse
failures):

| Label | Accuracy | Baseline | A0 kappa | Classifier kappa |
|---|---|---|---|---|
| severity | 73.3% | 33.3% | **0.600** | 0.137 |
| component | 46.7% | 26.7% | 0.333 | 0.294 |
| domain | 53.3% | 26.7% | 0.360 | — |
| resolution_class | 18.2% | 27.3% | **−0.112** | 0.501 |

Severity is the strongest result: the language model recovers signal that
bag-of-words cannot, on the label the classifier handled worst.
Resolution outcome runs the other way, with the classifier well ahead —
a comparison only visible because a trained baseline was included.

Development-set figures on 15 episodes. Held-out results are the
reportable ones.

## Layout

```
m0_extract.py              CSV → Postgres
m1_build_episodes.py       episode construction
m1_sklearn_baseline.py     trivial + trained-classifier arms
m1_score.py                shared scoring for every arm
m2_runner.py               the harness
episodes/episodes.jsonl    the frozen episode set
runs/                      predictions, one file per run
schema.sql                 database schema
```

`data/`, `.env`, `.venv/` and the held-out baseline predictions are
untracked.

## Status

M0 corpus · M1 episodes, scorer, baselines · M2 harness and Arm A0 — done.
M3 Router and Arm B — in progress.