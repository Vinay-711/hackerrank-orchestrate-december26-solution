# Are the Campaigns Working?

A Python campaign planner for [HackerRank Orchestrate, December 2026](https://www.hackerrank.com/contests/hackerrank-orchestrate-december26/challenges/are-the-campaigns-working). The planner combines model interpretations with dated evidence, deterministic calculations and a constrained allocation solver. Each plan carries its own evidence references and a separate evaluator verdict.

## Project layout

- [campaign](code/campaign) contains evidence retrieval, reporting cutoffs, eligibility checks, budget allocation and verification.
- [campaign/ai](code/campaign/ai) contains the model interfaces, tool contracts, media checks and output rendering.
- [audit](code/audit) contains the evaluator, offline replay support and recovery tools.
- [tests](code/tests) covers the solver, model contracts, ledger, recovery and release checks.

## Run tests

Use Python 3.12, Make, FFmpeg and ffprobe. Place the complete original [challenge dataset](https://github.com/interviewstreet/hackerrank-orchestrate-december26) in `dataset/` beside `code/`, including the original media files. Run from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r code/dev.txt
mkdir -p code/reports
.venv/bin/python -B code/research/profiles/taxonomy.py
make -C code media
(cd code && ../.venv/bin/python -B -m audit.benchmark)
make -C code test
make -C code lint
```

The taxonomy and benchmark steps generate local test inputs. The tests use no paid inference. Commands with `--execute` can incur provider charges.

## Replay the submitted run

Exact offline replay also requires the private `evaluation/traces/` directory from the submitted code archive. Place it under `code/evaluation/`. Use a fresh destination for each replay.

```sh
cd code
../.venv/bin/python -B -m campaign.batch --offline-production evaluation/traces --destination ../reproduced
../.venv/bin/python -B -m audit.samples --evaluate-batch ../reproduced
```

The replay reads saved model stages, queries the supplied databases again and runs the solver. The generated CSV is written to `reproduced/output.csv`. The evaluator flags uncertain interpretations and creative clearance for review. The submitted run produced 500 plans with 126 PASS and 374 REVIEW verdicts from the local evaluator. HackerRank scoring is separate.

The dataset, saved responses, spending ledgers, transcript and generated submission files stay outside version control.
