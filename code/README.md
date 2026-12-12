# Orchestrate MVP

Use Python 3.10 or newer. Run from the checkout with the supplied kickoff dataset.

```sh
python3 code/main.py
```

When running the extracted solution archive, use `python3 main.py --dataset /path/to/dataset --output output.csv --evaluation-dir evaluation`. The dataset is excluded from the archive.

The API is `main.run(dataset, requests_path, output_path, evaluation_dir, workers=8, case_ids=())`. Arguments representing paths are `pathlib.Path` values. The CLI writes the output CSV and produces a scorecard, JSONL traces, and a usage report. To independently regenerate the scorecard from the written CSV and traces, run `python3 code/evaluation/main.py`.

## Model configuration

The default run uses Python rules only. Configure an OpenAI-compatible endpoint by populating `OPENAI_API_KEY`, `ORCHESTRATE_MODEL`, and optionally `OPENAI_BASE_URL`. For image-capable endpoints, install FFmpeg to enable bounded MP4 frame inspection when a relevant time range is available. `ORCHESTRATE_TEXT_CONCURRENCY` and `ORCHESTRATE_VISION_CONCURRENCY` control model concurrency. Set `ORCHESTRATE_INPUT_USD_PER_MILLION` and `ORCHESTRATE_OUTPUT_USD_PER_MILLION` to the model's token prices to calculate costs. The authenticated path may produce different interpretations and creative suggestions between runs.

## Evidence and evaluation

The planner joins case scopes, deliveries, and selected report snapshots. Every comparison keeps its arms separate and uses summed counts where the selected report definitions and windows are compatible. Retrieval and metric computation are cached separately. Exact duplicate requests share interpretation work while decisions and citations retain their original case IDs. Allocation uses observed efficiency as a constant marginal return approximation and available capacity is converted using historical cost per outcome.

The evaluator reloads the evidence and recalculates funded metrics and limits. It flags cases that require qualitative review, including every case on a rules-only run. The MVP includes lexical interpretation and test pricing rules for common patterns. It does not comprehensively resolve natural-language restrictions, fixed or mutually exclusive rollout options, partial-window bounds, test delivery and settlement deadlines, peer benchmarks, or all image and video eligibility checks. Comparisons with heterogeneous records or uncertain overlap need review. Treat the generated CSV as an MVP run pending that review.

## Smoke runs

```sh
python3 code/main.py --requests dataset/sample_marketing_requests.csv --case case_01 --output /tmp/orchestrate-sample/output.csv --evaluation-dir /tmp/orchestrate-sample
python3 code/main.py --case case_37 --case case_526 --output /tmp/orchestrate-duplicates/output.csv --evaluation-dir /tmp/orchestrate-duplicates
```

## Offline smoke tests and local environment

The repository supplies `.env.example`. Copy it to `.env` if a local file does not already exist, then set the values for your endpoint. Git ignores `.env`. The Python process reads environment variables from its process environment, so export the local configuration before running the model-backed workflow.

```sh
cp -n .env.example .env
set -a
. ./.env
set +a
python3 code/main.py
```

Run the offline smoke test from the repository root. It explicitly disables live model calls for the workflow runs and mocks the HTTP 429 transport. The scored run inside the test writes to a temporary directory. All 500 rules-only verdicts are expected to be `REVIEW`.

```sh
python3 code/tests/smoke_test.py > code/evaluation/smoke_test_results.txt 2>&1
```

For an extracted archive, set `ORCHESTRATE_TEST_DATASET` to the full path of the kickoff dataset and run `python3 tests/smoke_test.py`.
