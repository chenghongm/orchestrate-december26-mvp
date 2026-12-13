# Orchestrate MVP

## Setup and reproduction

Requirements: Python 3.10 or newer, and FFmpeg for video frames. The solution uses only the standard library; `python-dotenv` (in `requirements-dev.txt`) is needed only for `--env-file`.

1. Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY` and `ORCHESTRATE_MODEL`. Leave them blank to run the Python rules only, without a model.
2. Reproduce `output.csv` and the reports from the repository root:

```sh
python3 -m pip install -r code/requirements-dev.txt
python3 code/main.py --env-file .env --fresh
```

This writes `output.csv` at the root and `evaluation.md`, `usage_report.md` and `scored_traces.jsonl` to `code/evaluation/`. To get dollar costs in the usage report, also set the two price variables.

From the extracted solution archive, pass the dataset location instead: `python3 main.py --env-file .env --dataset /path/to/dataset --output output.csv --evaluation-dir evaluation`. The dataset is not in the archive.

The submitted run used `gpt-6.2-sol` through the OpenAI API, with text concurrency 8 and vision 2: 500 cases, 1,168 calls, 12.3 minutes, about $5.69 at $2 / $10 per million input / output tokens (see `evaluation/usage_report.md`).

## How completed comparisons are used

- Allocation ranks each eligible placement on its own delivery results reported by `as_of`. A comparison's arms are deliveries, so their results count for the ads they ran.
- `analyze_comparisons` reports both arms (spend, outcomes, primary and secondary metrics), what changed and what was held fixed, and whether the design isolates one change. A causal claim is made only for a verified, randomized, single-change comparison.
- A finding says whether the rollout uses an ad from the comparison, or why creative restrictions defer it. A request that credits one creative gets a "Credit claim:" assessment against these designs.
- When more evidence would change the decision, a follow-up test is proposed with one varied element, fixed factors, a decision rule, and cost and timing from the request or the signed quote.

## Cost and reproducibility

- Model answers vary between runs: interpretation of request wording, creative judgements and creative wording. Small batches showed unspent budget moving by about $100–$160 between identical runs. The evaluator's verdicts make such differences visible case by case.
- Rules without a model (blank key) are deterministic: 407 PASS and 93 REVIEW on the kickoff data.
- `--fresh` replans everything. Without it, a rerun reuses checkpointed cases and shared answers whose request, data, code and model are unchanged, so an interrupted run resumes without paying twice.

API: `main.run(dataset, requests_path, output_path, evaluation_dir, workers=8, case_ids=(), batch_size=50, case_retries=1, resume=True)`, with `pathlib.Path` arguments. The steps and output files are in the workflow below.

- Logs: progress goes to stdout and `model_api_run.log`, and warnings and errors go to `model_api_error.log`. Both are replaced on each run. The last stdout line is the JSON summary.
- Nodes: every step logs `NODE START` / `NODE END` (function, scope, status, duration) to `node_trace.jsonl`. `node_summary.csv` totals them by function; parallel durations overlap.
- Re-score a written CSV without planning: `python3 code/evaluation/main.py`.

## Workflow

```
python3 code/main.py [--case-ids … | --sample-size N] [--env-file .env] [--fresh] [--batch-size 50] [--case-retries 1]
  │  --env-file: local defaults via python-dotenv; exported values win. Missing file or package → exit 2.
  ▼
run_workflow
  1. select_requests     read marketing_requests.csv; group identical requests (one interpretation per group)
  2. Evidence(dataset)   read SQLite tables in 5,000-row chunks; build indexes and the dataset version hash
  3. Model()             OpenAI-compatible API if configured, otherwise Python rules only.
                         Shared API slots: text 8, vision 2; a freed slot goes to planner calls before
                         evaluator calls; on HTTP 429 a pool falls back to 4, then 1
  4. Checkpoint          .checkpoint/: cases.jsonl (plans), extractions.jsonl (evaluator), vision.jsonl
                         (shared answers); reused when request, data, code and model match; --fresh clears them
  │
  │  Planner and evaluator run side by side; each finished case goes straight to the evaluator.
  │
  ├──────────────── PLANNER ─────────────────────┐   ┌──────────────── EVALUATOR (evaluation/main.py) ────────┐
  │ [pool] interpret_group (once per group)      │   │ Evaluation.prefetch (at start, every request)          │
  │   rules: constraint regexes + test/creative  │   │   extract_case: regex rules + model extraction         │
  │   intent; model: extra constraints and       │   │   → merge → conflicts / unresolved / covered;          │
  │   test_change, quotes checked                │   │   identical payloads share one call                    │
  │ [pool] plan(case), batches of --batch-size   │   │                                                        │
  │   Planner.analyze (agent.py), evidence       │   │ Evaluation.submit(row, trace) ◄── each finished case   │
  │   reported by as_of only:                    │──►│   creative verdicts: own grounded judgement of the     │
  │   a. screen_candidates  metrics per (scope,  │   │     recorded observations; disputed → REVIEW           │
  │      ad); limits; signed blocks              │   │   audit: rebuild candidates; budget, caps, metrics,    │
  │   b. inspect_candidates frames vs signed     │   │     dominance, citations, comparisons, test            │
  │      conditions; rules, then grounded model  │   │     conditions, signed blocks and quotes, and each     │
  │   c. peer and reference-extract benchmarks   │   │     ask against its output (evaluation/asks.py)        │
  │   d. analyze_comparisons  arms, design,      │   │     → PASS / REVIEW / FAIL (failed case → FAIL)        │
  │      attribution, copy language              │   └────────────────────────────────────────────────────────┘
  │   e. allocate_budget  caps, limits, blocks   │
  │   f. inspect → creative  brief | observed    │   Shared answers (vision, creative text, extraction):
  │      change | copy-only when unverified      │   identical requests make one call; waiters share its
  │   g. test → design_test  proposal, signed    │   result, failures included; a key gets at most two
  │      quote, or not_proposed with the reason  │   shared attempts per run
  │   h. assemble_case_output  rationale with    │
  │      credit-claim and benchmark verdicts     │
  │   each success is checkpointed at once       │
  └──────────────────────────────────────────────┘
  retry failed cases (--case-retries); a case that still fails → placeholder row, full budget retained
  │
  ▼
  5. write_case_outputs  output.csv + scored_traces.jsonl (always written, including failed cases)
  6. Evaluation.finish   wait for the remaining audits; verdicts in request order → evaluation.md,
                         extracted_constraints.jsonl, extraction_conflicts.jsonl, evaluation_stats.json,
                         extraction_agreement.md (report() runs the same evaluation standalone)
  7. usage_report        usage_report.md: provider, model, pricing, tokens, cost; call ledger; by stage:
                         calls, cache hits, tokens, slot wait and HTTP time; concurrency fallback steps
  │
  ▼
stdout JSON summary + node timing leaderboard; runs/latest-run.json; exit 0, or 3 if any case failed
```

## 工作流程

```
python3 code/main.py [--case-ids … | --sample-size N] [--env-file .env] [--fresh] [--batch-size 50] [--case-retries 1]
  │  --env-file：用 python-dotenv 读本地默认值，已 export 的变量优先；文件或依赖缺失 → 退出码 2
  ▼
run_workflow
  1. select_requests     读 marketing_requests.csv；相同请求归为一组（每组只解析一次意图）
  2. Evidence(dataset)   按每段 5,000 行分段读 SQLite 表；逐段建立索引和数据集版本哈希
  3. Model()             配置了 OpenAI 兼容接口就调用模型，否则只用 Python 规则。
                         共享 API 并发名额：text 8、vision 2；空出的名额先给规划器、再给评估器；
                         遇到 HTTP 429 时该类名额降到 4，再降到 1
  4. Checkpoint          .checkpoint/：cases.jsonl（规划结果）、extractions.jsonl（评估器）、vision.jsonl
                         （共享回答）；请求、数据、代码和模型都没变才复用；--fresh 全部清空
  │
  │  规划器和评估器并行运行；每个 case 规划完成就立刻交给评估器。
  │
  ├──────────────── 规划器 ──────────────────────┐   ┌──────────────── 评估器（evaluation/main.py）───────────┐
  │ [线程池] interpret_group（每组一次）          │   │ Evaluation.prefetch（开始时，对每个请求）              │
  │   规则：约束正则 + 测试 / 创意意图；         │   │   extract_case：正则规则 + 模型抽取                    │
  │   模型：补充约束和 test_change，引文要核对   │   │   → 合并 → 冲突 / 未解决 / 已覆盖；                    │
  │ [线程池] plan(case)，每批 --batch-size 个    │   │   内容相同的请求只调用一次                             │
  │   Planner.analyze（agent.py），只用 as_of    │   │                                                        │
  │   之前已报告的证据：                         │   │ Evaluation.submit(row, trace) ◄── 每个完成的 case      │
  │   a. screen_candidates  按 (scope, ad) 算    │──►│   创意结论：评估器自己对已记录观察做有引文依据的判断；│
  │      指标；各类上限；签约整块                │   │     与规划器结论不一致 → REVIEW                        │
  │   b. inspect_candidates  画面对照签约条件；  │   │   audit：独立重建候选；预算、上限、指标、被支配、      │
  │      先规则，再有引文依据的模型判断          │   │     引用、实验对比、测试条件、签约整块和报价，         │
  │   c. 同行与 reference extract 的 benchmark   │   │     并逐项核对每个要求与对应输出（evaluation/asks.py） │
  │   d. analyze_comparisons  分臂、设计、归因、 │   │     → PASS / REVIEW / FAIL（失败的 case → FAIL）       │
  │      文案语言                                │   └────────────────────────────────────────────────────────┘
  │   e. allocate_budget  上限、限制、整块预订   │
  │   f. inspect → creative  brief | 已观察到的  │   共享回答（视觉、创意文本、语义抽取）：
  │      改动 | 画面未核实时只改文案             │   相同请求只调用一次；等待者共享结果（包括失败）；
  │   g. test → design_test  提议测试、签约报价，│   同一请求每次运行最多两轮共享尝试
  │      或 not_proposed 并写明原因              │
  │   h. assemble_case_output  理由中含归功说法  │
  │      评估和 benchmark 判断                   │
  │   每个成功的 case 立即写入 checkpoint        │
  └──────────────────────────────────────────────┘
  重试失败的 case（--case-retries）；仍失败 → 写占位行，不分配，保留全部预算
  │
  ▼
  5. write_case_outputs  output.csv + scored_traces.jsonl（总会写出，包括失败的 case）
  6. Evaluation.finish   等剩余的评估完成；按请求顺序输出结论 → evaluation.md、
                         extracted_constraints.jsonl、extraction_conflicts.jsonl、evaluation_stats.json、
                         extraction_agreement.md（report() 是单独运行同样评估的入口）
  7. usage_report        usage_report.md：服务商、模型、计价、token、成本；逐次调用台账；按阶段统计
                         调用、缓存命中、token、排队时间和 HTTP 耗时；并发降级记录
  │
  ▼
stdout 输出 JSON 摘要 + 节点耗时排行；更新 runs/latest-run.json；退出码 0，有失败 case 时为 3
```

## Resuming, failures and batching

| Situation | What happens |
|---|---|
| Rerun after an interruption or failure | Cases with the same request, dataset version (tables, campaign briefs and media bytes), planner code and model settings are reused from `.checkpoint/`; saved extractions likewise |
| A case finished but one of its model calls failed | Written to the CSV, not checkpointed, planned again next run |
| A case still fails after `--case-retries` | Placeholder row (no allocation, full budget retained), FAIL verdict, exit status 3 |
| `--fresh` | Discard the checkpoint (plans, extractions and saved vision answers) and plan every case again |
| The same asset and window inspected by several cases | One vision call: the prompt does not depend on the request, and concurrent cases wait for the call in flight. Only answers that pass frame screening are saved |
| A shared call fails (vision, creative text or the evaluator's extraction) | The cases already waiting get the failure at once instead of repeating the retries one after another. A later case starts one new shared attempt; after two failed attempts the request is answered as failed without another call |
| Subset run | Uses a new directory each time; pass the same `--evaluation-dir` to resume it |

Keep `.checkpoint/` out of `code.zip`. Evidence indexes stay in memory once built. The code part of the key is `PLANNER_FILES` / `EXTRACTION_FILES` in checkpoint.py; a test fails if either misses a module its entry points import.

usage_report.md has two scopes:

| Scope | Covers | Source |
|---|---|---|
| Totals (Completed model calls … Estimated cost) | Results in this output: this process's calls, plus the usage recorded with each reused plan, shared interpretation (counted once) and extraction | Model calls in this process + `model_usage` saved with each checkpointed result |
| All recorded calls in this evaluation directory | Every completed and failed call of every run, including work before an interruption and results later discarded | `.checkpoint/usage_ledger.jsonl`, one line per call; `--fresh` does not clear it |
| This process's calls by stage | Calls, failures, cache hits and tokens per stage (`planner_interpretation`, `planner_vision`, `planner_creative_judge`, `planner_creative_edit`, `planner_creative_brief`, `evaluator_extraction`, `evaluator_creative_judge`), with reasoning and cached-input tokens when the API reports them, slot wait and HTTP time (mean / p90) | The `stage`, `wait_ms`, `http_ms` and `http_attempts` fields of this run's ledger lines, and the shared caches' counters |

## Model configuration

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY`, `ORCHESTRATE_MODEL` | Enable the model; leave blank for Python rules only |
| `OPENAI_BASE_URL` | Optional OpenAI-compatible endpoint |
| `ORCHESTRATE_TEXT_CONCURRENCY`, `ORCHESTRATE_VISION_CONCURRENCY` | Concurrent text and image calls, shared by the planner and the evaluator (defaults 8 and 2). On HTTP 429 a pool falls back to 4, then to 1, for the rest of the run; a burst of 429s from calls already in flight lowers it one step. usage_report.md shows the steps taken |
| `ORCHESTRATE_STAGE_PRIORITY` | `on` (default): a freed slot goes to a waiting planner call before an evaluator call; `off`: first come, first served |
| `ORCHESTRATE_INPUT_USD_PER_MILLION`, `ORCHESTRATE_OUTPUT_USD_PER_MILLION` | Token prices for usage_report.md |

- Install FFmpeg for MP4 frame inspection on image-capable endpoints.
- The cost is an upper estimate: every prompt token is billed at the input price, with no cached-input discount.
- A custom endpoint host is not printed in the report.
- Model runs can differ between runs in interpretations and creative wording.

## Evidence and evaluation

Verdicts: **FAIL** = a verified violation · **REVIEW** = missing evidence or an unresolved requirement · **PASS** = the evidence supports the decision.

Key calculations:

```
allocation         observed cost per outcome is treated as constant per extra dollar;
                   capacity in outcomes is converted to dollars at that cost
signed block       projected outcomes = floor(block price × historical outcomes / historical spend)
                   bought whole at the signed price, or not at all
test cost          2 × media per arm + one-time setup   (or the slot's quoted total)
test result date   start + ceil(required per arm / assigned per day) + review days
test slot          largest slot that fits budget left after rollout, capacity, and result deadline
```

The evaluator does not treat these as unresolved rollout rules; it checks them instead:

- the brief's Primary metric and Qualifying outcome entries, and rate definitions (measurement definitions)
- "book at most one complete block at its signed amount" (signed block records)
- the secondary limit restated in words with no number (structured threshold)
- conditions on a follow-up test, such as a settled count of zero (proposed tests)
- signed test quote wording in a test sentence (the cited quote is recomputed)
- holding budget from a candidate with no settled outcome or safety evidence (justified)

Rules that are easy to get wrong:

- An attribution claim needs a causal verb. "Alone" and "solely" only strengthen one, and "attributed install" or "attribution window" are measurement terms.
- "Test drive" and reviews of a finished A/B report do not request a new test.
- "Recommend a follow-up test for ad_X only if the current cohort has a settled count of zero": the test is proposed for ad_X, and only when ad_X's cohort in the eligible scopes has a settled zero at the cutoff. A pending report is not zero, another region's cohort does not count, and a funded ad does not stand in. Otherwise the comparison is `not_proposed` with the reason and the cited report. "Only if" is a necessary condition, not an obligation: the evaluator fails a proposal made without the condition and a substitute ad's test while the condition is unmet, sends a substitute to REVIEW when it holds, and accepts declining the test even when the count is zero.
- A model judgement of creative counts only if every quote it relies on appears in the recorded observations or copy.
- Frame observations are structured: the model returns typed elements per frame (`kind` from a fixed list, a short `description`, verbatim on-screen `text`), and the published description is built from those fields only. Descriptions with quotation marks, effects, causes, results or judgements, and any field that refers to the experiment itself (arms, treatment or control), are dropped; nothing is kept if no element survives. `price_visible` is true, false (no price in any frame) or unknown.
- The vision prompt is the same for every request: it asks for at most 8 elements per frame, most prominent first, from a fixed list of creative elements, and carries no request wording, so one observation serves every case that inspects the same asset and window. Request-specific judgements are made later on the recorded observation.
- Each ask is checked against the output it calls for (evaluation/asks.py). A missing answer goes to REVIEW; an answer that contradicts the ask or the records fails:

  | Ask | Answered by | Fails when |
  |---|---|---|
  | "propose / suggest / design a … test", "how would you test …", "give a clean comparison if needed" | a `proposed` comparison, or `not_proposed` with a reason that a request condition or an unfunded plan explains ("if needed": only when a completed comparison changed more than one element) | — |
  | "… test on the rollout-ready creative", "for the eligible edit" | the proposed test's base ad | it receives no rollout spend |
  | "a single creative edit", "controlled next test", "clean … test" | the proposed test's `varied` | it names more or fewer than one element |
  | "Keep the currently approved cue, audience, … fixed" | the proposed test's `held_fixed` | (REVIEW when a named factor is missing) |
  | "Assess a separate test slot in Northeast" | the proposed test's scope | the scope is in another region ("Dallas" names Dallas–Fort Worth) |
  | "a text-only A/B test" | the proposed test's `varied` | it names a visual element or no text element |
  | "the deck credits one creative …" | a "Credit claim:" rationale sentence naming each completed comparison, or saying the credit is unverified when there is none | a named comparison is said to isolate a change its design does not |
  | "a brief for one new still-image ad", "if design creates a new still" | a creative recommendation with a `brief` (format, headline, copy) | the format differs from the one asked for |
  | "say what should stay" | the brief's `must_keep` | a term is not in a current signed record for the ad |
  | "Use delivery_X as the reference extract", "usable benchmark", "Can we use Brand to set an engagement target" | citation of the delivery and a "delivery_X is compatible / unsuitable as a performance benchmark" sentence | "compatible" without a settled report of the client's outcome from a scope the request can use |
  | "Suggest one idea from the peer creative and cite the detail" | a recommendation that cites the peer and quotes its detail | the quote is not in the peer's copy or its recorded observation |

- A requested test with nothing fundable is declined as `not_proposed`: there is no rollout-ready control. A named client delivery (for example a past campaign in a scope the request cannot fund) gets a benchmark verdict from its scope eligibility and settled outcome reports.

Standalone evaluator:

```sh
python3 code/evaluation/main.py                                 # offline: rules only
python3 code/evaluation/main.py --semantic --env-file .env      # adds model extraction
python3 code/tests/semantic_fixtures.py [--env-file .env]       # annotated extraction fixtures
```

The conflict-only review count in `evaluation_stats.json` compares each verdict with a rules-only replay. `extraction_agreement.md` (and `extraction_agreement` in the stats) counts merged rules found by regex only, by the semantic extractor only, and by both, plus regex-vs-semantic conflicts, overall and by rule kind; agreement = shared / all compared. It is computed from the merged rules without a model call, and cases without semantic extraction are reported as not compared.

## Quick case runs

Choose one mode from the repository root. Add `--env-file .env` to use the local model settings.

```sh
python3 code/main.py --sample-size 10 --selection random --seed 42
python3 code/main.py --sample-size 20 --selection sequential
python3 code/main.py --case-ids case_526 case_37
```

Random sampling is without replacement. Omit the seed for a fresh sample, or omit `--selection` to use random selection by default. Sequential selection takes the first N rows of the request CSV. Explicit IDs run in the supplied order. By default, each subset run writes its CSV, reports, and UTC runtime log into a UTC-timestamped directory such as `runs/sample-2026-12-12T20-25-22.770000Z/`. The selected IDs and output path are printed to stdout. To use a specific directory, pass `--evaluation-dir`. A run without selection flags still processes the full request file.

Each CLI launch updates `runs/latest-run.json` in the current working directory with absolute paths to both logs, the node trace, the node summary, and the output CSV. Run from the repository root to share that index across terminals. In VS Code, open this file by path if Git-ignored directories are hidden from Search or Explorer. The index points to the latest launched run and older subset logs remain in their own directories.

## Smoke runs

```sh
python3 code/main.py --requests dataset/sample_marketing_requests.csv --case case_01 --output /tmp/orchestrate-sample/output.csv --evaluation-dir /tmp/orchestrate-sample
python3 code/main.py --case case_37 --case case_526 --output /tmp/orchestrate-duplicates/output.csv --evaluation-dir /tmp/orchestrate-duplicates
```

## Offline smoke tests and local environment

For local development, copy `.env.example` to the Git-ignored `.env`, fill in local settings, and opt in to `python-dotenv`:

```sh
python3 -m pip install -r code/requirements-dev.txt
cp -n .env.example .env
python3 code/main.py --env-file .env
```

Existing environment variables take precedence over values in the local file, including explicitly exported empty values. Without python-dotenv installed, or when the file does not exist, both `code/main.py` and `code/evaluation/main.py` stop with exit status 2 before any model call. For delivery, CI, and deployment, supply configuration through exported environment variables or the runtime's secret injection and run without `--env-file`. That route uses the standard library and never loads a local file. The archive contains only the template and the optional development dependency manifest.

Run the offline smoke test from the repository root. It explicitly disables live model calls for the workflow runs and mocks the HTTP 429 transport. The scored run inside the test writes to a temporary directory. The rules-only run is expected to produce PASS and REVIEW verdicts and no FAIL (407 PASS and 93 REVIEW on the kickoff data).

```sh
python3 code/tests/smoke_test.py > code/evaluation/smoke_test_results.txt 2>&1
```

For an extracted archive, set `ORCHESTRATE_TEST_DATASET` to the full path of the kickoff dataset and run `python3 tests/smoke_test.py`.
