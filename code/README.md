# Orchestrate MVP

Use Python 3.10 or newer. Run from the checkout with the supplied kickoff dataset.

```sh
python3 code/main.py
```

When running the extracted solution archive, use `python3 main.py --dataset /path/to/dataset --output output.csv --evaluation-dir evaluation`. The dataset is excluded from the archive.

The API is `main.run(dataset, requests_path, output_path, evaluation_dir, workers=8, case_ids=(), batch_size=50, case_retries=1, resume=True)`. Arguments representing paths are `pathlib.Path` values. The CLI writes the output CSV and produces a scorecard, JSONL traces, and a usage report.
It prints UTC-timestamped progress and warnings to stdout as they occur and mirrors them to `model_api_run.log` in the evaluation directory. The same directory contains `model_api_error.log` with warnings, errors, and run summaries. Both files identify the test type and report case completion, evaluator verdicts, and API response counts and rates. For a successful run, the final stdout line is the JSON summary. Both log files are replaced on each CLI invocation in that directory. For each workflow node, both stdout and the runtime log show `NODE START` and `NODE END` with the actual Python function name (`node`), qualified function path (`function`), node ID, scope (run, case, or interpretation group), UTC timestamp, and status. End events include duration in milliseconds. The same events are appended as they occur to `node_trace.jsonl` in the evaluation directory. A START without an END identifies work still running or interrupted before completion.
On exit, the CLI prints a function timing leaderboard and writes `node_summary.csv` in the evaluation directory. It combines completed node invocations by qualified function name, descending by cumulative duration, with calls, total, mean, maximum, succeeded, failed, and other outcomes. Other covers statuses such as skipped, fallback, and review. Parallel and nested durations overlap, so totals do not measure exclusive CPU time or overall wall time. While cases are pending, a UTC heartbeat every 15 seconds reports completed cases, interpreted request groups, and model HTTP activity. Case failures and API retries are logged when detected. To independently regenerate the scorecard from the written CSV and traces, run `python3 code/evaluation/main.py`.

## Workflow

```
python3 code/main.py [--case-ids … | --sample-size N] [--env-file .env] [--fresh] [--batch-size 50] [--case-retries 1]
  │  --env-file: local defaults via python-dotenv; exported values win. Missing file or package → exit 2.
  ▼
run_workflow
  1. select_requests     read marketing_requests.csv; group identical requests (one interpretation per group)
  2. Evidence(dataset)   read SQLite tables in 5,000-row chunks; build indexes and the dataset version hash
  3. Model()             OpenAI-compatible API if configured, otherwise Python rules only
  4. Checkpoint          .checkpoint/cases.jsonl: reuse cases with the same request, data, planner code and model;
                         .checkpoint/vision.jsonl: vision answers keyed by prompt, pictures and model
  │
  ├─► [evaluator pools] Evaluation.prefetch: each request's extraction starts at once (identical
  │       payloads share one call, at lower priority than planner calls for the shared API slots);
  │       each case is audited as soon as its published row is final
  │
  ├─► [pool] interpret_group (once per group)
  │       rules: constraint regexes + test / creative intent
  │       model: extra constraints and test_change; every quote must occur in the question or brief
  │
  └─► [pool] plan(case), in batches of --batch-size; each success is checkpointed at once
          │
          ▼
      Planner.analyze (agent.py), only evidence reported by as_of
        a. screen_candidates     metrics per (scope, ad); secondary limit; exclusion reasons;
                                 signed indivisible block → projected whole outcomes
        b. inspect_candidates    structured frame elements inside reported playback windows vs signed conditions;
                                 rules first, then a grounded model judgement when frames are verified
        c. peer checks           peer deliveries named by ID, or ads of a named peer brand / "competitors"
        d. analyze_comparisons   completed A/B tests: arms, design, attribution, copy-language check
        e. allocate_budget       rank within scope caps, ad limits, max allocations; blocks whole or not at all
        f. inspect → creative    target = first allocation, else best eligible candidate (marked unfunded);
                                 new-creative brief (peers, signed must_keep) | observed change |
                                 copy-only recommendation when the visual is unverified
        g. test → design_test    proposed A/B: varied element, fixed factors, decision rule;
                                 signed quote → cost, capacity, result date, largest feasible slot;
                                 otherwise prices in the question + historical reporting lag;
                                 test asked but nothing fundable → not_proposed with the reason
        h. assemble_case_output  allocations, metrics, creative, comparisons, evidence refs, rationale
                                 (plus a credit-claim assessment when the request credits one creative), trace
          │
          ▼
  retry failed cases (--case-retries); a case that still fails → placeholder row, full budget retained
  │
  ▼
  5. write_case_outputs  output.csv + scored_traces.jsonl (always written, including failed cases)
  6. Evaluation.finish   independent evaluator (evaluation/main.py), already running beside the planner;
                         collects the verdicts in request order (report() is the standalone equivalent)
       extract_case      regex rules + optional model extraction → merge → conflicts / unresolved / covered
       creative verdicts evaluator's own grounded model judgement of recorded, window-matched observations
                         (both checkpointed in .checkpoint/extractions.jsonl)
       audit             rebuild candidates; budget, caps, metrics, dominance, citations, comparisons,
                         test conditions, signed blocks, signed test quote, answered asks
                         → PASS / REVIEW / FAIL
                         (failed case → FAIL)
       → evaluation.md, extracted_constraints.jsonl, extraction_conflicts.jsonl, evaluation_stats.json,
         extraction_agreement.md
  7. usage_report        usage_report.md: provider, model, pricing basis, tokens, estimated cost; call ledger;
                         this process's calls by stage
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
  3. Model()             配置了 OpenAI 兼容接口就调用模型，否则只用 Python 规则
  4. Checkpoint          .checkpoint/cases.jsonl：请求、数据、规划代码和模型都没变的 case 直接复用；
                         .checkpoint/vision.jsonl：视觉回答，按提示词、图片和模型做键
  │
  ├─► [评估器线程池] Evaluation.prefetch：每个请求的抽取立即开始（相同内容只调用一次，
  │       与规划器共用 API 并发名额时优先级较低）；
  │       每个 case 的输出行一确定就立刻评估
  │
  ├─► [线程池] interpret_group（每组一次）
  │       规则：约束正则 + 测试 / 创意意图识别
  │       模型：补充约束和 test_change；每条引文都必须出现在问题或 brief 原文中
  │
  └─► [线程池] plan(case)，每批 --batch-size 个；每个成功的 case 立即写入 checkpoint
          │
          ▼
      Planner.analyze（agent.py），只用 as_of 之前已报告的证据
        a. screen_candidates     按 (scope, ad) 计算指标；检查次要指标上限；标记排除原因；
                                 签约整块预订 → 预测可得的整数结果数
        b. inspect_candidates    在已报告的播放窗口内抽帧，得到结构化的画面元素，对照签约的创意条件；
                                 先用规则，帧已核实但规则无法判定时再用有引文依据的模型判断
        c. peer checks           题目点名的同行 delivery ID，或点名的同行品牌 / "competitors" 的广告
        d. analyze_comparisons   已完成的 A/B 实验：分臂统计、设计、归因、文案语言检查
        e. allocate_budget       在 scope 上限、广告上限、最大分配数内按排名分配；整块预订只能整块买或不买
        f. inspect → creative    目标 = 第一个分配，否则取最佳合格候选（注明未获预算）；
                                 新创意 brief（参考同行、签约条件原文放入 must_keep）| 已观察到的改动 |
                                 画面无法核实时只建议改文案和 CTA
        g. test → design_test    提议的 A/B：改变的元素、固定的因素、决策规则；
                                 有签约报价 → 成本、人数容量、结果日期、最大可行档位；
                                 否则用题目里的价格 + 历史报告延迟；
                                 要求了测试但没有可投放的候选 → not_proposed 并写明原因
        h. assemble_case_output  分配、指标、创意、对比、证据引用、理由
                                 （请求把效果归功于某一个创意时，附上对该说法的评估）和 trace
          │
          ▼
  重试失败的 case（--case-retries）；仍失败 → 写占位行，不分配，保留全部预算
  │
  ▼
  5. write_case_outputs  output.csv + scored_traces.jsonl（总会写出，包括失败的 case）
  6. Evaluation.finish   独立评估器（evaluation/main.py），与规划器并行运行；
                         按请求顺序收集结论（report() 是等价的单独运行入口）
       extract_case      正则规则 + 可选模型抽取 → 合并 → 冲突 / 未解决项 / 已覆盖项
       creative verdicts 评估器自己的模型判断，只用与播放窗口一致的记录，引文必须能在记录中找到
                         （两者都存入 .checkpoint/extractions.jsonl）
       audit             独立重建候选；检查预算、上限、指标、被支配、引用、实验对比、
                         测试条件、签约整块、签约测试报价、提问是否都有回答 → PASS / REVIEW / FAIL
                         （失败的 case → FAIL）
       → evaluation.md, extracted_constraints.jsonl, extraction_conflicts.jsonl, evaluation_stats.json,
         extraction_agreement.md
  7. usage_report        usage_report.md：服务商、模型、计价依据、token 用量、估算成本；逐次调用台账；
                         本进程按阶段的调用统计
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
