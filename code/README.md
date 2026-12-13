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
  4. Checkpoint          .checkpoint/cases.jsonl: reuse cases with the same request, data, planner code and model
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
        b. inspect_candidates    frames inside reported playback windows vs signed creative conditions;
                                 rules first, then a grounded model judgement when frames are verified
        c. peer checks           peer deliveries named by ID, or ads of a named peer brand / "competitors"
        d. analyze_comparisons   completed A/B tests: arms, design, attribution, copy-language check
        e. allocate_budget       rank within scope caps, ad limits, max allocations; blocks whole or not at all
        f. inspect → creative    target = first allocation, else best eligible candidate (marked unfunded);
                                 new-creative brief (peers, signed must_keep) | observed change |
                                 copy-only recommendation when the visual is unverified
        g. test → design_test    proposed A/B: varied element, fixed factors, decision rule;
                                 signed quote → cost, capacity, result date, largest feasible slot;
                                 otherwise prices in the question + historical reporting lag
        h. assemble_case_output  allocations, metrics, creative, comparisons, evidence refs, rationale, trace
          │
          ▼
  retry failed cases (--case-retries); a case that still fails → placeholder row, full budget retained
  │
  ▼
  5. write_case_outputs  output.csv + scored_traces.jsonl (always written, including failed cases)
  6. report()            independent evaluator (evaluation/main.py)
       extract_case      regex rules + optional model extraction → merge → conflicts / unresolved / covered
       creative verdicts evaluator's own grounded model judgement of recorded, window-matched observations
                         (both checkpointed in .checkpoint/extractions.jsonl)
       audit             rebuild candidates; budget, caps, metrics, dominance, citations, comparisons,
                         test conditions, signed blocks, signed test quote → PASS / REVIEW / FAIL
                         (failed case → FAIL)
       → evaluation.md, extracted_constraints.jsonl, extraction_conflicts.jsonl, evaluation_stats.json
  7. usage_report        usage_report.md: provider, model, pricing basis, tokens, estimated cost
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
  4. Checkpoint          .checkpoint/cases.jsonl：请求、数据、规划代码和模型都没变的 case 直接复用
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
        b. inspect_candidates    在已报告的播放窗口内抽帧，对照签约的创意条件；
                                 先用规则，帧已核实但规则无法判定时再用有引文依据的模型判断
        c. peer checks           题目点名的同行 delivery ID，或点名的同行品牌 / "competitors" 的广告
        d. analyze_comparisons   已完成的 A/B 实验：分臂统计、设计、归因、文案语言检查
        e. allocate_budget       在 scope 上限、广告上限、最大分配数内按排名分配；整块预订只能整块买或不买
        f. inspect → creative    目标 = 第一个分配，否则取最佳合格候选（注明未获预算）；
                                 新创意 brief（参考同行、签约条件原文放入 must_keep）| 已观察到的改动 |
                                 画面无法核实时只建议改文案和 CTA
        g. test → design_test    提议的 A/B：改变的元素、固定的因素、决策规则；
                                 有签约报价 → 成本、人数容量、结果日期、最大可行档位；
                                 否则用题目里的价格 + 历史报告延迟
        h. assemble_case_output  分配、指标、创意、对比、证据引用、理由和 trace
          │
          ▼
  重试失败的 case（--case-retries）；仍失败 → 写占位行，不分配，保留全部预算
  │
  ▼
  5. write_case_outputs  output.csv + scored_traces.jsonl（总会写出，包括失败的 case）
  6. report()            独立评估器（evaluation/main.py）
       extract_case      正则规则 + 可选模型抽取 → 合并 → 冲突 / 未解决项 / 已覆盖项
       creative verdicts 评估器自己的模型判断，只用与播放窗口一致的记录，引文必须能在记录中找到
                         （两者都存入 .checkpoint/extractions.jsonl）
       audit             独立重建候选；检查预算、上限、指标、被支配、引用、实验对比、
                         测试条件、签约整块、签约测试报价 → PASS / REVIEW / FAIL
                         （失败的 case → FAIL）
       → evaluation.md, extracted_constraints.jsonl, extraction_conflicts.jsonl, evaluation_stats.json
  7. usage_report        usage_report.md：服务商、模型、计价依据、token 用量、估算成本
  │
  ▼
stdout 输出 JSON 摘要 + 节点耗时排行；更新 runs/latest-run.json；退出码 0，有失败 case 时为 3
```

## Resuming, failures and batching

Each finished case is appended to `.checkpoint/cases.jsonl` in the evaluation directory as soon as it completes. Rerun the same command after an interruption or a failed run: cases whose request, dataset version, planner code and model settings are unchanged are reused and not planned again, and only the rest are processed. Semantic extractions made by the evaluator are saved the same way in `.checkpoint/extractions.jsonl`. A case that finished while one of its model calls failed is written to the CSV but not checkpointed, so the next run plans it again. Pass `--fresh` to discard the checkpoint and plan every case again. Subset runs without `--evaluation-dir` use a new directory each time, so pass the same `--evaluation-dir` to resume one. Keep `.checkpoint/` out of `code.zip`.

A case that raises an error is retried within the run (`--case-retries`, default 1). If it still fails, the run continues and writes a placeholder row for it that allocates nothing and retains the full budget. The evaluator gives that case a FAIL verdict, the CLI exits with status 3, and the next run retries only the failed cases.

Requests are planned in batches of `--batch-size` cases (default 50). The evidence tables are read from SQLite in chunks of 5,000 rows, and the lookup indexes and dataset version hash are built one chunk at a time. The indexes themselves remain in memory.

## Model configuration

The default run uses Python rules only. Configure an OpenAI-compatible endpoint by populating `OPENAI_API_KEY`, `ORCHESTRATE_MODEL`, and optionally `OPENAI_BASE_URL`. For image-capable endpoints, install FFmpeg to enable bounded MP4 frame inspection when a relevant time range is available. `ORCHESTRATE_TEXT_CONCURRENCY` and `ORCHESTRATE_VISION_CONCURRENCY` control model concurrency. Set `ORCHESTRATE_INPUT_USD_PER_MILLION` and `ORCHESTRATE_OUTPUT_USD_PER_MILLION` to the model's token prices to calculate costs. usage_report.md names the provider (from the `OPENAI_BASE_URL` host; a custom host is not printed), the model, the pricing basis and the cost formula. All prompt tokens are billed at the input price, so the cost is an upper estimate when the provider discounts cached input. The authenticated path may produce different interpretations and creative suggestions between runs.

## Evidence and evaluation

The planner joins case scopes, deliveries, and selected report snapshots. Every comparison keeps its arms separate and uses summed counts where the selected report definitions and windows are compatible. Retrieval and metric computation are cached separately. Exact duplicate requests share interpretation work while decisions and citations retain their original case IDs. Allocation uses observed efficiency as a constant marginal return approximation and available capacity is converted using historical cost per outcome. A signed indivisible booking (an ad limit quoted as a full block price with no partial placement) is bought whole at its signed price or not at all. Blocks are ranked by projected whole outcomes, floor(block price x historical qualifying outcomes / historical spend), and the projection is published as the candidate's forecast.

The evaluator reconstructs candidates from the request, brief, and cutoff-eligible evidence. It checks funded metrics, fulfillment capacity, whether any retained budget could have been used, and whether a feasible alternative dominates a funded placement. It assigns FAIL to verified violations, REVIEW to missing evidence or unresolved requirements, and PASS when the available evidence supports the decision. Creative sign-off, unfamiliar natural-language restrictions, and comparisons with uncertain measurement overlap may require review.

Wording that is not a rollout constraint is accounted for instead of sent to review: the brief's Primary metric and Qualifying outcome entries and request sentences that define how an audited rate is computed are measurement definitions, checked through the reports' own measurement definitions. "Book at most one complete block at its signed amount" is verified against the current signed indivisible booking records, including which block projects the most whole outcomes. Sentences that name the request's own secondary limit in words, such as "check the returns ceiling", with no number and no other obligation, restate the structured threshold the audit already applies. A condition on a follow-up test, such as a settled count of zero, is checked against the proposed tests. Holding budget from a candidate without settled outcome or safety evidence is treated as justified. These items are listed under `covered` and `test_conditions` in extracted_constraints.jsonl.

The evaluator checks the relevance, arms, findings, and attribution of cutoff-eligible comparisons. Only causal verbs count as an attribution claim; "alone" or "solely" strengthen a claim but do not make one, and "attributed install" or "attribution window" are measurement terms. A separate semantic extraction runs when a model is configured. The standalone evaluator defaults to offline operation. Pass --semantic and optionally --env-file .env to enable model extraction. Python merges equivalent rules and retains disagreements for review. The run directory includes extracted_constraints.jsonl, extraction_conflicts.jsonl, and evaluation_stats.json alongside the existing case verdict table. The conflict-only review count compares the verdict to a Python-only replay using the regex fallback plus undisputed rules.

A proposed test is priced from the current signed limit record for the tested ad and scope when one quotes the slot: both arms' media plus any one-time setup (or a slot's total), compared with the budget left after the rollout. The result date is the quoted start date plus full delivery days (recipients required per arm divided by the daily assignment rate, rounded up) plus the quoted review days, compared with the result date the request names, or the decision deadline when it names none. Available recipients per arm must cover the requirement. When a record quotes several mutually exclusive slots, the largest slot that fits all three is chosen; when none fits, `needed_to_run` lists the budget, recipients or days each slot lacks. The evaluator rechecks this independently: the cited record must be the current one, every figure must appear in it, the deadline must appear in the request, and cost, result date and slot choice are recomputed. Signed quote wording in a test sentence is then not sent to review as a rollout rule. "Test drive" outcomes and reviews of a finished A/B report do not request a new test.

A request for a new creative ("a brief for one new still-image ad", "if design creates a new still") gets a production brief: format, scene, headline, copy, CTA and the client or peer detail it borrows, with its source IDs. Peer ads of the same campaign are retrieved when the request names the peer brand. Signed placement conditions for the target placement are carried verbatim under `must_keep`. Without a model the brief keeps only exact catalog facts and leaves the scene empty. When no placement is funded, the creative recommendation targets the best eligible candidate, states that it is not funded and recommends no spend; when its visual cannot be verified, the recommendation is limited to copy and CTA and marked `visual_status: unverified`. For completed comparisons whose arms differ in caption language, a language check compares each arm's copy language (by script and stopwords) with its audience language setting.

When a signed creative condition cannot be settled by rules and every examined frame observation is verified, a model may judge it; the judgement counts only if every quote it relies on appears in the recorded observations or catalog copy. The evaluator asks its own question of the model, accepts planner observations only when they cover exactly the cutoff-eligible playback windows of the delivered asset, and applies the same grounding rule.

Creative screening runs before allocation where signed placement terms or the requested comparison depend on the asset. Video inspection uses the delivery's reported playback windows and multiple timestamped frames. Existing offline observations for exact windows are matched to the asset checksum. Missing windows, unpublished source evidence, and unresolved visual approval conditions are recorded explicitly. Comparison attribution follows the delivered asset, caption, CTA, scopes, and recorded assignment.

Run the independently annotated semantic fixtures with python3 code/tests/semantic_fixtures.py. Add --env-file .env to test the configured semantic extractor against the same expected requirements.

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
