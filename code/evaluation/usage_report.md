# Usage report

Requests: 500

Provider: OpenAI

Model: gpt-6.2-sol

API availability: Configured

Completed model calls: 1168

Recorded call failures: 0

Concurrency: text 8; vision 2

Input tokens: 625030

Output tokens: 443612

Total tokens: 1068642 (2137.28 per request)

Pricing basis: $2 per million input tokens; $10 per million output tokens.

Cost formula: (input tokens x $2 + output tokens x $10) / 1,000,000. Cached-input discounts are not applied, so this is an upper estimate.

Estimated cost: $5.686180 ($0.011372 per request)

## All recorded calls in this evaluation directory

1 run(s) since 2026-12-13T08:19:59Z, including interrupted and discarded work: 1168 completed calls, 0 failed calls, 625030 input + 443612 output tokens, $5.686180. Source: usage_ledger.jsonl (one line per call; --fresh does not clear it).

## This process's calls by stage

| Stage | Calls | Failed | Cache hits | Failures shared or not retried | Input tokens | Output tokens | Reasoning tokens | Cached input | Slot wait s (mean / p90) | HTTP s (mean / p90) | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| evaluator_extraction | 329 | 0 | 171 | 0 | 210167 | 252528 | 144766 | 0 | 7.7 / 27.4 | 9.8 / 13.4 | $2.945614 |
| planner_interpretation | 329 | 0 | 0 | 0 | 184574 | 60850 | 38403 | 0 | 2.7 / 4.9 | 3.2 / 5.4 | $0.977648 |
| planner_creative_edit | 246 | 0 | 43 | 0 | 71862 | 49757 | 22290 | 0 | 1.9 / 3.8 | 3.5 / 4.9 | $0.641294 |
| planner_vision | 56 | 0 | 313 | 0 | 57333 | 35301 | 3389 | 36656 | 4.4 / 11.7 | 8.1 / 15.4 | $0.467676 |
| planner_creative_judge | 103 | 0 | 0 | 0 | 50744 | 28812 | 4044 | 0 | 1.7 / 3.4 | 4.1 / 6.8 | $0.389608 |
| evaluator_creative_judge | 103 | 0 | 0 | 0 | 49096 | 15408 | 2314 | 0 | 8.8 / 30.2 | 2.7 / 4.0 | $0.252272 |
| planner_creative_brief | 2 | 0 | 0 | 0 | 1254 | 956 | 298 | 0 | 3.1 / 3.5 | 6.3 / 8.4 | $0.012068 |

Cache hits are answers reused from an identical earlier or in-flight request instead of a new call. Slot wait is the time a call queued for a concurrency slot; HTTP time includes retried attempts. Reasoning and cached-input tokens are shown as the API reports them (0 when it does not); reasoning tokens are already part of the output tokens.
