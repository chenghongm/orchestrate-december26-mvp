# Extraction agreement

Regex and semantic extraction compared from the merged rules without a model call; cases where the semantic extractor did not run are not compared. Per-case figures are under extraction_diagnostics in extracted_constraints.jsonl.

- Rules: regex only 2, semantic only 130, shared 62; regex-vs-semantic conflicts 0
- Agreement (shared / all compared): 32.0%
- Rules in cases without semantic extraction (not compared): 0
- Cases: both_empty 349, full 43, none 94, partial 14

| Kind | Regex only | Semantic only | Shared |
|---|---|---|---|
| ad_contribution | 2 | 0 | 10 |
| allocation_restriction | 0 | 78 | 0 |
| full_budget_reservation | 0 | 0 | 10 |
| maximum_allocations | 0 | 52 | 0 |
| metric_limit | 0 | 0 | 42 |
