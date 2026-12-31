# Data

IBM HR Attrition data (1,470 fictional employees) enriched by the system described in the paper. No real person is described.

| File | Content |
|---|---|
| `enriched/enriched.csv` | The table locked for the official run: 32 source columns and 5 derived columns |
| `enriched/enriched_full.csv` | The same table plus the 10 approved domain features (47 columns) |
| `enriched/feature_spec.json` | Name, formula, and source columns of each domain feature |
| `enriched/external_context.json` | O\*NET context for the 11 department-role pairs: competencies, related occupations, training types, education, growth |
| `enriched/manifest.json` | SHA-256 hashes and the approval record |
| `onet_matches_v1.json` | O\*NET occupation code per department-role pair, set by the researcher |

## Added columns

| Column | Definition |
|---|---|
| `career_phase` | `TotalWorkingYears`: 0-5, 6-30, or 31-40 |
| `performance_achievement_index` | `high`: `PerformanceRating` 4 and `JobInvolvement` at least 3; `low`: rating 3 and involvement at most 2; otherwise `medium` |
| `work_flexibility_index` | `high`: `WorkLifeBalance` at least 3, no overtime, and no frequent travel; `low`: balance at most 2 with overtime or frequent travel; otherwise `medium` |
| `training_gap` | Median `TrainingTimesLastYear` of the same department and role, minus the employee's value |
| `career_velocity` | (`JobLevel` - 1) / max(`TotalWorkingYears`, 1) |

The formulas of the 10 domain features are in `feature_spec.json`. Yes/no features are stored as 1 and 0.

## Before you use it

- **Group medians.** In `enriched_full.csv`, `pay_equity_role` uses the median over all employees. The experiments recompute it on each training fold. For cross-validation, start from `enriched.csv` and the formulas.
- **Sensitive columns.** `Age`, `Gender`, and `MaritalStatus` are kept for fairness audits. The models in the paper do not use them.
- **Dropped columns.** `EmployeeCount`, `Over18`, and `StandardHours` are constant in the source and were removed.
- **Changed file.** In `feature_spec.json`, the agent's `theory` and `reason` texts are withheld because the sources it cited were not verified. Names and formulas are unchanged; the manifest records the original hash. The other locked files are byte-identical to those used in the official run.

## Raw data

The raw CSV is not included. To run the pipeline from the start, download `WA_Fn-UseC_-HR-Employee-Attrition.csv` from [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) into `data/raw/`. The file we used has SHA-256 `a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659`.

Licences: see [LICENSE.md](LICENSE.md).
