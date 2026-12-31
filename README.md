# Agentic Data Scientist for HR Development and Retention

Enriched data set and code for the paper "Human and AI Collaboration in Agentic Data Scientist for HR Development and Retention" (ICGHIT 2027).

Four language-model agents choose among deterministic tools; code computes every number and checks every output. A data scientist reviews the work at two Human Cooperate gates (HC1 and HC2). This is a research prototype, tested on one synthetic data set.

## Data

The enriched IBM HR Attrition data is in [`data/enriched/`](data/enriched/). Columns, formulas, and cautions are described in [`data/README.md`](data/README.md).

```python
import pandas as pd
df = pd.read_csv("data/enriched/enriched_full.csv")  # 1,470 rows, 47 columns
```

## Pipeline

```
raw data -> pre-processing -> enrichment -> validation -> HC1 -> lock data
  -> knowledge transformation -> analytics -> HC2 -> insight -> decision support
```

| Folder | Content |
|---|---|
| `src/agentic_ds/stages/` | The six stages |
| `src/agentic_ds/orchestrator/` | LangGraph graph, gates, data locking, insight, decision support |
| `src/agentic_ds/common/` | Agent loop, model client, memory, Neo4j store, checkers |
| `src/agentic_ds/web/`, `frontend/` | Local web interface |
| `tests/` | Offline tests with a fake model and a fake Neo4j |

Code comments and the interface are mostly in Indonesian.

## Run

Python 3.11 was used for the paper.

```bash
pip install -e ".[web,sqlite]"
python -m unittest discover -s tests -t .
```

A pipeline run also needs the raw CSV (see [`data/README.md`](data/README.md)) and a running Neo4j. Copy `.env.example` to `.env` and fill in the Neo4j settings, plus an OpenAI-compatible endpoint if you use the agents.

```bash
python scripts/run_orchestrator.py                 # without agents; pauses at HC1 and HC2
python scripts/run_orchestrator.py --agents all    # prints the call and token limits, then stops
```

Agents call a paid model only when `--approve-cost` is added. Model output varies, so a new run will not reproduce the paper's recommendations word for word.

## Not included

Run logs and the evaluation notebooks are not in this repository.

## Citation

> A. Ihsan and K. Wiharja, "Human and AI Collaboration in Agentic Data Scientist for HR Development and Retention," accepted at ICGHIT 2027.

## Licence

Code: [MIT](LICENSE). Data: ODbL 1.0 for the enriched tables and CC BY 4.0 for O\*NET content; see [`data/LICENSE.md`](data/LICENSE.md).
