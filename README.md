
## Local run

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=key
export OPENAI_MODEL=gpt-4o
streamlit run app.py
```

## Feedback loop behavior
- Marking a recommendation as **Irrelevant** applies a meaningful penalty on rerank
- Marking a recommendation as **Relevant** applies a small boost on rerank
- Feedback is session-based in this prototype

## Honest limitations
- Feedback is not persisted to a database in this version
- The adjustment is heuristic, not a learned online ranking model
- The app still depends on the uploaded CSV as the primary data source


## Rankers
- **Weighted geometric mean**: penalizes acquirers that are weak on any critical dimension, which is often preferable for buyer screening.
- **Weighted linear score**: a simpler baseline for comparison.
