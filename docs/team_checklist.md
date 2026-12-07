# What the team still has to do

Every item below needs a person, because its value is that someone other than the AI checked.
Do not fill any of it in with AI output. Each takes one person, about as long as shown, and
the report should say exactly how much was checked.

| # | Task | Who | Time | How |
|---|---|---|---|---|
| 1 | Label 40 answer sentences | one person | 30 min | Open `results/review/faithfulness.md`, tick one box per sentence from the lines shown under it |
| 2 | Spot-check the Steam questions (15 of 60) | the project's author | 20 min | `results/review/spot/steam_v1_15.md` |
| 3 | Spot-check the Flask questions (15 of 53) | someone who knows Flask | 20 min | `results/review/spot/flask_v2_15.md` |
| 4 | Spot-check the graph links (20 of 100) | anyone who reads Python | 20 min | `results/review/spot/flask_edges_20.md` |
| 5 | Write 5 main flows of Steam by hand | the author, before opening a tour | 30 min | format in `datasets/steam_flows.jsonl`; then `codeatlas eval-tour --flows <your file>` |
| 6 | Try the tour on 3 classmates | team | 30 min each | [user_test.md](user_test.md); report the numbers as they are |
| 7 | Choose targets for citation validity and speed | team decision | 10 min | suggestions in [REPORT.md](REPORT.md) section 6 |

## Handing the sheets in
Tick `[x]` in exactly one box per item and send the file back. Then, for each:

```
codeatlas review --sample results/faithfulness-r2a_rag_callers/20261201-155308 --check results/review/faithfulness.md
codeatlas review --check results/review/spot/steam_v1_15.md
codeatlas review --check results/review/spot/flask_edges_20.md --edges datasets/flask_edge_labels.jsonl
```

The first prints how often the person and the AI judge agree. The others list the items marked
"wrong", which go to a reviewed pull request (a dataset is never edited to fit a result).

## What to write in the report
- "N of M items were checked by <person>, chosen at random (seed 0)." Never "reviewed" alone.
- Whatever the checks find, including that the AI was wrong. A wrong item is a result.
- If a task was not done, say it was not done. [REPORT.md](REPORT.md) already lists it as open.
