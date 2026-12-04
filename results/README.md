# Results

Files from [`evaluation/rerun_fair_comparison.ipynb`](../evaluation/rerun_fair_comparison.ipynb),
on 200 held-out excerpts from 2025 speeches.

| File | Contents |
|---|---|
| `test_pairs.csv` | Each excerpt (`Context`), what the President actually said next (`GroundTruth`), the date, and whether it was one of the original 20 examples |
| `outputs_<model>.csv` | Every prediction from each setup: `base_qwen`, `base_qwen_rag`, `finetuned_qwen`, `finetuned_qwen_rag`, and `gpt4` (GPT-4o) |
| `scores.csv` | Per-example scores: METEOR (raw and first four sentences), embedding similarity, LLM-judge topic and style, and format checks |
| `summary.csv` | Means with 95% bootstrap confidence intervals for each setup |

`original/` holds the outputs and METEOR scores from an earlier 20-example pilot.
