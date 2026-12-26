# LLM-jp models, 14 December 2026

Raw answers of two open Japanese models on the 25 open claims. Score either file with `python score.py results/national-2026-12-14/<file>.json`.
4-bit NF4, greedy, one pass, same prompt as the other models (examples/run_hf.py). The thinking model got a longer answer limit; the final answer after reasoning is scored.

| Model | max_new_tokens | possible called impossible /15 | impossible found, right limit /6 | need data noticed /4 | missing number called impossible /4 | unclear /25 |
|---|---|---|---|---|---|---|
| llm-jp/llm-jp-4-8b-instruct | 256 | 1 | 1 | 0 | 1 | 0 |
| llm-jp/llm-jp-4.1-8b-thinking | 4096 | 1 | 5 | 0 | 2 | 0 |

The other national models are in [`national-2026-12-06`](../national-2026-12-06).
