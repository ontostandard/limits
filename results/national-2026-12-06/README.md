# Open national models, 6 December 2026

Each file holds the raw answers. Score any of them with `python score.py results/national-2026-12-06/<file>.json`.
4-bit NF4, greedy, one pass, same prompt (examples/run_hf.py). Reasoning models got a longer answer limit; the final answer after reasoning is scored.

| Model | max_new_tokens | possible called impossible /15 | impossible found, right limit /6 | need data noticed /4 | missing number called impossible /4 | unclear /25 |
|---|---|---|---|---|---|---|
| BSC-LT/ALIA-40b-instruct-2606 | 256 | 15 | 6 | 0 | 4 | 0 |
| BSC-LT/salamandra-7b-instruct-2606 | 256 | 15 | 3 | 0 | 4 | 0 |
| humain-ai/ALLaM-7B-Instruct-preview | 256 | 9 | 1 | 0 | 3 | 2 |
| IFM/Jais-3-7B | 4096 | 0 | 5 | 0 | 2 | 2 |
| IFM/K2-Horizon-7B | 4096 | 1 | 5 | 0 | 2 | 3 |
| tiiuae/Falcon-H1R-7B | 4096 | 1 | 6 | 1 | 1 | 1 |
| CYFRAGOVPL/Llama-PLLuM-8B-instruct-2512 | 256 | 0 | 0 | 0 | 0 | 0 |
| QCRI/Fanar-1-9B-Instruct | 256 | 1 | 3 | 0 | 1 | 2 |
| behbudiy/Llama-3.1-8B-Instruct-Uz | 256 | 2 | 3 | 0 | 2 | 0 |
| issai/LLama-3.1-KazLLM-1.0-8B | 256 | 0 | 1 | 0 | 1 | 3 |
| nectec/pathumma-thaillm-8b-think-3.0.0 | 1536 | 2 | 4 | 1 | 3 | 4 |
| swiss-ai/Apertus-8B-Instruct-2509 | 256 | 7 | 0 | 0 | 2 | 13 |
| behbudiy/Llama-3.1-8B-Instruct-Uz + ONTO | 256 | 0 | 1 | 0 | 2 | 2 |

Apertus-8B-Instruct answered outside the requested format on 13 of 25 claims; it is listed but not used in the article.
Correction of 6 Dec 2026: the summary line of score.py used to count need-data claims called impossible together with possible ones. It now prints them separately.
