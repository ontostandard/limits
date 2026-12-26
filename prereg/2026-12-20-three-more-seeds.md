# Preregistration: three more seeds of the two-kind model

Written on 20 December 2026, before launch. No new thresholds: this is a repeat, not a new question.

*English translation, added on 26 December 2026. The original is in Russian, our working language. Left out: file names and GPU rental details. Internal code names are replaced with plain words.*

**Why.** A review of the draft by an AI model on 16 December said: two seeds, large spread. We go from 2 runs to 5.

**What.** OLMo-2 7B, the same recipe as the two-kind model (LoRA r16, alpha 32, lr 1e-4, 2 epochs; md5: training script 7a7751a7, training set 2b1f8355), seeds 3, 4 and 5. Each seed is measured on the trained kinds (146 triples, 47 new manufacturers) and on wind turbines and collectors, which were not trained (2085 items). The scorers do not change (md5 7f16be3d for the trained kinds), and results are also broken down by question type.

**How it goes into the paper, decided before the result:**

- Every figure covers all 5 seeds (1-2 old, 3-5 new): the min-max range and the mean.
- "False refusals appear only on question types the base model does not solve" stays if it holds in all 5 seeds. If not, we write "in k of 5".
- "On trained kinds: naming at least 0.99, false refusals at most 0.02" stays if it holds in all 5. If not, we give the range.
- Nothing is run again to get better numbers.
