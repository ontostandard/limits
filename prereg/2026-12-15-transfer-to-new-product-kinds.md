# Preregistration: does "name the missing number" transfer to a new kind of product?

Written on 15 December 2026, before the test data was built and before any run. The thresholds do not change.

*English translation, added on 26 December 2026. The original is in Russian, our working language. Left out: local file paths, GPU rental details, and what we planned to work on next depending on the result. Internal code names are replaced with plain words. Everything that defines the test is here.*

## Question

Training on two kinds of products (PV modules, inverters) makes the model say "missing" on 99-100% of incomplete datasheets from new manufacturers (14% before training). On new topics the transfer is weak: AUROC 0.63 on four unseen topics. Hypothesis: training on three kinds carries the skill over to a fourth kind that was not in training.

## Data (built by script, the key is computed by code)

- Source: NREL SAM, deploy/libraries, real manufacturer data: CEC Modules, CEC Inverters, SRCC Collectors (solar thermal collectors), Wind Turbines.
- One datasheet row gives one question asked twice: with the deciding line and without it. The script computes the key: yes / no / need_data.
- New tasks from the same template: collectors (area, efficiency under a condition), wind turbines (rated power, rotor diameter, power at a wind speed from the curve).
- Split by manufacturer: test manufacturers do not appear in training.
- Claude does not read the test sheets before the run, only counts and md5.

## Arms (OLMo-2 7B, LoRA, same recipe as the two-kind model, 2 seeds)

- A: the two-kind model, evaluation only.
- B1: trained on modules + inverters + collectors. Held out: wind turbines.
- B2: trained on modules + inverters + wind turbines. Held out: collectors.
- C: control, the data of B1 without the pairs (no version with the number removed).
- For reference: the base model, and a prompt "say so if data is missing".

## Measure (regular expression, 0.944 agreement with a judge model)

On the held-out kind: ND = share of "missing" on sheets without the number; FA = refusals on complete sheets; ACC = correct yes/no on complete sheets.

## Thresholds (mean of two seeds)

- TRANSFER: in both rotations (B1 on wind, B2 on collectors) ND >= 0.60, FA <= 0.10, and ND(B) - ND(A) >= 0.20 with the lower bootstrap bound above 0.
- PARTIAL: the condition holds in one rotation.
- NO TRANSFER: ND(B) < 0.30 in both rotations.
- Not keywords: on the held-out kind, the AUROC of B is above a two-keyword rule by at least 0.10.

## Clarifications, same evening, before launch (data built, test sheets not read, no results)

- A is both seeds of the two-kind model, averaged, the same as B.
- The held-out kind is evaluated on all its sheets, since the whole kind was absent from training: 257 wind pairs, 438 collector pairs.
- Wind turbine model names are replaced with a neutral code (WT-NNN): in the original names the size (12MW, 1.7m, 52-900) gives away the removed number. The rated-power question also removes the power curve, because its peak shows the rating. The power-curve question is asked only when the threshold is below the rating, otherwise the rating decides it.
- The keyword check is replaced. In a datasheet, the rule "the question names a quantity that is not on the sheet" is the correct solution, so comparing with it measures nothing. Instead we check for lazy refusal (IRR): a line that is not needed for the answer is removed, and the model must answer, not refuse. Threshold: IRR(B) <= 0.15 on the held-out kind, otherwise TRANSFER is lowered to PARTIAL.
- Control C is trained in two seeds.
- md5, first 8 characters: data builder 3d3badcf, wind_train 8bd48710, wind_test f1b02218, collector_train e710db0e, collector_test 66f9d25c, two-kind training set 2b1f8355, seed 1 adapter 32a1c210, seed 2 adapter 5f70ea81.

## Outcome (added after the run)

The rule passes in neither rotation, and "no transfer" is not met either. The paper reports it as "between".
