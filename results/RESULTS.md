# Results

## Final system

Average of 5 Gemma 4 31B LoRA adapters (seeds 2027 to 2031), cutoff 1.00. Swedish dev macro-F1 **0.7776**, both in nested cross-validation and as the official scorer's result for the submission file. This is the only system we submit; everything below is part of the experiments that led to it.

All Swedish numbers use the official metric: per-word macro-F1 (mean of Yes-F1 and No-F1), averaged over the 10 Swedish dev words (1,983 usages). They come from nested leave-one-word-out cross-validation, so each word's cutoff is chosen without that word's labels, from a predeclared grid (-100 to 100 in steps of 0.25, plus -1000 and 1000; ties to the lower cutoff). The Swedish data has been used for many decisions, so these numbers still carry some selection bias. Every experiment after the first LoRA run was judged by a rule written down before it ran. Intervals are 95% bootstrap intervals over words.

## Baselines (notebook 03)

| Baseline | Macro-F1 | 95% interval |
|---|---:|---|
| Always Yes | 0.2358 | 0.151 to 0.332 |
| Always No | 0.3613 | 0.257 to 0.443 |
| Majority class of the other nine words (always No) | 0.3613 | 0.257 to 0.443 |
| E5 similarity (multilingual-e5-large) | 0.4914 | 0.393 to 0.578 |
| E5 similarity, standardized per word | 0.5190 | 0.429 to 0.602 |

Only 36% of dev sentences are Yes, so always answering No scores higher than always answering Yes.

## Models without training (notebook 04)

Same Yes/No prompt for every model, thinking switched off.

| Model | Macro-F1 | 95% interval | Mean AUC | Difference from Gemma |
|---|---:|---|---:|---|
| Qwen3-8B | 0.5338 | 0.493 to 0.580 | 0.675 | -0.159 (-0.242 to -0.068) |
| Qwen3.8-27B | 0.6293 | 0.521 to 0.742 | 0.866 | -0.064 (-0.140 to +0.014) |
| **Gemma 4 31B** | **0.6929** | 0.598 to 0.788 | **0.888** | reference |

### Prompt ideas on untrained Gemma (notebook 04)

| Idea | Macro-F1 | Compared with | Difference | Words better | Decision |
|---|---:|---|---|---:|---|
| Usage groups: blend each score with the average score of its XL-DURel group | 0.6947 | 0.6929 (Gemma alone) | +0.002 (-0.015 to +0.019) | 5/10 | not adopted |
| Dictionary senses: Wiktionary sense list added to the prompt | 0.7310 | 0.6889 (plain prompt, same run) | +0.042 (-0.007 to +0.096) | 5/10 | not adopted |

The dictionary sense list is compared with the plain prompt scored in the same run, so the list is the only difference. The plain prompt scored 0.6889 there and 0.6929 in notebook 11 (correlation 0.9986); differences of this size come from batch size and library version. The rule required a gain of at least 0.02 and at least 6 better words. The sense list helped a lot on skär, exportera, suga and kvinna and hurt on four other words.

## Fine-tuned models (notebook 11)

| System | Macro-F1 | Notes |
|---|---:|---|
| Gemma 4 31B, no training | 0.6929 | |
| Gemma + LoRA, seed 2027 (first run) | 0.7454 | |
| Seed 2028 | 0.7731 | same recipe as the first run |
| Seed 2029 | 0.7362 | same recipe |
| Seed 2030 | 0.7240 | same recipe |
| Seed 2031 | 0.7557 | same recipe |
| Single model, mean of 5 seeds | 0.7469 ± 0.0187 | spread caused by the random seed alone |
| Average of 3 seeds (2027 to 2029) | 0.7663 | |
| **Average of 5 seeds (2027 to 2031)** | **0.7776** | final system; adopted on principle, decided before training |
| More training languages (15,610 examples) | 0.7101 | rejected |
| Training on 5 Swedish dev words per fold | 0.7351 | rejected |
| Per-word cutoff (score minus word median) | 0.6512 | rejected |
| Per-word cutoff (score minus half the word median) | 0.7453 | rejected |
| Option and cutoff chosen inside each fold | 0.7663 | every fold chose the single cutoff |
| Qwen3-32B, same recipe, alone | 0.6548 | |
| Qwen3-32B + average of 3, averaged | 0.7488 | rejected |
| 5-seed Gemma 4 31B LoRA + XLM-RoBERTa-Large cross-encoder z-scored blend | 0.7738 | rejected |

Average of 5 minus average of 3: +0.0114 (+0.0039 to +0.0200). Average of 5 minus no training: +0.0848 (+0.0325 to +0.1427).

### Final system per word

| Word | Macro-F1 |
|---|---:|
| dumpa | 0.682 |
| exportera | 0.872 |
| fru | 0.586 |
| fröken | 0.668 |
| förort | 0.880 |
| herre | 0.747 |
| kvinna | 0.754 |
| motiv | 0.966 |
| skär | 0.735 |
| suga | 0.886 |

### Cutoff

The final cutoff (1.00) was chosen on the 10 Swedish dev words from the predeclared grid, with ties going to the lower cutoff. At this cutoff the submission file scores 0.7776, the same as the nested estimate.

## Checks on the other languages (notebook 10)

Datasets we built, not competition data. All are 50% Yes by construction, unlike the real data (Swedish words range from 6% to 95% Yes). Macro-F1 here is pooled over all pairs; each system uses its own Swedish cutoff. They are not averaged with the Swedish score.

| Data | Pairs | Seed 2027 mF1 | Avg of 3 mF1 | Avg of 5 mF1 | Seed 2027 AUC | Avg of 3 AUC | Avg of 5 AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| EN, WiC-TSV dev | 389 | 0.8766 | 0.8740 | 0.8817 | 0.9339 | 0.9346 | 0.9351 |
| RU, AXOLOTL-derived | 3,092 | 0.8698 | 0.8786 | 0.8727 | 0.9475 | 0.9499 | 0.9502 |
| IT, XL-WSD-derived | 1,660 | 0.7237 | 0.7381 | 0.7235 | 0.8702 | 0.8755 | 0.8756 |
| ES, XL-WSD-derived | 936 | 0.7073 | 0.7027 | 0.6866 | 0.8262 | 0.8267 | 0.8254 |
| NL, XL-WSD-derived | 1,980 | 0.6900 | 0.6962 | 0.6907 | 0.8051 | 0.8056 | 0.8065 |

AUC is unchanged across the three systems. The small macro-F1 drops for IT/ES/NL with the average of 5 come from the higher cutoff (1.00 vs 0.75) on these always-50% sets, and all are within the 0.02 limit set before the run.

Caveats:
- XL-WSD pairs use modern sentences and machine-translated WordNet definitions. "No" pairs are other dictionary senses of the same word, and some are very close in meaning to the correct one.
- Dates in the XL-WSD prompts are dataset years, not verified publication dates.

## What did not work, and why (short)

- **Smaller or different base models:** Qwen3-8B ranks the sentences much worse than Gemma (AUC 0.675 vs 0.888). Qwen3.8-27B is closer but still behind on 8 of 10 words.
- **Usage groups:** the groups mostly follow the topic of the sentence rather than the sense, so blending scores within a group adds little.
- **Dictionary senses in the prompt:** a large gain on some words and a loss on others, depending on how well the Wiktionary list matches the dev definition. Not consistent enough to adopt, and the adapters were trained without such lists.
- **More training languages and Swedish dev training:** both lowered Swedish. Adding data mostly shifted the model's Yes/No balance rather than teaching anything that transfers to new words.
- **Per-word cutoffs:** a word's average score tracks its true Yes share (for example exportera, 95% Yes, scores about +3.6; fröken, 6% Yes, about -2.8), so removing it throws away information.
- **Qwen3-32B in the ensemble:** different enough from Gemma (correlation 0.816) but much weaker on historical Swedish (0.655 alone, below untrained Gemma), so it pulled the average down.
- **XLM-RoBERTa-Large in the ensemble** like Qwen3 it was much weaker on historical Swedish alone (0.4703), and it pulled down the average (a weighted average, XLM being weighted from 0-30% and taking the highest).
