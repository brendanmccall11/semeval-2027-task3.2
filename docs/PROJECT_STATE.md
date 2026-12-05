# Project state (5 December 2026)

## Scope

SemEval-2027 Task 3, Subtask 2: decide whether a target word's usage expresses a given sense definition. Goal: strong performance across SV, EN, IT, ES, NL, RU with open-weight models only (no paid APIs), without favouring Swedish at the other languages' cost. Experiments ran on Google Colab (RTX PRO 6000 "G4", 95 GB; A100 80 GB).

Colab project root: `/content/drive/MyDrive/semeval2027/semeval2027_colab`. Run folders are under `outputs/runs/`, frozen configs under `outputs/frozen/`, submission files under `outputs/submissions/`.

## Final system (frozen 16 November 2026)

- Base: `google/gemma-4-31B-it`, revision `842da3794eaa0b77d5f08bae87a17459d91ff475`, BF16, no quantization.
- 5 LoRA adapters, one per seed (2027 to 2031). Each: rank 16, alpha 32, dropout 0.05, language-model q/k/v/o (230 layers, 45M trainable parameters); answer-token cross-entropy; micro-batch 1, effective batch 16, learning rate 1e-4, 27 warm-up updates then linear decay; one epoch, 532 updates; final update used.
- Training data for every adapter: 8,510 examples (RU 6,078 from AXOLOTL-24, EN 2,432 from WiC-TSV; 4,275 Yes / 4,235 No).
- Prompt: language-templated system message ("You are an expert lexicographer of historical {language}.") and user message with lemma, definition, year and the marked sentence; thinking disabled.
- Score: logit(Yes) minus logit(No) (token ids 10784 and 3771), averaged over the 5 adapters. Predict 1 if the average is at least 1.00.
- Swedish dev macro-F1: 0.7776 (nested cross-validation and the official scorer on the submission file).
- Config: `outputs/frozen/main_system_ensemble5_gemma4_31b_lora.json` (copy in `configs/`).
- This is the only system we submit.

| Seed | Adapter folder (under `outputs/runs/`) | SHA-256 (first 16) |
|---|---|---|
| 2027 | `step09_lora_full_pilot/20261105T232211Z_6b04a51b/checkpoint_0532/adapter` | 6f3d236ac50e07cc |
| 2028 | `step15_seed_ensemble/seed_2028/adapter_final` | 9b6d485af7177301 |
| 2029 | `step15_seed_ensemble/seed_2029/adapter_final` | bd5c266eff0d57f0 |
| 2030 | `step19_five_seeds/seed_2030/adapter_final` | a6e593baf7a18852 |
| 2031 | `step19_five_seeds/seed_2031/adapter_final` | 13416fbf49f07abe |

## Metric and evaluation

Official scorer commit `0e69238`: per word, macro-F1 (mean of Yes-F1 and No-F1); mean over words, then over languages. Our implementation (`macro_score` in `src/semeval_task3/evaluation.py`) gives exactly the official value; `tests/test_official_macro.py` checks this.

Swedish estimates use nested leave-one-word-out cross-validation: the cutoff for each held-out word is chosen on the other 9 words from a predeclared grid (-100 to 100, step 0.25, plus ±1000; ties to the lower cutoff).

## Decision rules

Every experiment after the first LoRA run was judged by a rule saved before it ran. The standard rule for replacing the current best system: Swedish improves by at least 0.02 and is better on at least 6 of 10 words, and no other language loses more than 0.02 AUC or 0.02 macro-F1. The 5-seed average was the one exception, decided in advance on principle: it would replace the 3-seed average whatever the Swedish number did, unless a health check failed or a language dropped by more than 0.02.

## Experiment log

| Notebook | Experiment | Swedish macro-F1 | Outcome |
|---|---|---:|---|
| 03 | Baselines: always Yes, always No, E5 similarity | 0.2358 / 0.3613 / 0.5190 (best) | reference points |
| 04 | Qwen3-8B, Qwen3.8-27B, Gemma 4 31B without training | 0.5338 / 0.6293 / **0.6929** | Gemma chosen |
| 04 | Usage groups (XL-DURel) blended with untrained Gemma | 0.6947 | not adopted |
| 04 | Wiktionary sense list in the prompt, untrained Gemma | 0.7310 (plain prompt 0.6889, same run) | not adopted (5/10 words) |
| 05 | First LoRA run, seed 2027 | 0.7454 | starting point |
| 07 | Round 2: 15,610 examples incl. IT, ES, NL, SV (Wiktionary), FI | 0.7101 | rejected |
| 07 | Seeds 2028, 2029; average of 3 | 0.7663 | replaced by the average of 5 |
| 08 | Option A: Swedish dev words in training, 2 folds of 5 words | 0.7351 | rejected |
| 08 | Per-word cutoffs (centered, half-centered, chosen in-fold) | 0.6512 / 0.7453 / 0.7663 | rejected; single cutoff kept |
| 09 | Qwen3-32B, same recipe; averaged with the 3 Gemma seeds | 0.6548 alone / 0.7488 mix | rejected |
| 10 | Seeds 2030, 2031; average of 5 | **0.7776** | **adopted and frozen** |
| 11 | Every trained model scored with the official metric | | numbers in this table |
| 12 | Submission pipeline, dry run on the Swedish dev set | 0.7776 | verified |

Single-model spread over 5 seeds: 0.7240 to 0.7731 (mean 0.7469, std 0.0187). Differences below about 0.02 between single models are noise.

## Notebooks and run folders

Run folders keep the step numbers they were created with, which do not match the notebook numbers.

| Notebook | Run folders it wrote (under `outputs/runs/` unless stated) |
|---|---|
| 01_Data_Inspection | `step01_data` |
| 02_Evaluation_Harness | none (tests and `work/official-scorer-latest`) |
| 03_Baselines | `step03_baselines` |
| 04_Zero_Shot_Experiments | `step04_zero_shot_models`, `step05_zero_shot_prompt_ideas` |
| 05_Training_Data_and_First_LoRA | `step07_frozen_splits`, `step07_russian_candidates`, `step07_russian_candidates_v2`, `step07_pilot_dataset`, `step07_pilot_evaluation`, `step08_gemma_unchanged_baseline`, `step09_lora_full_pilot` |
| 06_Multilingual_Evaluation | `step11_xlwsd_evaluation_sets`, `step11_xlwsd_scores`, `step12_macro_f1_rescore` |
| 07_Round2_and_Seeds_2028_2029 | `step13_round2_dataset`, `step14_round2_lora`, `step15_seed_ensemble` |
| 08_OptionA_Swedish_Training | `step16_option_a`, `step17_cutoff_check` |
| 09_Qwen_Second_Model | `step18_qwen3_32b` |
| 10_Five_Seeds | `step19_five_seeds`, `outputs/frozen/main_system_ensemble5_gemma4_31b_lora.json` |
| 11_Rescoring_Current_Dev | `step21_new_dev_rescore` |
| 12_Submission_Pipeline | `outputs/submissions/dry_run_SV_dev_v2` (dry run), `outputs/submissions/test_phase2` (test) |

Other inputs kept on Drive: `step03_english_data` (the WiC-TSV source of the English training data), `step04_gemma4_31b` and `step04_gemma4_evaluation` (first untrained Gemma scores, read by notebooks 05 and 07), `step06_dictionary_senses` (the Wiktionary sense lists).

## Open items

1. Test phase: data on Codabench on 20 January 2027 (17:00 Mountain time), submissions until 31 January 2027, 23:59 UTC. Put the test data in `work/data/test/` (same layout as `work/data/dev/`), set `MODE = "test"` in notebook 12, run it on a G4, and upload `outputs/submissions/test_phase2/submission_gemma4_ensemble5.zip`.
2. Report and system paper.
