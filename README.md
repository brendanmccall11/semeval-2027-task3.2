# SemEval-2027 Task 3, Subtask 2: Hypothesis-Driven Change Detection

This is our NLP course project at CU Boulder. The task gives a sentence with a marked target word, the year the sentence was written, and a definition of one sense of that word. The system has to decide whether the word is used in that sense (1) or not (0). The test data covers Swedish, English, Italian, Spanish, Dutch and Russian.

Systems are scored with macro-F1 per word (the mean of the Yes-F1 and No-F1), averaged over words and then over languages. So far the organizers have released labeled data only for Swedish: 10 words and 1,983 usages. The test phase runs from 21 to 31 January 2027.

## Our approach

We use Gemma 4 31B (`google/gemma-4-31B-it`, revision `842da379`) and ask it a Yes/No question for each usage. The score is the difference between the logits of "Yes" and "No" for the next token, and we predict 1 when the score is above a cutoff.

To adapt the model to the task, we trained a LoRA adapter (rank 16) on 8,510 examples built from two public datasets: Russian from AXOLOTL-24 and English from WiC-TSV. We deliberately did not train on any Swedish, Italian, Spanish or Dutch data, so the Swedish dev set stays a fair test of how well the model generalizes to a new language.

Training the same adapter with different random seeds gave noticeably different results, so a single model depends quite a lot on luck. Our system therefore averages the scores of five adapters trained with seeds 2027 to 2031, and predicts 1 when the average is at least 1.00.

## Results

Swedish is the only language with official labeled data. The score below is the official scorer's result for our submission file on the Swedish dev set, and the nested cross-validation estimate gives the same number.

| | Swedish dev macro-F1 |
|---|---:|
| Final system (average of 5 adapters) | **0.778** |

For the other languages there is no official data yet, so we built our own evaluation sets from WiC-TSV, AXOLOTL-24 and XL-WSD. These sets are balanced 50/50 and look different from the competition data, so the numbers below are a sanity check rather than an estimate of our test score.

| Language | Data | Macro-F1 | AUC |
|---|---|---:|---:|
| English | WiC-TSV dev | 0.882 | 0.935 |
| Russian | AXOLOTL-24 pairs | 0.873 | 0.950 |
| Italian | XL-WSD pairs | 0.724 | 0.876 |
| Spanish | XL-WSD pairs | 0.687 | 0.825 |
| Dutch | XL-WSD pairs | 0.691 | 0.807 |

## Experiments

The final system is the result of a series of experiments. All Swedish numbers below are on the same dev set with the official metric, and they come from nested leave-one-word-out cross-validation: the cutoff for each word is chosen without looking at that word's labels. From the first LoRA run onward, we fixed the success criterion of each experiment before running it.

### Baselines

| Baseline | Swedish dev macro-F1 |
|---|---:|
| Always Yes | 0.236 |
| Always No (also the majority class) | 0.361 |
| E5 embedding similarity between sentence and definition | 0.491 |
| E5 similarity, standardized per word | 0.519 |

### Choosing the base model

We first asked three open models the same Yes/No question without any training.

| Model, no training | Swedish dev macro-F1 | AUC |
|---|---:|---:|
| Qwen3-8B | 0.534 | 0.675 |
| Qwen3.8-27B | 0.629 | 0.866 |
| **Gemma 4 31B** | **0.693** | **0.888** |

Gemma was ahead on macro-F1, on ranking quality and on 8 of the 10 words, so we used it for everything that followed. With only 10 words, the gap to Qwen3.8-27B (0.064, 95% interval -0.140 to +0.014) is not statistically clear.

We also tried two ways to help the untrained model without training it. Grouping each word's sentences by meaning (with XL-DURel) and blending each score with its group's average made almost no difference (0.695 against 0.693). Adding the word's Wiktionary sense list to the prompt raised the score from 0.689 to 0.731 against the same prompt without the list in the same run, but only 5 of 10 words improved and the 95% interval (-0.007 to +0.096) includes zero, so by our rule it was not adopted.

### Fine-tuning and ensembling

| Experiment | Swedish dev macro-F1 |
|---|---:|
| Gemma 4 31B without training | 0.693 |
| Gemma + LoRA, first run (seed 2027) | 0.745 |
| Gemma + LoRA, single model (mean over 5 seeds) | 0.747 ± 0.019 |
| Average of 3 seeds | 0.766 |
| **Average of 5 seeds (final system)** | **0.778** |

Fine-tuning on Russian and English data lifted a single model from 0.693 to about 0.75. Repeating the same training with different seeds gave single-model scores between 0.724 and 0.773, which is what led us to average several models. The five-seed average is 0.085 above the untrained model (95% bootstrap interval 0.033 to 0.143) and 0.011 above the three-seed average (0.004 to 0.020).

### Ideas that did not help

| Experiment | Swedish dev macro-F1 |
|---|---:|
| Training on more languages (IT, ES, NL, SV, FI added) | 0.710 |
| Training on part of the Swedish dev data | 0.735 |
| Qwen3-32B with the same recipe | 0.655 |
| Qwen3-32B averaged with the Gemma models | 0.749 |
| Separate cutoff for each word | 0.766 (no change) |

The full numbers, the checks on the other languages, and our explanation of why each idea did or did not work are in `results/RESULTS.md`.

## Repository contents

- `notebooks/`: the Colab notebooks, in the order we ran them, plus a small helper module (`project_utils.py`).
- `src/semeval_task3/`: data loading, the official metric, nested cross-validation and the submission writer.
- `tests/`: tests that check our scorer against the official one.
- `configs/`: the frozen configuration of the final system, with the hash of every adapter, and the configuration of the first LoRA run.
- `results/`: result tables for all experiments.
- `docs/`: a detailed project log, notes on the data and rules, and the environment.

| Notebook | What happens there |
|---|---|
| 01_Data_Inspection | Loads the Swedish dev set and checks every target position |
| 02_Evaluation_Harness | The official macro-F1, agreement with the official scorer, and the tests |
| 03_Baselines | Always Yes, always No, majority class and E5 similarity |
| 04_Zero_Shot_Experiments | Qwen3-8B, Qwen3.8-27B and Gemma 4 31B without training; usage groups and dictionary senses |
| 05_Training_Data_and_First_LoRA | Russian and English training data, the English and Russian check sets, and the first LoRA run (seed 2027) |
| 06_Multilingual_Evaluation | Italian, Spanish and Dutch check sets, and the switch to the official macro-F1 |
| 07_Round2_and_Seeds_2028_2029 | Training on more languages (rejected), and seeds 2028 and 2029 |
| 08_OptionA_Swedish_Training | Training on Swedish dev words (rejected), and the per-word cutoff check |
| 09_Qwen_Second_Model | Qwen3-32B with the same recipe (rejected) |
| 10_Five_Seeds | Seeds 2030 and 2031, and freezing the final system |
| 11_Rescoring_Current_Dev | Every trained model and experiment scored on the Swedish dev set with the official metric |
| 12_Submission_Pipeline | Scores a data folder with the final system and writes the submission file |

Notebooks 05 to 10 are the record of how the adapters were trained, and their outputs are cleared. The Swedish numbers we report for those models come from notebook 11. Run folders on Drive keep their original step numbers (`step01` to `step21`), which do not match the notebook numbers; `docs/PROJECT_STATE.md` lists which notebook wrote which folder.

The notebooks were written for Google Colab, with the project stored in Google Drive under `semeval2027/semeval2027_colab`. Gemma 31B needs a GPU with more than 70 GB of memory; we used an RTX PRO 6000 (Colab "G4") and an A100 80 GB.

## Data and model files

The datasets, adapters and run outputs are not in this repository because of their size and licenses. The competition data is available after registering on [Codabench](https://www.codabench.org/competitions/17510/), and the official scorer is at [ChangeIsKey/semeval2027-task3](https://github.com/ChangeIsKey/semeval2027-task3). The external datasets are [AXOLOTL-24](https://github.com/ltgoslo/axolotl24_shared_task), [WiC-TSV](https://github.com/semantic-web-company/wic-tsv) and [XL-WSD](https://sapienzanlp.github.io/xl-wsd/) (CC BY-NC-SA). The trained adapters are in our shared Google Drive folder.

To run the tests on a CPU, put the Swedish dev data in `work/data/dev/SV/`, the official scorer in `work/official-scorer`, and the scorer at commit `0e69238` in `work/official-scorer-latest`, then run:

```sh
python -m pip install -r requirements.txt
PYTHONPATH=src python -m pytest -q
```

All 54 tests pass.

## Status

The final system is frozen, and the submission pipeline has been tested end to end on the Swedish dev set (the official scorer accepted the file and gave 0.778). What remains is the test-phase submission in January and the report.
