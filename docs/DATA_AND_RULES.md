# Data and task rules

## Competition data

- Swedish development data in `work/data/dev/SV/`: 1,983 usages, 10 words, 705 Yes labels (36%), sentences from 1880 to 2023. This is the organizers' current release.
- Each usage has the target word, sentence ID, sentence text, part of speech, period label, the start and end of the target in the sentence, the year, and one Swedish definition per word.
- The loader (`src/semeval_task3/data.py`) checks every target span against the sentence. The current release needs no repairs. The original data files are never modified.
- The test data covers Swedish, English, Italian, Spanish, Dutch and Russian. Only Swedish has labeled development data.

## Test phase

- The test data is released on Codabench on 20 January 2027 (17:00 Mountain time). Submissions close on 31 January 2027 at 23:59 UTC.
- Up to 5 submissions per day and 100 in total; the best submission counts.
- Submission format: one ZIP file with one file per language, `XX_subtask2.jsonl` (for example `SV_subtask2.jsonl`), each line `{"word": ..., "sentence_id": ..., "label": 0 or 1}`. `write_submission` in `src/semeval_task3/evaluation.py` writes this format, and the tests check that the official scorer accepts it.

## Metric

Official scorer commit `0e69238`: for each word, the mean of Yes-F1 and No-F1 (macro-F1); then the mean over the words of a language, then the mean over languages.

## External resources

| Resource | What we used it for | License |
|---|---|---|
| [AXOLOTL-24](https://github.com/ltgoslo/axolotl24_shared_task) | Russian training data and the Russian check set | see the repository |
| [WiC-TSV](https://github.com/semantic-web-company/wic-tsv) | English training data and the English check set | CC BY 4.0 |
| [XL-WSD](https://sapienzanlp.github.io/xl-wsd/) | Italian, Spanish and Dutch check sets (not used for training the final system) | CC BY-NC-SA |
| Wiktionary via [kaikki.org](https://kaikki.org) | Sense lists for the dictionary-senses experiment, and the round 2 training data (rejected) | CC BY-SA |
| [intfloat/multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) | E5 similarity baseline | MIT |
| [sachinn1/xl-durel](https://huggingface.co/sachinn1/xl-durel) | Usage-group experiment | see the model card |
| Gemma 4 31B, Qwen3-8B, Qwen3.8-27B, Qwen3-32B | Base models | see each model card |

## How we use the data

- The final system is trained only on Russian and English data. No Swedish, Italian, Spanish or Dutch data is used for training, and no development labels are used for training.
- Swedish development labels are used only for evaluation and for choosing the single cutoff (1.00). Every Swedish estimate uses nested leave-one-word-out cross-validation.
- Only open-weight models are used; no paid APIs.

## Sources

- Task: https://www.changeiskey.org/event/2027-semeval/
- Competition: https://www.codabench.org/competitions/17510/
- Organizer code and scorer: https://github.com/ChangeIsKey/semeval2027-task3
- Saved copies of the task, data and terms pages and of the organizers' data reply are in `work/sources/` on Drive.
