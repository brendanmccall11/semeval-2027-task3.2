# Environment

## GPU experiments (Google Colab)

- GPUs: NVIDIA RTX PRO 6000 Blackwell (Colab "G4", 95 GB) for most training and all final scoring, and NVIDIA A100 80 GB for earlier runs. Gemma 4 31B in bfloat16 needs about 60 GB for inference and LoRA training.
- Python 3.13 (Colab default at the time).
- transformers 5.22 to 5.26 across runs; each run folder on Drive records the exact versions in its `manifest.json`. With transformers 5.26 we load models with `use_kernels=False`, which keeps the runs from downloading optional kernels from the Hugging Face Hub.
- peft 0.21.2. Colab's preinstalled `torchao` conflicts with this peft version, so it is uninstalled before attaching an adapter (`pip uninstall -y torchao`). Nothing in this project uses torchao.
- `bcubed` must be installed for the official scorer (`pip install bcubed`).
- `sentence-transformers` and `xl-durel-utils` are needed only for the E5 baseline and the usage-group experiment.
- A Hugging Face token (the Colab secret `HF_TOKEN`) avoids download rate limits.

## Local tests

- `requirements.txt` is the environment used to run the tests (Python 3.12, CPU only). It is not a record of the Colab GPU environment.
- The tests need the Swedish dev data in `work/data/dev/SV/`, the official scorer in `work/official-scorer`, and the scorer at commit `0e69238` in `work/official-scorer-latest`.
