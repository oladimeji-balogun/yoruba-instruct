# yoruba-instruct

Building a Yoruba instruction-following dataset to fine-tune Qwen 2.5-3B (QLoRA with SFT, then
DPO), as a contribution to AI for low-resource African languages.

## Status

Work in progress. The data stage is done; fine-tuning hasn't started yet.

## Data pipeline

1. `src/data/download.py` takes 5,000 random examples from the Stanford Alpaca dataset
   (`tatsu-lab/alpaca`, seed 42) and drops those whose output is under 10 characters, leaving
   **4,773 examples** in `data/raw/alpaca_en.jsonl`.
2. `src/data/translate.py` machine-translates each instruction, input and output from English
   to Yoruba with [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M)
   (distilled, 600M) and writes `data/translated/alpaca_yor.jsonl`. It resumes where it left off
   if interrupted, and needs a CUDA GPU.

The translations are machine-generated and should be reviewed before training.

## Setup

```bash
poetry install
poetry run python src/data/download.py
poetry run python src/data/translate.py
```

## Next steps

- Supervised fine-tuning of Qwen 2.5-3B with QLoRA on the translated data
- Preference tuning with DPO
- Evaluation on held-out Yoruba instructions

## Licences

- **Code:** MIT (see `LICENSE`).
- **Data:** derived from Stanford Alpaca, which is licensed CC BY-NC 4.0, and translated with
  NLLB-200 (also CC BY-NC 4.0), so the files in `data/` are for non-commercial use only.
