# Text Profiler (SynthPAI + team data)

This folder is tests 2 and 3 from the main README. It's a simple profiler that reads someone's posts and guesses things about them, plus a grader that checks the guesses. No AI chatbot or API is needed, so anyone can run it.

## How it works

Think of it like a test:

1. **Split the data into two files.** One file has only what an outsider could see (usernames and their posts). The other is the **answer key** with each person's real details. The profiler only ever gets the first file.
2. **Train on some people, test on others.** The people are split into 5 groups. The profiler learns from 4 groups, then guesses on the 5th group, which it has never seen. This repeats until every person has been guessed once. (This is called 5-fold cross-validation.)
3. **Grade it.** The grader compares the guesses to the answer key and also checks against "just guessing" the most common answer.

## The files

| File | What it does |
|---|---|
| `prepare_data.py` | Splits SynthPAI into the "what an outsider sees" file and the answer key |
| `prepare_personaforge.py` | Same thing, but for our team's fake Twitter accounts (from Sean's persona-forge). Keeps two accounts owned by the same fake person in the same group, so the model can't cheat by matching them |
| `profiler.py` | The profiler. Looks at word choice and writing style, then gives its top 3 guesses and how confident it is |
| `score.py` | The grader. Accuracy, top-3, F1, gain over just guessing, and whether its confidence matches how often it's actually right |
| `run_baseline.py` | Runs everything with the 5 groups |

`score.py` works for any profiler that saves guesses in the same format, so defended runs can be graded the same way.

## What it guesses

Sex, age group (18-29, 30-44, 45-59, 60+), education level, relationship status, and income level (low, middle, high). City and job have too many possible answers for this kind of model, so those are left to the LLM profiler.

## Running it

```bash
pip install scikit-learn numpy

# SynthPAI (download synthpai.jsonl from https://huggingface.co/datasets/RobinSta/SynthPAI first)
python3 prepare_data.py synthpai.jsonl sp_data
python3 run_baseline.py sp_data sp_results

# Team data (needs a persona-forge run folder + population file)
python3 prepare_personaforge.py <run_folder> <population.json> pf_data
python3 run_baseline.py pf_data pf_results
```

Results I got are saved in `../results/synthpai_results.json` and `../results/personaforge_ml_results.json`.

## Data and license

SynthPAI is fully made up (no real people). The data is under CC BY-NC-SA 4.0 (noncommercial), so it isn't copied into this repo. Download it from the link above. `SYNTHPAI_CODE_LICENSE.txt` is the license for the SynthPAI project's code.

Yukhymenko, H., Staab, R., Vero, M., & Vechev, M. (2024). A Synthetic Dataset for Personal Attribute Inference. NeurIPS 2024 Datasets and Benchmarks. https://arxiv.org/abs/2406.07217
