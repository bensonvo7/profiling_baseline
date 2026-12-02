# Text Profiler (SynthPAI and team data)

This is tests 2 and 3 from the main README. It's a simple profiler that reads someone's posts and guesses things about them, and a grader that checks the guesses. It doesn't need an API, so anyone can run it.

## How it works

1. The data gets split into two files. One has only what someone outside could see (usernames and posts). The other is the answer key with each person's real details. The profiler only gets the first one.
2. The people are split into 5 groups. The profiler trains on 4 groups and guesses on the 5th, which it hasn't seen. This repeats until everyone has been guessed once (5-fold cross-validation).
3. The grader compares the guesses to the answer key and to just guessing the most common answer.

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | Splits SynthPAI into the posts file and the answer key |
| `prepare_personaforge.py` | Same thing for our team's fake Twitter accounts (Sean's persona-forge). If one fake person has two accounts, both stay in the same group so the model can't match them |
| `profiler.py` | The profiler. Uses word choice and writing style to give a top 3 guess and a confidence |
| `score.py` | The grader (accuracy, top 3, F1, gain over guessing, and whether the confidence lines up with how often it's right) |
| `run_baseline.py` | Runs everything with the 5 groups |

`score.py` works with any profiler that saves guesses in the same format, so defended runs can be graded the same way.

## What it guesses

Sex, age group (18-29, 30-44, 45-59, 60+), education level, relationship status, and income level (low, middle, high). City and job have too many possible answers for this model, so those are left for the LLM profiler.

## Running it

```bash
pip install scikit-learn numpy

# SynthPAI (download synthpai.jsonl from https://huggingface.co/datasets/RobinSta/SynthPAI first)
python3 prepare_data.py synthpai.jsonl sp_data
python3 run_baseline.py sp_data sp_results

# Team data (needs a persona-forge run folder and population file)
python3 prepare_personaforge.py <run_folder> <population.json> pf_data
python3 run_baseline.py pf_data pf_results
```

My results are in `../results/synthpai_results.json` and `../results/personaforge_ml_results.json`.

## Data and license

SynthPAI is all fake people. The data is under CC BY-NC-SA 4.0 (noncommercial), so it's not copied into this repo, you have to download it. `SYNTHPAI_CODE_LICENSE.txt` is the license for the SynthPAI project's code.

Yukhymenko, H., Staab, R., Vero, M., & Vechev, M. (2024). A Synthetic Dataset for Personal Attribute Inference. NeurIPS 2024 Datasets and Benchmarks. https://arxiv.org/abs/2406.07217
