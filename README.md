# Profiling Baseline

This is part of our CYSE 492/493 senior design project (Group 32, sponsored by NALEJ) on degrading AI-assisted target package accuracy.

This repo has my baseline profiling work: a machine learning baseline on the UCI Adult dataset, and results from running the team's GPT-5.4 profiler on our synthetic personas.

**Heads up:** this is real 1994 Census data (no names or IDs). We're only using it as a benchmark. It's not part of our synthetic persona dataset and shouldn't get mixed into it.

## What's in here

- `data/adult.csv` - the full dataset (48,842 rows) with column names added so it's easy to read
- `data/original/` - the original files straight from UCI
- `data/DATA_NOTE.md` - where the data came from and the license
- `inspect_adult.py` - the script I used to go through the data
- `profiler_results/baseline_5_comparison.txt` - first LLM profiler test on 5 synthetic accounts: what the AI guessed vs. the real answer, plus a score table

## What the script does

It basically does two things:

1. **Checks the data.** Missing values, duplicates, how each column is spread out, and which columns are closely tied to each other.
2. **Runs a quick baseline test.** It hides one attribute (income, sex, marital status, or occupation) and tries to guess it from the rest. It compares just guessing the most common answer vs. two models (logistic regression and gradient boosting), and reports accuracy, precision, recall, F1, and how confident the model is when it's right vs. wrong.

It also checks how many people can be singled out just by combining a few attributes like age, sex, race, and education.

## LLM profiler test (synthetic personas)

I ran Wilson's GPT-5.4 profiler on 5 accounts from our synthetic Twitter dataset (no defenses yet). It only sees the posts, never the answer key.

- The strict grader gave it 4/15, but checking by hand it was 9/15 (it counts close answers like "late 30s" for a 39-year-old as wrong)
- Accounts with low OPSEC scores (16-17) got profiled pretty well. The high-OPSEC ones (61 and 98) came back mostly "unknown"
- This was just a smoke test (5 accounts, 1 run). Bigger runs are next

## How to run it

```bash
pip install pandas scikit-learn
python3 inspect_adult.py data/original results/
```

Results print out and also save to `results/adult_inspection.json`.

## Citation

The dataset is under a CC BY 4.0 license, so it has to be cited:

Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

Official page: https://archive.ics.uci.edu/dataset/2/adult
