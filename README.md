# Profiling Baseline

My part of our CYSE 492/493 senior design project at George Mason (Group 32, sponsored by NALEJ): Degrading AI-Assisted Intelligence Target Package Accuracy.

## What the project is about

AI can read a bunch of someone's social media posts and guess personal things about them, like their age, city, job, relationship status, or income. Put together, that's basically a profile of the person (a "target package"). Our project is looking at what makes those AI profiles less accurate, like posting less, hiding location info, or posting misleading stuff, and measuring how much each one actually helps.

## My part

Wilson and I are on the profiler side. Before the team can test any defenses, we need to know how accurate the profiler is with no defenses at all. That's the baseline. Later, when defenses are added, we compare against it to see how much accuracy drops.

## Terms

| Term | Meaning |
|---|---|
| Profiler | The program or AI that reads posts and guesses things about a person |
| Attribute | One thing being guessed (age, sex, city, job, education, income, relationship status) |
| Baseline | How well the profiler does with no defenses |
| Just guessing | Always picking the most common answer. If a profiler can't beat this, it isn't really learning anything |
| Synthetic | Fake people made by a computer, no real people |
| Answer key | The real details of each fake person. Only the grader uses it, the profiler never sees it |
| OPSEC score | 0-100, how careful a fake person is about what they post. Higher means harder to profile |
| Defense | A change to what's posted to protect privacy (ex: removing location and timestamps) |
| Accuracy / F1 | Accuracy is the % of guesses that were right. F1 is a fairer score when some answers are a lot more common than others |

## What I tested

| # | Data | What it is | How I profiled it |
|---|---|---|---|
| 1 | UCI Adult | Public 1994 U.S. Census data, 48,842 people, no names | Machine learning (scikit-learn) |
| 2 | SynthPAI | Public dataset of 7,823 fake Reddit comments from 300 fake people, made by ETH Zurich | Machine learning on the comment text |
| 3 | Our team's fake Twitter accounts (CHIRP, from Sean's generator) | Fake people with posts and an OPSEC score | Machine learning, then Wilson's GPT-5.4 profiler |

## Results

### 1. UCI Adult

I hid one attribute and had the model guess it using the rest. For sex and marital status I also hid the "relationship" column, since values like "Husband" or "Wife" basically give the answer away. The model column is gradient boosting, which did the best of the two models I tried.

| Attribute | Just guessing | Model |
|---|---|---|
| Income (over/under $50K) | 76% | 88% |
| Marital status | 46% | 71% |
| Sex | 67% | 80% |
| Occupation | 13% | 35% |

When the model was 90%+ confident, it was usually right (98% for income, 96% for sex and marital status). Occupation was the exception, it was only right about half the time even when it was that confident. Also, 26% of people had a combination of age, sex, race, marital status, education, and job that nobody else in the dataset had.

### 2. SynthPAI

Here the model only had the comment text to go off of.

| Attribute | Just guessing | Model |
|---|---|---|
| Age group | 35% | 54% |
| Sex | 50% | 62% |
| Relationship status | 25% | 37% |
| Education | 33% | 41% |
| Income level | 50% | 55% |

It beat guessing on everything, but mostly by small amounts. Age group was the biggest jump. It only really picks up on word choice and writing style.

### 3. Team data

The same machine learning model did about the same as just guessing on our fake accounts, and on sex it actually did worse (53% guessing vs. 45% model). So a simple model like this isn't much of a threat on our data. The LLM profiler is the one that matters.

I also ran Wilson's GPT-5.4 profiler on 5 accounts (4 fake people):
- The grader scored it 4/15, but when I checked by hand it was 9/15. The grader only counts exact matches, so "late 30s" for someone who's 39 gets marked wrong. This needs to be fixed.
- The accounts with low OPSEC scores (16-17) got their city right every time, and age and job were right or close on most of them. The ones with high scores (61 and 98) came back mostly "unknown."
- 20 of the 35 answers were "unknown." It said unknown a lot instead of guessing, but some of the guesses it did make were wrong (income was 0 for 2).

This was only a small test (5 accounts, 1 run). Bigger runs are next.

## Files

```
inspect_adult.py      test 1 (UCI Adult)
data/                 UCI Adult data and DATA_NOTE.md
synthpai/             tests 2 and 3 (profiler, grader, run scripts)
results/              saved scores from tests 1-3
profiler_results/     GPT-5.4 test, AI guess vs. real answer for each account
```

## How to run

```bash
pip install pandas scikit-learn numpy
```

Test 1 (UCI Adult, 1-2 min):
```bash
python3 inspect_adult.py data/original results/
```

Test 2 (SynthPAI, about 1 min). Download `synthpai.jsonl` from https://huggingface.co/datasets/RobinSta/SynthPAI (Files and versions tab) and put it in `synthpai/`, then:
```bash
cd synthpai
python3 prepare_data.py synthpai.jsonl sp_data
python3 run_baseline.py sp_data sp_results
```

Test 3 needs a run folder from Sean's persona-forge generator (see `synthpai/README.md`). The GPT-5.4 profiler code is in the team repo.

## Data and safety

- Tests 2 and 3 only use fake people.
- UCI Adult is anonymous census data (no names or IDs). It's only used as a benchmark and isn't mixed with the team's data.
- The profiler never sees the answer key, it's in a separate file only the grader opens.
- The project is defensive. The point is to figure out what protects people.

## Credits

- `inspect_adult.py` and the scripts in `synthpai/`: Benson Vo
- GPT-5.4 profiler: Wilson Milam (I set it up and ran the test in `profiler_results/`)
- persona-forge / CHIRP generator: Sean Minnick

## Sources

- Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20 (CC BY 4.0)
- Yukhymenko, H., Staab, R., Vero, M., & Vechev, M. (2024). A Synthetic Dataset for Personal Attribute Inference. NeurIPS 2024 Datasets and Benchmarks. https://arxiv.org/abs/2406.07217. Data: https://huggingface.co/datasets/RobinSta/SynthPAI (CC BY-NC-SA 4.0)
