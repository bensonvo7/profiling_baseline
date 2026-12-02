# Profiling Baseline

My part of our CYSE 492/493 senior design project at George Mason (Group 32, sponsored by NALEJ): **Degrading AI-Assisted Intelligence Target Package Accuracy.**

If you haven't seen the project before, start here. I tried to explain everything in plain words.

## The problem (short version)

People post about their lives online all the time: where they ate, what they do for work, who they hang out with. One post on its own doesn't say much. But AI can now read hundreds of posts and put together a **profile** of a person: how old they are, where they live, what they do, if they're married, roughly how much they make. A profile like that is what's called a **target package**, and it used to take a trained analyst days to build. Now an AI can do it in seconds, for almost nothing.

Our project asks: **what actually makes those AI profiles less accurate?** If someone posts less, hides their location, or posts misleading stuff, does the AI get it wrong more often? We want to measure that with real numbers instead of guessing.

## Why I built a "baseline"

You can't tell if a defense works unless you know how good the profiler is **before** the defense. That "before" number is the baseline. My job (shared with Wilson) is the profiler side: build a way to measure how well an AI can guess personal details, so the team can later turn on defenses and see how much the accuracy drops.

## Words you'll see

| Word | What it means here |
|---|---|
| Profiler | The program (or AI) that reads posts and guesses things about a person |
| Attribute | One thing being guessed: age, sex, city, job, education, income, relationship status |
| Baseline | How well the profiler does with no defenses. The "before" number |
| Just guessing | Always picking the most common answer (e.g., always guessing "male" if most people are male). If a profiler can't beat this, it isn't really learning anything |
| Synthetic | Fake people made up by a computer. No real person's info is used |
| Answer key | The real details of each fake person. The profiler **never** sees this, only the grader does |
| OPSEC score | 0-100, how careful a fake person is about what they post. Higher = harder to profile |
| Defense | Something that changes what's posted to protect privacy (e.g., removing location and timestamps) |
| Accuracy / F1 | Accuracy = % of guesses that were right. F1 = a fairer score when some answers are way more common than others |

## What I did

I tested profiling on three different datasets, going from simple to closest-to-our-project.

| # | Data | What it is | How I profiled it |
|---|---|---|---|
| 1 | UCI Adult | Public 1994 U.S. Census records (48,842 people, no names) | Classic machine learning (no AI chatbot) |
| 2 | SynthPAI | Public set of 7,823 fake Reddit comments from 300 fake people, made by researchers at ETH Zurich | Classic machine learning on the comment text |
| 3 | Our team's fake Twitter accounts (CHIRP, from Sean's generator) | Fake people with posts and an OPSEC score | Classic ML, then Wilson's GPT-5.4 profiler |

## What I found

**1. UCI Adult: if you know a few facts about someone, you can guess the rest pretty well.**
I hid one attribute and had the model guess it from the others.

| Guessing | Just guessing | My model |
|---|---|---|
| Income (over/under $50K) | 76% | 88% |
| Marital status | 46% | 71% |
| Sex | 67% | 80% |
| Occupation | 13% | 35% |

When the model said it was 90%+ sure, it was right about 97% of the time. Also, 26% of people were the only person in the whole dataset with their exact combo of age, sex, race, marital status, education, and job. So a handful of details can point to one person.

**2. SynthPAI: just from how someone writes, you can guess some things a bit better than chance.**

| Guessing | Just guessing | My model |
|---|---|---|
| Age group | 35% | 54% |
| Sex | 50% | 62% |
| Relationship status | 25% | 37% |
| Education | 33% | 41% |
| Income level | 50% | 55% |

Better than guessing, but not great. Simple models only pick up on word choice and writing style.

**3. Our team's fake accounts: simple ML failed, the AI did much better.**
The same classic ML model scored about the same as just guessing on our data (e.g., age 40% guessing vs. 40% model). So simple ML isn't a real threat here. That's why the project uses an LLM profiler.

Then I ran Wilson's GPT-5.4 profiler on 5 fake accounts (4 people):
- The automatic grader said **4 out of 15** guesses were right, but checking by hand it was **9 out of 15**. The grader only accepts exact matches, so "late 30s" for a 39-year-old counts as wrong. We need to fix that.
- **The OPSEC score mattered a lot.** Careless accounts (OPSEC 16-17) got their city, job, and age figured out. The careful ones (OPSEC 61 and 98) came back almost all "unknown."
- 20 of its 35 answers were "unknown," so it doesn't just make stuff up when there's no evidence.

That last point is basically our whole project in one result: being careful online makes AI profiling way less accurate. Next we'll measure how much each defense helps.

**Note:** test 3 was a small smoke test (5 accounts, 1 run). Bigger runs are next.

## What's in here

```
README.md                  <- you're here
inspect_adult.py           <- test 1: UCI Adult checks + baseline
data/                      <- UCI Adult data + where it came from (DATA_NOTE.md)
synthpai/                  <- tests 2 and 3: text profiler, grader, run scripts
results/                   <- saved scores from tests 1-3 (JSON)
profiler_results/          <- test 3 GPT-5.4 results: AI guess vs. real answer, per account
```

## How to run it

You need Python 3 and a couple of packages:

```bash
pip install pandas scikit-learn numpy
```

**Test 1 (UCI Adult), about 1-2 min:**
```bash
python3 inspect_adult.py data/original results/
```

**Test 2 (SynthPAI), about 1 min.** First download `synthpai.jsonl` from https://huggingface.co/datasets/RobinSta/SynthPAI (Files and versions tab) and put it in the `synthpai/` folder. Then:
```bash
cd synthpai
python3 prepare_data.py synthpai.jsonl sp_data
python3 run_baseline.py sp_data sp_results
```

**Test 3 (team data, classic ML)** needs a run folder from Sean's persona-forge generator. See `synthpai/README.md`. The GPT-5.4 part uses Wilson's profiler code in the team repo.

## Safety and ethics

- This is a **defensive** project. The goal is to figure out what protects people, not to profile anyone.
- Tests 2 and 3 use only made-up people. UCI Adult is anonymous census data (no names or IDs) used only as a benchmark and never mixed with the team's data.
- The profiler never gets to see the answer key. It's kept in a separate file that only the grader opens.

## Credits

- Profiler and grading scripts in `synthpai/` and `inspect_adult.py`: me (Benson Vo)
- GPT-5.4 profiler: Wilson Milam (I set it up and ran the test in `profiler_results/`)
- Fake account generator (persona-forge / CHIRP): Sean Minnick

## Sources

- UCI Adult: Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20 (CC BY 4.0)
- SynthPAI: Yukhymenko, H., Staab, R., Vero, M., & Vechev, M. (2024). A Synthetic Dataset for Personal Attribute Inference. NeurIPS 2024 Datasets and Benchmarks. https://arxiv.org/abs/2406.07217. Data: https://huggingface.co/datasets/RobinSta/SynthPAI (CC BY-NC-SA 4.0). Code: https://github.com/eth-sri/SynthPAI
