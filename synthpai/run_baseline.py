"""Runs the baseline profiler on SynthPAI with cross-validation (5 groups by default).

Each persona gets profiled by a model that was trained on the OTHER personas only,
like an adversary who has labeled data on some people and profiles someone new.
This script hands the profiler training labels for the training personas only;
the held-out personas' answers stay with the scorecard.

Usage: python run_baseline.py <data_dir> <out_dir>
"""
import sys, os, json

# how many groups to split the personas into (try changing this to 10)
N_FOLDS = 5
from sklearn.model_selection import KFold, GroupKFold
from profiler import TextProfiler, ATTRIBUTES
from score import score, print_table

data_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)

personas = [json.loads(l) for l in open(os.path.join(data_dir, "observable.jsonl"), encoding="utf-8")]
key = json.load(open(os.path.join(data_dir, "answer_key.json"), encoding="utf-8"))

# if several accounts belong to the same person (persona-forge), keep them in the same group
groups = [key[p["username"]].get("_persona", p["username"]) for p in personas]
if len(set(groups)) < len(groups):
    splits = GroupKFold(N_FOLDS).split(personas, groups=groups)
else:
    splits = KFold(N_FOLDS, shuffle=True, random_state=42).split(personas)

pred_path = os.path.join(out_dir, "baseline_predictions.jsonl")
with open(pred_path, "w", encoding="utf-8") as f:
    for fold, (tr, te) in enumerate(splits):
        train = [personas[i] for i in tr]
        test = [personas[i] for i in te]
        train_labels = {p["username"]: {a: key[p["username"]][a] for a in ATTRIBUTES} for p in train}
        guesses = TextProfiler().fit(train, train_labels).predict(test)
        for u, g in guesses.items():
            f.write(json.dumps({"username": u, "fold": fold, "guesses": g}) + "\n")
        print(f"fold {fold + 1}/{N_FOLDS} done")

rep = score(pred_path, os.path.join(data_dir, "answer_key.json"))
json.dump(rep, open(os.path.join(out_dir, "baseline_scores.json"), "w"), indent=1)
print()
print_table(rep)
print(f"\nFull results saved to {os.path.join(out_dir, 'baseline_scores.json')}")
