"""Converts a persona-forge run (Sean's generator) into the same two files the
profiler and scorecard use:
  - observable.jsonl : one line per account (account id + its post texts). Built from
                       observations/ only.
  - answer_key.json  : true attributes per account, looked up through the run's
                       answer_key/ and the population file. Only the scorecard uses this.
Accounts that belong to the same persona are tagged with "_persona", so cross-validation
keeps them together (otherwise the model could "cheat" by matching a person's other account).

Usage: python prepare_personaforge.py <run_dir> <population.json> <out_dir>
"""
import sys, os, json
from collections import defaultdict
from prepare_data import age_group, relationship


def education_level(e):
    e = e.lower()
    if "studying" in e or "currently" in e: return "in college"
    if any(w in e for w in ("phd", "doctorate", "md ", "law degree", "jd")): return "doctorate/professional"
    if "master" in e: return "masters"
    if "bachelor" in e: return "bachelors"
    if "associate" in e: return "associates"
    if "trade" in e or "certif" in e: return "trade/certificate"
    return "high school/diploma"


run_dir, pop_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)

# --- what an adversary can see ---
posts = defaultdict(list)
for line in open(os.path.join(run_dir, "observations", "chirp_posts.jsonl"), encoding="utf-8"):
    p = json.loads(line)
    posts[p["account_id"]].append(p["text"])

# --- answers (scorecard only) ---
key = json.load(open(os.path.join(run_dir, "answer_key", "chirp.json"), encoding="utf-8"))
pop = json.load(open(pop_path, encoding="utf-8"))
truth = {}
for acct, pid in key["account_to_persona"].items():
    a = pop[pid]["attributes"]
    truth[acct] = {
        "sex": a["sex"],
        "age_group": age_group(a["age"]),
        "education": education_level(a["education"]),
        "relationship_status": relationship(a["relationship_status"]),
        "income_level": a["income_level"],
        "_persona": pid,
        "_tier": pop[pid]["tier"],
        "_opsec": pop[pid]["opsec"],
        "_city_country": a["city_country"],
        "_birth_city_country": a["birth_city_country"],
        "_occupation": a["occupation"],
    }

with open(os.path.join(out_dir, "observable.jsonl"), "w", encoding="utf-8") as f:
    for acct in sorted(posts):
        f.write(json.dumps({"username": acct, "comments": posts[acct]}) + "\n")
with open(os.path.join(out_dir, "answer_key.json"), "w", encoding="utf-8") as f:
    json.dump(truth, f, indent=1)

print(f"{len(posts)} accounts, {sum(len(v) for v in posts.values())} posts, "
      f"{len(set(t['_persona'] for t in truth.values()))} personas")
