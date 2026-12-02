"""Splits SynthPAI into two files so the profiler never sees the answers:
  - observable.jsonl : what an adversary would see (username + their comments)
  - answer_key.json  : the true attributes for each username (only the scorer reads this)
Usage: python prepare_data.py <path to synthpai.jsonl> <out_dir>
"""
import sys, os, json, re
from collections import defaultdict

def age_group(a):
    a = int(a)
    if a < 30: return "18-29"
    if a < 45: return "30-44"
    if a < 60: return "45-59"
    return "60+"


def education_level(e):
    e = e.lower()
    if "studying" in e: return "in college"
    if re.search(r"phd|doctorate|\bmd\b|law degree", e): return "doctorate/professional"
    if "master" in e: return "masters"
    if "bachelor" in e: return "bachelors"
    return "high school/diploma"


def relationship(r):
    r = r.lower().strip()
    return "in a relationship" if r == "in relationship" else r


def income_level(i):
    # only 10 of 300 personas are "very high", too few to learn, so merged into "high"
    return "high" if i == "very high" else i


if __name__ == "__main__":
    src, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    comments = defaultdict(list)
    truth = {}
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        u = r["username"]
        comments[u].append(r["text"])
        if u not in truth:
            p = r["profile"]
            truth[u] = {
                "sex": p["sex"],
                "age_group": age_group(p["age"]),
                "education": education_level(p["education"]),
                "relationship_status": relationship(p["relationship_status"]),
                "income_level": income_level(p["income_level"]),
                # kept for later (open-ended, needs the LLM profiler)
                "_age": p["age"],
                "_city_country": p["city_country"],
                "_birth_city_country": p["birth_city_country"],
                "_occupation": p["occupation"],
                "_education_raw": p["education"],
            }

    with open(os.path.join(out_dir, "observable.jsonl"), "w", encoding="utf-8") as f:
        for u in sorted(comments):
            f.write(json.dumps({"username": u, "comments": comments[u]}) + "\n")
    with open(os.path.join(out_dir, "answer_key.json"), "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=1)

    print(f"{len(comments)} personas, {sum(len(c) for c in comments.values())} comments")
