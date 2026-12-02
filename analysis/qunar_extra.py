import json, math, collections, sys
# usage (from analysis/): python3 qunar_extra.py ~/Desktop/Gard/Data/Qunar/00_Raw_Data
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["x", sys.argv[1], "/dev/null"]
src = open(os.path.join(HERE, "qunar_benchmark.py")).read()
src = src.split("# tune beta")[0]            # reuse data loading, statistics and methods; no evaluation
exec(src)
BETA["gravity"] = 1.0
from math import comb
def mcnemar(a, b):
    x = sum(1 for p, q in zip(a, b) if p and not q); y = sum(1 for p, q in zip(a, b) if q and not p); n = x + y
    if n == 0: return x, y, 1.0
    return x, y, min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
B = json.load(open(os.path.join(HERE, "qunar_benchmark.json")))
pc = B["per_case_last_hit5"]
out = {"mcnemar_last_acc5": {}}
for a, b in [("Markov (next-stop)", "City popularity"), ("Markov (next-stop)", "Markov + distance-weighted popularity"),
             ("Markov (next-stop)", "Markov by travel partner + backoff"), ("City popularity", "Distance-weighted popularity")]:
    out["mcnemar_last_acc5"][f"{a} vs {b}"] = mcnemar(pc[a], pc[b])
# per partner (all steps)
R = B["results"]
out["by_partner_all"] = {p: {m: round(R[f"all|{m}|{p}"]["acc@5"], 3) for m in ["City popularity", "Markov (next-stop)", "Markov by travel partner + backoff"]} | {"n": R[f"all|Markov (next-stop)|{p}"]["n"]}
                         for p in ["Friend(s)", "Family member(s)", "Solo", "Unrecorded"]}
# seen vs unseen transitions, candidate recall@K, same-city share (all steps)
stats = collections.defaultdict(lambda: [0, 0]); recall = collections.Counter(); n = 0; samecity = 0; seen_target = [0, 0]
for partner, s in trips["test"]:
    for t in range(1, len(s)):
        cur, tgt, seen = s[t - 1], s[t], set(s[:t]); n += 1
        samecity += city[cur] == city[tgt]
        ms = methods(cur, partner)
        known = trans[cur][tgt] > 0
        for name in ("Markov (next-stop)", "City popularity"):
            top = rank_from_scores(ms[name], seen, 5)
            k = (name, "transition seen in train" if known else "transition unseen in train")
            stats[k][0] += 1; stats[k][1] += tgt in top
        top100 = rank_from_scores(ms["Markov + distance-weighted popularity"], seen, 100)
        for K in (10, 20, 50, 100): recall[K] += tgt in top100[:K]
out["by_transition_seen"] = {f"{a} | {b}": {"n": v[0], "acc@5": round(v[1] / v[0], 3)} for (a, b), v in stats.items()}
out["candidate_recall_markov_plus_gravity"] = {K: round(recall[K] / n, 3) for K in (10, 20, 50, 100)}
out["next_stop_same_city_test"] = round(samecity / n, 3)
json.dump(out, open(os.path.join(HERE, "qunar_extra.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
