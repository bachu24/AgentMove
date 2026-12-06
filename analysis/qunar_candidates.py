"""Offline choice of the candidate list for the LLM re-ranker (no LLM calls).
For every test trip's last stop, checks how often each 20-candidate list contains the true next attraction,
separately for moves seen and never seen in training.
Usage: python3 analysis/qunar_candidates.py <Qunar/00_Raw_Data>
"""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["x", sys.argv[1], "/dev/null"]
exec(open(os.path.join(HERE, "qunar_benchmark.py")).read().split("# tune beta")[0])
BETA["gravity"] = 1.0

def fill(first, rest, n_first, total=20):
    out = list(first[:n_first])
    for j in rest:
        if len(out) >= total: break
        if j not in out: out.append(j)
    return out

res = collections.defaultdict(collections.Counter)
for partner, s in trips["test"]:
    cur, tgt, seen = s[-2], s[-1], set(s[:-1]); g = "seen" if trans[cur][tgt] > 0 else "unseen"
    ms = methods(cur, partner)
    mg = rank_from_scores(ms["Markov + distance-weighted popularity"], seen, 40)
    mk = [j for j in rank_from_scores(ms["Markov (next-stop)"], seen, 40) if trans[cur][j] > 0]
    gr = rank_from_scores(ms["Distance-weighted popularity"], seen, 40)
    cp = rank_from_scores(ms["City popularity"], seen, 40)
    lists = {"Markov + distance-weighted pop., top 20": mg[:20],
             "10 Markov + 10 distance-weighted pop.": fill(mk, gr, 10),
             "10 Markov + 10 city popularity (used)": fill(mk, cp, 10),
             "Distance-weighted pop., top 20": gr[:20]}
    for k, c in lists.items():
        res[k][g] += tgt in c; res[k][g + "_n"] += 1
out = {k: {"seen": round(v["seen"] / v["seen_n"], 3), "unseen": round(v["unseen"] / v["unseen_n"], 3),
           "all": round((v["seen"] + v["unseen"]) / (v["seen_n"] + v["unseen_n"]), 3)} for k, v in res.items()}
print(json.dumps(out, indent=1))
