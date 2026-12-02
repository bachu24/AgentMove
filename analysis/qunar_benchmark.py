"""Next-attraction benchmark on Qunar tourist trips (thesis evaluation 1: trajectory benchmark).

Task: given the stops of a trip so far, rank the next attraction among all 23,736.
Split by departure date (no leakage from the future):
  train: 2010-01-01 .. 2017-12-31   validation: 2018 (tune beta)   test: 2019-01-01 .. 2021-12-31
Targets: every next stop after at least 1 previous stop ("all steps") and the last stop of each trip ("last stop").
Already-visited stops of the same trip are excluded from every method's ranking (tourists rarely revisit).
"""
import csv, collections, json, math, sys, random
import numpy as np

D = sys.argv[1]; OUT = sys.argv[2]
K = 10
pois = {r["Encrypted_ID"]: r for r in csv.DictReader(open(f"{D}/POIs_V2.csv", encoding="utf-8-sig"))}
ids = list(pois); idx = {p: i for i, p in enumerate(ids)}
lat = np.radians(np.array([float(pois[p]["Latitude_GCJ02"]) for p in ids])); lon = np.radians(np.array([float(pois[p]["Longitude_GCJ02"]) for p in ids]))
city = np.array([pois[p]["City_EN"] for p in ids])
def dist_km(i):  # haversine from POI i to all POIs
    a = np.sin((lat - lat[i]) / 2) ** 2 + np.cos(lat[i]) * np.cos(lat) * np.sin((lon - lon[i]) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))

def year(d):
    try: return int(d.split("/")[0])
    except Exception: return None
trips = {"train": [], "val": [], "test": []}
for r in csv.DictReader(open(f"{D}/Visit_Sequences_V2.csv", encoding="utf-8-sig")):
    y = year(r["Departure_Date"]); s = [p for p in r["Visit_Sequence"].split(";") if p in idx]
    s = [p for k, p in enumerate(s) if k == 0 or p != s[k - 1]]          # drop immediate repeats
    if y is None or not (2010 <= y <= 2021) or not (3 <= len(s) <= 60): continue
    part = "train" if y <= 2017 else ("val" if y == 2018 else "test")
    trips[part].append((r["Travel_Partners"], [idx[p] for p in s]))

# ---- statistics learned from training trips only ----
N = len(ids)
pop = np.zeros(N); trans = collections.defaultdict(collections.Counter); trans_p = collections.defaultdict(collections.Counter)
for partner, s in trips["train"]:
    for p in s: pop[p] += 1
    for a, b in zip(s, s[1:]):
        trans[a][b] += 1; trans_p[(partner, a)][b] += 1
city_ids = {c: np.where(city == c)[0] for c in set(city)}

def rank_from_scores(score, exclude, k=K):
    score = score.astype(float).copy(); score[list(exclude)] = -np.inf
    top = np.argpartition(-score, k)[:k]; return top[np.argsort(-score[top])].tolist()

def markov_scores(cur, table_key, table):
    sc = np.zeros(N); c = table.get(table_key)
    if c:
        for b, n in c.items(): sc[b] = n
    return sc

BETA = {"gravity": None}
def methods(cur, partner):
    d = dist_km(cur)
    same_city = (city == city[cur]).astype(float)
    grav = lambda beta: (pop + 1) / (d + 1.0) ** beta
    m = markov_scores(cur, cur, trans)
    mp = markov_scores(cur, (partner, cur), trans_p)
    eps = 1e-6
    return {
        "Global popularity": pop + eps * same_city,
        "City popularity": pop * same_city + eps * pop,
        "Nearest attraction": -d,
        "Distance-weighted popularity": grav(BETA["gravity"]),
        "Markov (next-stop)": m + eps * pop * same_city,
        "Markov + distance-weighted popularity": m * 1e6 + grav(BETA["gravity"]),
        "Markov by travel partner + backoff": mp * 1e12 + m * 1e6 + grav(BETA["gravity"]),
    }

def evaluate(part, beta=None, only=None, sample=None, seed=0):
    if beta is not None: BETA["gravity"] = beta
    res = collections.defaultdict(lambda: {"n": 0, "h1": 0, "h5": 0, "h10": 0, "ndcg5": 0.0, "mrr10": 0.0})
    per_case = collections.defaultdict(list)
    data = trips[part]
    if sample: random.Random(seed).shuffle(data); data = data[:sample]
    for partner, s in data:
        for t in range(1, len(s)):
            cur, target, seen = s[t - 1], s[t], set(s[:t])
            last = t == len(s) - 1
            for name, sc in methods(cur, partner).items():
                if only and name not in only: continue
                top = rank_from_scores(sc, seen)
                r = top.index(target) + 1 if target in top else 0
                for scope in ("all", "last") if last else ("all",):
                    key = (scope, name, "ALL"); key_p = (scope, name, partner)
                    for kk in (key, key_p):
                        e = res[kk]; e["n"] += 1; e["h1"] += r == 1; e["h5"] += 0 < r <= 5; e["h10"] += 0 < r <= 10
                        e["ndcg5"] += 1 / math.log2(r + 1) if 0 < r <= 5 else 0; e["mrr10"] += 1 / r if r else 0
                    if scope == "last": per_case[name].append(0 < r <= 5)
    return res, per_case

# tune beta of the distance-weighted popularity on validation (last stops, 3,000 trips)
best = None
for beta in (0.5, 1.0, 1.5, 2.0, 3.0):
    r, _ = evaluate("val", beta=beta, only={"Distance-weighted popularity"}, sample=1000)
    acc5 = r[("all", "Distance-weighted popularity", "ALL")]["h5"] / r[("all", "Distance-weighted popularity", "ALL")]["n"]
    print(f"val beta={beta}: acc@5={acc5:.4f}", flush=True)
    if best is None or acc5 > best[1]: best = (beta, acc5)
BETA["gravity"] = best[0]
res, per_case = evaluate("test")

# cold start: test targets never seen in training
tt = [b for _, s in trips["test"] for b in s[1:]]
out = {"split": {k: len(v) for k, v in trips.items()}, "beta": best[0],
       "test_targets_unseen_in_train": sum(pop[b] == 0 for b in tt) / len(tt),
       "test_transitions_unseen_in_train": sum(1 for _, s in trips["test"] for a, b in zip(s, s[1:]) if trans[a][b] == 0) / len(tt),
       "results": {f"{sc}|{m}|{p}": {"n": e["n"], "acc@1": e["h1"] / e["n"], "acc@5": e["h5"] / e["n"], "acc@10": e["h10"] / e["n"],
                                     "ndcg@5": e["ndcg5"] / e["n"], "mrr@10": e["mrr10"] / e["n"]} for (sc, m, p), e in res.items()},
       "per_case_last_hit5": {m: [int(x) for x in v] for m, v in per_case.items()}}
json.dump(out, open(OUT, "w"))
print(json.dumps({k: out[k] for k in ("split", "beta", "test_targets_unseen_in_train", "test_transitions_unseen_in_train")}))
for (sc, m, p), e in sorted(res.items()):
    if p == "ALL": print(f"{sc:5} {m:42} n={e['n']:6} acc@1={e['h1']/e['n']:.3f} acc@5={e['h5']/e['n']:.3f} acc@10={e['h10']/e['n']:.3f} ndcg@5={e['ndcg5']/e['n']:.3f}")
