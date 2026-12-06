"""Two checks on the Qunar benchmark, no LLM:
1. Test year: scores on 2019 trips only (before COVID-19) vs 2020-2021.
2. Popularity bias: share of each method's top-5 suggestions outside the city's 20 most visited attractions
   (training counts), compared with the share among the stops tourists actually chose next.
Usage: python3 analysis/qunar_robustness.py <Qunar/00_Raw_Data> analysis/qunar_robustness.json
"""
import collections, csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D, RESULT_PATH = sys.argv[1], sys.argv[2]
sys.argv = ["x", D, "/dev/null"]
exec(open(os.path.join(HERE, "qunar_benchmark.py")).read().split("# tune beta")[0])
BETA["gravity"] = 1.0                                   # chosen on the 2018 validation year

# test trips again, tagged with their departure year (same cleaning as the benchmark)
test_by_year = collections.defaultdict(list)
for r in csv.DictReader(open(f"{D}/Visit_Sequences_V2.csv", encoding="utf-8-sig")):
    y = year(r["Departure_Date"]); s = [p for p in r["Visit_Sequence"].split(";") if p in idx]
    s = [p for k, p in enumerate(s) if k == 0 or p != s[k - 1]]
    if y is None or not (2019 <= y <= 2021) or not (3 <= len(s) <= 60): continue
    test_by_year["2019" if y == 2019 else "2020-2021"].append((r["Travel_Partners"], [idx[p] for p in s]))

# each city's 20 most visited attractions in training
top20 = np.zeros(N, dtype=bool)
by_city = collections.defaultdict(list)
for j in range(N): by_city[city[j]].append(j)
for c, js in by_city.items():
    for j in sorted(js, key=lambda j: -pop[j])[:20]: top20[j] = True

NAMES = ["Global popularity", "City popularity", "Nearest attraction", "Distance-weighted popularity",
         "Markov (next-stop)", "Markov + distance-weighted popularity", "Markov by travel partner + backoff"]
out = {"test_years": {}, "popularity_bias": {}}
for label, data in [("2019", test_by_year["2019"]), ("2020-2021", test_by_year["2020-2021"])]:
    hit = collections.Counter(); n = 0; unseen = 0; seen_hit = [0, 0]; unseen_hit = [0, 0]
    tail = collections.Counter(); slots = 0; true_tail = 0
    for partner, s in data:
        for t in range(1, len(s)):
            cur, tgt, vis = s[t - 1], s[t], set(s[:t]); n += 1
            new = trans[cur][tgt] == 0; unseen += new; true_tail += not top20[tgt]
            for name, sc in methods(cur, partner).items():
                top = rank_from_scores(sc, vis, 5); h = tgt in top; hit[name] += h
                tail[name] += sum(1 for j in top if not top20[j])
                if name == "Markov (next-stop)":
                    (unseen_hit if new else seen_hit)[0] += h; (unseen_hit if new else seen_hit)[1] += 1
            slots += 5
    out["test_years"][label] = {"trips": len(data), "moves": n, "unseen_move_share": round(unseen / n, 3),
                                "acc5": {k: round(hit[k] / n, 3) for k in NAMES},
                                "markov_acc5_seen": round(seen_hit[0] / seen_hit[1], 3),
                                "markov_acc5_unseen": round(unseen_hit[0] / unseen_hit[1], 3)}
    out["popularity_bias"][label] = {"true_next_stop_outside_city_top20": round(true_tail / n, 3),
                                     "suggestions_outside_city_top20": {k: round(tail[k] / slots, 3) for k in NAMES}}
json.dump(out, open(RESULT_PATH, "w"), indent=1)
print(json.dumps(out, indent=1))
