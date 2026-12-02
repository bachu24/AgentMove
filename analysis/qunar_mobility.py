"""First mobility analysis of the Qunar tourist trips (dataset C6). Stdlib only."""
import csv, collections, json, math, statistics, sys
D = sys.argv[1]
def hav(a, b):
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    h = math.sin((p2-p1)/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(math.radians(lo2-lo1)/2)**2
    return 2*6371*math.asin(math.sqrt(h))
pois = {r["Encrypted_ID"]: r for r in csv.DictReader(open(f"{D}/POIs_V2.csv", encoding="utf-8-sig"))}
pos = {k: (float(v["Latitude_GCJ02"]), float(v["Longitude_GCJ02"])) for k, v in pois.items()}
rows = list(csv.DictReader(open(f"{D}/Visit_Sequences_V2.csv", encoding="utf-8-sig")))
def season(d):
    try: m = int(d.split("/")[1])
    except Exception: return "unknown"
    return {12:"Winter",1:"Winter",2:"Winter",3:"Spring",4:"Spring",5:"Spring",6:"Summer",7:"Summer",8:"Summer"}.get(m, "Autumn")
out = {}
# clean: departure 2010-2021, 2-60 stops
clean = [r for r in rows if r["Departure_Date"][:4].isdigit() and 2010 <= int(r["Departure_Date"][:4]) <= 2021
         and 2 <= len(r["Visit_Sequence"].split(";")) <= 60]
out["trips_raw"], out["trips_clean"] = len(rows), len(clean)
seqs = [r["Visit_Sequence"].split(";") for r in clean]
L = [len(s) for s in seqs]
out["stops_hist"] = collections.Counter(min(l, 20) for l in L)
steps = []; trip_km = []; rog = []; same_city = 0; nsteps = 0; repeat_trips = 0
for s in seqs:
    pts = [pos[p] for p in s]
    d = [hav(a, b) for a, b in zip(pts, pts[1:])]
    steps += d; trip_km.append(sum(d))
    c = (statistics.mean(p[0] for p in pts), statistics.mean(p[1] for p in pts))
    rog.append(math.sqrt(statistics.mean(hav(p, c)**2 for p in pts)))
    for a, b in zip(s, s[1:]):
        nsteps += 1; same_city += pois[a]["City_EN"] == pois[b]["City_EN"]
    repeat_trips += len(set(s)) < len(s)
q = lambda x, p: sorted(x)[int(p*(len(x)-1))]
out["step_km"] = {"median": q(steps,.5), "p75": q(steps,.75), "p90": q(steps,.9), "share_under_5km": sum(x<5 for x in steps)/len(steps), "share_over_100km": sum(x>100 for x in steps)/len(steps)}
out["step_km_bins"] = collections.Counter(next(lbl for lim, lbl in [(1,"<1"),(2,"1-2"),(5,"2-5"),(10,"5-10"),(20,"10-20"),(50,"20-50"),(100,"50-100"),(1e9,">100")] if x < lim) for x in steps)
out["trip_km_median"], out["rog_km_median"] = q(trip_km,.5), q(rog,.5)
out["next_stop_same_city"] = same_city/nsteps
out["trips_revisiting_a_poi"] = repeat_trips/len(seqs)
# popularity concentration
vis = collections.Counter(p for s in seqs for p in s); tot = sum(vis.values()); top = vis.most_common()
out["pois_visited"] = len(vis)
out["share_visits_top1pct_pois"] = sum(c for _, c in top[:len(top)//100])/tot
out["share_visits_top10pct_pois"] = sum(c for _, c in top[:len(top)//10])/tot
out["pois_visited_once"] = sum(1 for _, c in top if c == 1)/len(top)
out["top10_pois"] = [(pois[p]["Name_EN"], pois[p]["City_EN"], c) for p, c in top[:10]]
# predictability of the next stop (first-order Markov, train 80% / test 20% by trip order)
cut = int(len(seqs)*.8); trans = collections.defaultdict(collections.Counter)
for s in seqs[:cut]:
    for a, b in zip(s, s[1:]): trans[a][b] += 1
hit1 = hit5 = n = cov = 0
for s in seqs[cut:]:
    for a, b in zip(s, s[1:]):
        n += 1; nxt = [x for x, _ in trans[a].most_common(5)]
        cov += bool(nxt); hit1 += nxt[:1] == [b]; hit5 += b in nxt
out["markov_next_stop"] = {"acc@1": hit1/n, "acc@5": hit5/n, "prev_stop_seen_in_train": cov/n, "test_steps": n}
# by partner and season
grp = collections.defaultdict(lambda: {"trips": 0, "stops": [], "km": [], "cats": collections.Counter()})
for r, s in zip(clean, seqs):
    for key in ("P:" + r["Travel_Partners"], "S:" + season(r["Departure_Date"])):
        g = grp[key]; g["trips"] += 1; g["stops"].append(len(s))
        pts = [pos[p] for p in s]; g["km"].append(sum(hav(a, b) for a, b in zip(pts, pts[1:])))
        for p in s:
            for c in pois[p]["Label_EN"].split(";"):
                if c: g["cats"][c] += 1
out["groups"] = {k: {"trips": g["trips"], "mean_stops": statistics.mean(g["stops"]), "median_trip_km": q(g["km"], .5),
                     "top_cats": [(c, round(n/sum(g["cats"].values()), 3)) for c, n in g["cats"].most_common(4)]} for k, g in sorted(grp.items())}
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
