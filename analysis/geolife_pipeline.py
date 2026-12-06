"""GeoLife run of the GPS/CDR mobility pipeline, measured per user-day.

GeoLife users log GPS for months or years, while the Nanjing phone sample covers one day per phone.
To compare like with like, every measure is computed for each (user, local day) with at least one stay,
using the same stay-point, place, entropy, trip and tourist-stop rules as mobility_pipeline.py.

Usage (whole dataset in one go, e.g. on a laptop):
  python3 analysis/geolife_pipeline.py "<.../Geolife Trajectories 1.3/Data>" analysis/geolife_pipeline.json <POIs_V2.csv>
Chunked (for machines with short time limits):
  python3 analysis/geolife_pipeline.py DATA PARTS/part_000.jsonl POIs_V2.csv --users 0:20
  python3 analysis/geolife_pipeline.py --merge PARTS analysis/geolife_pipeline.json
"""
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mobility_pipeline import (PLACE_CELL_M, OD_CELL_M, ATTRACTION_RADIUS_M,  # noqa: E402
                               stay_points, cell, hav_m, load_attractions)

DAY = 86400
BEIJING = 8 * 3600                       # GeoLife times are GMT; local time = GMT + 8 h


def read_user(udir):
    """All points of one user as (t, t, lat, lon), local time, sorted. Field 5 = days since 1899-12-30."""
    pts = []
    tdir = os.path.join(udir, "Trajectory")
    for fn in sorted(os.listdir(tdir)):
        with open(os.path.join(tdir, fn)) as f:
            for i, line in enumerate(f):
                if i < 6:
                    continue
                p = line.split(",")
                if len(p) < 7:
                    continue
                lat, lon = float(p[0]), float(p[1])
                if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                    continue
                t = (float(p[4]) - 25569) * DAY + BEIJING
                pts.append((t, t, lat, lon))
    pts.sort()
    return pts


def user_days(uid, pts, attractions):
    """Stay detection on the user's whole record, then measures per local day of each stay's start."""
    stays = stay_points(pts)
    if not stays:
        return []
    lat0 = stays[0][2]
    # home over the whole record: most time between 00:00 and 06:00 local
    night = collections.Counter()
    for t0, t1, la, lo in stays:
        d0 = t0 % DAY
        if d0 < 6 * 3600:
            ov = min(d0 + (t1 - t0), 6 * 3600) - d0
            if ov > 0:
                night[cell(la, lo, PLACE_CELL_M, lat0)] += ov
    home = night.most_common(1)[0][0] if night else None
    by_day = collections.defaultdict(list)
    for s in stays:
        by_day[int(s[0] // DAY)].append(s)
    rows = []
    for day, st in sorted(by_day.items()):
        dur = collections.Counter(); seq = []
        for t0, t1, la, lo in st:
            t1 = min(t1, (day + 1) * DAY)                 # clip a stay at midnight
            c = cell(la, lo, PLACE_CELL_M, lat0); dur[c] += max(t1 - t0, 1); seq.append((c, la, lo))
        W = sum(dur.values())
        w = [max(min(t1, (day + 1) * DAY) - t0, 1) for t0, t1, _, _ in st]
        cy = sum(s[2] * x for s, x in zip(st, w)) / sum(w); cx = sum(s[3] * x for s, x in zip(st, w)) / sum(w)
        rog = math.sqrt(sum(x * hav_m(s[2], s[3], cy, cx) ** 2 for s, x in zip(st, w)) / sum(w)) / 1000
        ps = [d / W for d in dur.values()]
        trips = [(a, b) for a, b in zip(seq, seq[1:]) if a[0] != b[0]]
        tour = None
        if attractions:
            tour = False
            for c, la, lo in seq:
                if c == home:
                    continue
                for name, ala, alo in attractions:
                    if abs(ala - la) < 0.003 and abs(alo - lo) < 0.004 and hav_m(la, lo, ala, alo) <= ATTRACTION_RADIUS_M:
                        tour = name; break
                if tour:
                    break
        rows.append({
            "user": uid, "day": day, "stays": len(st), "places": len(dur), "rog_km": rog,
            "entropy": -sum(p * math.log2(p) for p in ps if p > 0), "entropy_rand": math.log2(len(dur)),
            "top_share": max(ps), "trips": len(trips),
            "trip_km": [hav_m(a[1], a[2], b[1], b[2]) / 1000 for a, b in trips],
            "od": [[list(cell(a[1], a[2], OD_CELL_M, lat0)), list(cell(b[1], b[2], OD_CELL_M, lat0))] for a, b in trips],
            "home_known": home is not None, "tourist_stop": tour,
        })
    return rows


def summarise(rows, n_users, attractions_n):
    q = lambda x, p: sorted(x)[int(p * (len(x) - 1))] if x else None
    trip_km = [k for r in rows for k in r["trip_km"]]
    od = collections.Counter((tuple(a), tuple(b)) for r in rows for a, b in r["od"])
    tour = [r["tourist_stop"] for r in rows if r["tourist_stop"] is not None]
    users_with_days = len({r["user"] for r in rows})
    out = {
        "users_in_data": n_users, "users_with_stays": users_with_days, "user_days": len(rows),
        "user_days_per_user": {"median": q(list(collections.Counter(r["user"] for r in rows).values()), .5)},
        "stays_per_day": {"median": q([r["stays"] for r in rows], .5), "p90": q([r["stays"] for r in rows], .9)},
        "places_per_day": {"median": q([r["places"] for r in rows], .5), "p90": q([r["places"] for r in rows], .9)},
        "radius_of_gyration_km": {"median": q([r["rog_km"] for r in rows], .5), "p75": q([r["rog_km"] for r in rows], .75),
                                  "p90": q([r["rog_km"] for r in rows], .9)},
        "entropy_bits": {"shannon_median": q([r["entropy"] for r in rows], .5),
                         "random_median": q([r["entropy_rand"] for r in rows], .5)},
        "share_of_time_at_top_place_median": q([r["top_share"] for r in rows], .5),
        "home_known_share_of_users": sum(1 for u in {r["user"]: r["home_known"] for r in rows}.values() if u) / max(users_with_days, 1),
        "trips": {"total": len(trip_km), "per_day_median": q([r["trips"] for r in rows], .5),
                  "km_median": q(trip_km, .5), "km_p90": q(trip_km, .9)},
        "od_pairs_1km": {"distinct": len(od)},
        "params": {"stay_m": 200, "stay_min": 20, "place_cell_m": PLACE_CELL_M, "od_cell_m": OD_CELL_M, "unit": "user-day"},
    }
    if attractions_n:
        hits = collections.Counter(t for t in tour if t)
        out["tourist_stops"] = {"attractions_in_register": attractions_n, "user_days_with_attraction_stop": sum(1 for t in tour if t),
                                "share_of_user_days": sum(1 for t in tour if t) / max(len(tour), 1),
                                "users_with_any_attraction_stop": len({r["user"] for r in rows if r["tourist_stop"]}),
                                "top_attractions": hits.most_common(15)}
    return out


def beijing_attractions(pois_csv):
    import csv
    names = {r["City_EN"] for r in csv.DictReader(open(pois_csv, encoding="utf-8-sig")) if "Beijing" in r["City_EN"]}
    city = sorted(names)[0]
    return load_attractions(pois_csv, city, to_wgs=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "--merge":
        parts, dst = args[1], args[2]
        rows, users, attr_n = [], 0, 0
        for fn in sorted(os.listdir(parts)):
            if not fn.endswith(".jsonl"):
                continue
            with open(os.path.join(parts, fn)) as f:
                head = json.loads(f.readline()); users += head["users"]; attr_n = head["attractions"]
                rows += [json.loads(l) for l in f]
        out = summarise(rows, users, attr_n)
        json.dump(out, open(dst, "w"), indent=1, ensure_ascii=False, default=float)
        print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
        sys.exit()
    data, dst = args[0], args[1]
    pois = args[2] if len(args) > 2 and not args[2].startswith("--") else None
    users = sorted(u for u in os.listdir(data) if os.path.isdir(os.path.join(data, u, "Trajectory")))
    if "--users" in args:
        a, b = map(int, args[args.index("--users") + 1].split(":")); users = users[a:b]
    attractions = beijing_attractions(pois) if pois else None
    rows = []
    for u in users:
        rows += user_days(u, read_user(os.path.join(data, u)), attractions)
    if dst.endswith(".jsonl"):                       # chunk output for --merge
        with open(dst, "w") as f:
            f.write(json.dumps({"users": len(users), "attractions": len(attractions or [])}) + "\n")
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
        print(f"{len(users)} users, {len(rows)} user-days -> {dst}")
    else:
        out = summarise(rows, len(users), len(attractions or []))
        json.dump(out, open(dst, "w"), indent=1, ensure_ascii=False, default=float)
        print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
