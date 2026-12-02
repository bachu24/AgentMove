"""First mobility analysis of the Nanjing mobile-phone sample (dataset C1). Streams the CSV; stdlib only."""
import csv, collections, json, math, sys
path = sys.argv[1]
KX, KY = 111.32 * math.cos(math.radians(32.06)), 110.57   # km per degree lon / lat near Nanjing
users = 0; recs = 0; n_rec = []; n_loc = []; rog = []; jumps = []; hours = collections.Counter(); dur = []
def flush(pts):
    global users
    if not pts: return
    users += 1; n_rec.append(len(pts))
    locs = {(round(la, 3), round(lo, 3)) for la, lo, _, _ in pts}; n_loc.append(len(locs))
    w = sum(max(d, 1) for *_, d in pts)
    cy = sum(la*max(d, 1) for la, _, _, d in pts)/w; cx = sum(lo*max(d, 1) for _, lo, _, d in pts)/w
    rog.append(math.sqrt(sum(max(d, 1)*(((la-cy)*KY)**2 + ((lo-cx)*KX)**2) for la, lo, _, d in pts)/w))
    prev = None; seen_h = set()
    for la, lo, h, d in pts:
        seen_h.add(h)
        if prev and (la, lo) != prev:
            jumps.append(math.hypot((la-prev[0])*KY, (lo-prev[1])*KX))
        prev = (la, lo)
    for h in seen_h: hours[h] += 1
cur = None; pts = []; bad = 0
with open(path, encoding="utf-8-sig") as f:
    r = csv.reader(f); next(r)
    for row in r:
        recs += 1
        if len(row) < 5 or not all(row[:5]):
            bad += 1; continue
        if row[0] != cur:
            flush(pts); cur, pts = row[0], []
        d = int(row[4]); dur.append(d) if recs % 50 == 0 else None
        pts.append((float(row[1]), float(row[2]), int(row[3][:2]), d))
    flush(pts)
q = lambda x, p: sorted(x)[int(p*(len(x)-1))]
bins = [(0.5, "<0.5"), (1, "0.5-1"), (2, "1-2"), (5, "2-5"), (10, "5-10"), (20, "10-20"), (1e9, ">20")]
out = {"file": path.split("/")[-1], "records": recs, "rows_missing_fields": bad, "users": users,
       "records_per_user_median": q(n_rec, .5), "distinct_locations_per_user": {"median": q(n_loc, .5), "p90": q(n_loc, .9)},
       "rog_km": {"median": q(rog, .5), "p75": q(rog, .75), "p90": q(rog, .9), "share_under_1km": sum(x < 1 for x in rog)/len(rog)},
       "jump_km": {"median": q(jumps, .5), "p90": q(jumps, .9), "n": len(jumps)},
       "jump_bins": collections.Counter(next(l for lim, l in bins if x < lim) for x in jumps),
       "active_users_by_hour": {h: hours[h] for h in sorted(hours)},
       "duration_sample": {"median": q(dur, .5), "p90": q(dur, .9), "max": max(dur)}}
print(json.dumps(out, indent=1, default=float))
