"""One mobility pipeline for GPS and CDR-like data (thesis Ch.2, Sec 2.7 'Implications').

Steps per person: stay-point detection -> places (grid cells) -> radius of gyration,
entropy, home -> trips (origin-destination) -> optional tourist-stop matching to an
attraction register (Phithakkitnukoon et al., 2015 recipe).

Readers yield (user_id, [(t_start_s, t_end_s, lat, lon), ...]) sorted by time.
Usage:
  python3 mobility_pipeline.py nanjing <csv> <out.json> [qunar_pois.csv]
  python3 mobility_pipeline.py geolife <Data folder> <out.json>
"""
import csv, collections, json, math, os, sys

STAY_DIST_M, STAY_TIME_S = 200, 20 * 60      # stay point: within 200 m for >= 20 min (Li et al., 2008; GeoLife convention)
PLACE_CELL_M, OD_CELL_M = 250, 1000          # place = 250 m grid cell; OD flows on a 1 km grid
ATTRACTION_RADIUS_M = 200                    # Phithakkitnukoon et al. (2015): stop within 200 m of a registered attraction

def hav_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(a))

# ---------- GCJ-02 (Chinese map datum) -> WGS-84, standard approximation ----------
def _tlat(x, y):
    r = -100 + 2 * x + 3 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
    r += (20 * math.sin(6 * x * math.pi) + 20 * math.sin(2 * x * math.pi)) * 2 / 3
    r += (20 * math.sin(y * math.pi) + 40 * math.sin(y / 3 * math.pi)) * 2 / 3
    return r + (160 * math.sin(y / 12 * math.pi) + 320 * math.sin(y * math.pi / 30)) * 2 / 3
def _tlon(x, y):
    r = 300 + x + 2 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
    r += (20 * math.sin(6 * x * math.pi) + 20 * math.sin(2 * x * math.pi)) * 2 / 3
    r += (20 * math.sin(x * math.pi) + 40 * math.sin(x / 3 * math.pi)) * 2 / 3
    return r + (150 * math.sin(x / 12 * math.pi) + 300 * math.sin(x / 30 * math.pi)) * 2 / 3
def gcj_to_wgs(lat, lon):
    a, ee = 6378245.0, 0.00669342162296594323
    dlat, dlon = _tlat(lon - 105, lat - 35), _tlon(lon - 105, lat - 35)
    rl = lat / 180 * math.pi; m = 1 - ee * math.sin(rl) ** 2; s = math.sqrt(m)
    dlat = dlat * 180 / ((a * (1 - ee)) / (m * s) * math.pi); dlon = dlon * 180 / (a / s * math.cos(rl) * math.pi)
    return lat - dlat, lon - dlon

# ---------- readers ----------
def read_nanjing(path):
    """Rows sorted by ID then time: ID,Lat,Lon,time(HH:MM:SS),Duration(s). Rows with missing fields are skipped."""
    cur, pts, bad = None, [], 0
    with open(path, encoding="utf-8-sig") as f:
        r = csv.reader(f); next(r)
        for row in r:
            if len(row) < 5 or not all(row[:5]):
                bad += 1; continue
            if row[0] != cur:
                if pts: yield cur, pts
                cur, pts = row[0], []
            h, m, s = map(int, row[3].split(":")); t = h * 3600 + m * 60 + s
            pts.append((t, t + int(row[4]), float(row[1]), float(row[2])))
    if pts: yield cur, pts
    read_nanjing.bad = bad

def read_geolife(folder):
    """Geolife Trajectories 1.3/Data/<user>/Trajectory/*.plt; 6 header lines; lat,lon,0,alt,days,date,time."""
    import datetime
    for user in sorted(os.listdir(folder)):
        tdir = os.path.join(folder, user, "Trajectory")
        if not os.path.isdir(tdir): continue
        pts = []
        for fn in sorted(os.listdir(tdir)):
            with open(os.path.join(tdir, fn)) as f:
                for i, line in enumerate(f):
                    if i < 6: continue
                    p = line.strip().split(",")
                    if len(p) < 7: continue
                    t = datetime.datetime.strptime(p[5] + " " + p[6], "%Y-%m-%d %H:%M:%S").timestamp() + 8 * 3600  # UTC -> Beijing
                    pts.append((t, t, float(p[0]), float(p[1])))
        pts.sort()
        if pts: yield user, pts

# ---------- core ----------
def stay_points(pts):
    """Anchor-based detection: extend while points stay within STAY_DIST_M of the anchor."""
    out, i, n = [], 0, len(pts)
    while i < n:
        j = i + 1
        while j < n and hav_m(pts[i][2], pts[i][3], pts[j][2], pts[j][3]) <= STAY_DIST_M:
            j += 1
        t0, t1 = pts[i][0], max(p[1] for p in pts[i:j])
        if j == i + 1: t1 = pts[i][1]
        if t1 - t0 >= STAY_TIME_S:
            w = [max(p[1] - p[0], 1) for p in pts[i:j]]; W = sum(w)
            out.append((t0, t1, sum(p[2] * x for p, x in zip(pts[i:j], w)) / W, sum(p[3] * x for p, x in zip(pts[i:j], w)) / W))
        i = j
    return out

def cell(lat, lon, size_m, lat0):
    return (int(lat * 110574 // size_m), int(lon * 111320 * math.cos(math.radians(lat0)) // size_m))

def run(reader, out_path, attractions=None):
    q = lambda x, p: sorted(x)[int(p * (len(x) - 1))] if x else None
    users = with_stays = 0; n_stays = []; n_places = []; rog = []; ent = []; ent_rand = []; pred_upper = []
    trip_km = []; trips_per_user = []; od = collections.Counter(); home_found = 0
    tourist_users = 0; attr_hits = collections.Counter(); lat0 = None
    for uid, pts in reader:
        users += 1
        if lat0 is None: lat0 = pts[0][2]
        st = stay_points(pts)
        if not st: continue
        with_stays += 1
        dur = collections.Counter(); seq = []
        for t0, t1, la, lo in st:
            c = cell(la, lo, PLACE_CELL_M, lat0); dur[c] += t1 - t0; seq.append((c, la, lo, t0, t1))
        n_stays.append(len(st)); n_places.append(len(dur))
        W = sum(t1 - t0 for t0, t1, _, _ in st)
        cy = sum(la * (t1 - t0) for t0, t1, la, _ in st) / W; cx = sum(lo * (t1 - t0) for t0, t1, _, lo in st) / W
        rog.append(math.sqrt(sum((t1 - t0) * hav_m(la, lo, cy, cx) ** 2 for t0, t1, la, lo in st) / W) / 1000)
        ps = [d / W for d in dur.values()]
        ent.append(-sum(p * math.log2(p) for p in ps if p > 0)); ent_rand.append(math.log2(len(dur)))
        pred_upper.append(max(ps))                          # share of time at the top place: a simple predictability bound
        night = collections.Counter()                       # home = most time between 00:00 and 06:00
        for c, la, lo, t0, t1 in seq:
            d0 = t0 % 86400
            if d0 < 21600:
                ov = min(d0 + (t1 - t0), 21600) - d0
                if ov > 0: night[c] += ov
        home = night.most_common(1)[0][0] if night else None; home_found += home is not None
        trips = 0
        for a, b in zip(seq, seq[1:]):
            if a[0] != b[0]:
                trips += 1; trip_km.append(hav_m(a[1], a[2], b[1], b[2]) / 1000)
                od[(cell(a[1], a[2], OD_CELL_M, lat0), cell(b[1], b[2], OD_CELL_M, lat0))] += 1
        trips_per_user.append(trips)
        if attractions:
            hit = False
            for c, la, lo, t0, t1 in seq:
                if c == home: continue
                for name, ala, alo in attractions:
                    if abs(ala - la) < 0.003 and abs(alo - lo) < 0.004 and hav_m(la, lo, ala, alo) <= ATTRACTION_RADIUS_M:
                        attr_hits[name] += 1; hit = True; break
            tourist_users += hit
    bins = [(1, "<1"), (2, "1-2"), (5, "2-5"), (10, "5-10"), (20, "10-20"), (1e9, ">20")]
    out = {"users": users, "users_with_stays": with_stays,
           "stays_per_user": {"median": q(n_stays, .5), "p90": q(n_stays, .9)},
           "places_per_user": {"median": q(n_places, .5), "p90": q(n_places, .9)},
           "radius_of_gyration_km": {"median": q(rog, .5), "p75": q(rog, .75), "p90": q(rog, .9)},
           "entropy_bits": {"shannon_median": q(ent, .5), "random_median": q(ent_rand, .5)},
           "share_of_time_at_top_place_median": q(pred_upper, .5),
           "home_detected_share": home_found / max(with_stays, 1),
           "trips": {"total": len(trip_km), "per_user_median": q(trips_per_user, .5),
                     "km_median": q(trip_km, .5), "km_p90": q(trip_km, .9),
                     "km_bins": collections.Counter(next(l for lim, l in bins if x < lim) for x in trip_km)},
           "od_pairs_1km": {"distinct": len(od), "top10": [[list(a), list(b), n] for (a, b), n in od.most_common(10)]},
           "params": {"stay_m": STAY_DIST_M, "stay_min": STAY_TIME_S // 60, "place_cell_m": PLACE_CELL_M, "od_cell_m": OD_CELL_M}}
    if attractions:
        out["tourist_stops"] = {"attractions_in_register": len(attractions), "users_with_attraction_stop": tourist_users,
                                "share_of_users": tourist_users / max(with_stays, 1), "top_attractions": attr_hits.most_common(15)}
    if getattr(read_nanjing, "bad", None) is not None: out["rows_missing_fields"] = read_nanjing.bad
    json.dump(out, open(out_path, "w"), indent=1, ensure_ascii=False, default=float)
    return out

def load_attractions(pois_csv, city_en, to_wgs=True):
    out = []
    for r in csv.DictReader(open(pois_csv, encoding="utf-8-sig")):
        if r["City_EN"] != city_en: continue
        la, lo = float(r["Latitude_GCJ02"]), float(r["Longitude_GCJ02"])
        if to_wgs: la, lo = gcj_to_wgs(la, lo)
        out.append((r["Name_EN"] or r["Name_ZH"], la, lo))
    return out

if __name__ == "__main__":
    kind, src, dst = sys.argv[1:4]
    attractions = None
    if len(sys.argv) > 4:
        attractions = load_attractions(sys.argv[4], "Nanjing City", to_wgs=os.environ.get("POI_DATUM", "wgs") == "wgs")
    reader = read_nanjing(src) if kind == "nanjing" else read_geolife(src)
    res = run(reader, dst, attractions)
    print(json.dumps({k: res[k] for k in res if k not in ("od_pairs_1km",)}, indent=1, ensure_ascii=False, default=float))
