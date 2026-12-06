"""First tourism agent experiment: an LLM re-ranker over a short candidate list (Qunar benchmark).

Stage 1 (cheap): 20 candidates = the 10 most frequent next stops from the current attraction (Markov),
                 filled up with the most visited attractions of the same city. Chosen offline: on all 4,894
                 test last stops this list holds the true next stop 52.4% of the time, and 26.1% for moves
                 never seen in training (Markov + distance top-20: 50.3% and 18.6%).
Stage 2 (LLM):   gpt-4o-mini re-ranks them using the trip so far, the travel party, categories,
                 distances and how often past tourists made each move.
Test cases: the LAST stop of 200 randomly sampled 2019-2021 test trips (one independent case per trip),
or with --all the last stop of every test trip (4,894).
Compared with Markov (the best baseline) by exact McNemar test; seen and unseen moves reported
separately; popularity bias measured as in qunar_robustness.py.

Usage (from the AgentMove folder, conda env with openai installed, key in OpenRouter_API_KEY):
  python3 analysis/qunar_rerank.py ~/Desktop/Gard/Data/Qunar/00_Raw_Data --dry-run   # print one prompt, no API calls
  python3 analysis/qunar_rerank.py ~/Desktop/Gard/Data/Qunar/00_Raw_Data             # 200 trips (about US$0.04)
  python3 analysis/qunar_rerank.py ~/Desktop/Gard/Data/Qunar/00_Raw_Data --all       # all 4,894 trips (about US$0.90)
Options: --workers N  parallel API calls (default 8).
Answers are cached (qunar_rerank_cache.jsonl, or qunar_rerank_all_cache.jsonl with --all), so an interrupted
run resumes where it stopped. Results: qunar_rerank.json (or qunar_rerank_all.json), including the mixes
'Markov top k + LLM' and McNemar tests for all cases and for unseen moves.
"""
import collections, json, os, random, re, sys, time
from math import comb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1]
DRY = "--dry-run" in sys.argv
ALL = "--all" in sys.argv
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
N_TRIPS = 200; N_CAND = 20; SEED = 0
MODEL = "openai/gpt-4o-mini"
TAG = "_all" if ALL else ""
CACHE = os.path.join(HERE, f"qunar_rerank{TAG}_cache.jsonl")
RESULT = os.path.join(HERE, f"qunar_rerank{TAG}.json")

sys.argv = ["x", DATA, "/dev/null"]
exec(open(os.path.join(HERE, "qunar_benchmark.py")).read().split("# tune beta")[0])
BETA["gravity"] = 1.0                                   # chosen on the 2018 validation year

name = [pois[p]["Name_EN"] or pois[p]["Name_ZH"] for p in ids]
label = [", ".join((pois[p]["Label_EN"] or "attraction").split(";")[:4]) for p in ids]   # first 4 tags
PARTNER = {"Friend(s)": "friends", "Family member(s)": "family", "Solo": "travelling alone", "Unrecorded": "not recorded"}

top20 = np.zeros(N, dtype=bool)                          # each city's 20 most visited attractions (training)
for c, js in city_ids.items():
    for j in sorted(js, key=lambda j: -pop[j])[:20]: top20[j] = True

cases = list(trips["test"]) if ALL else random.Random(SEED).sample(trips["test"], N_TRIPS)


def build(partner, s):
    cur, target, seen = s[-2], s[-1], set(s[:-1])
    ms = methods(cur, partner)
    markov = rank_from_scores(ms["Markov (next-stop)"], seen, 40)
    cand = [j for j in markov if trans[cur][j] > 0][:10]                                  # stage 1: 10 Markov ...
    for j in rank_from_scores(ms["City popularity"], seen, 40):                           # ... + popular in the city
        if len(cand) >= N_CAND: break
        if j not in cand: cand.append(j)
    markov_top5 = markov[:5]
    d = dist_km(cur)
    shown = cand[:]; random.Random(hash(tuple(s)) % 10**9).shuffle(shown)                 # hide stage-1 order from the LLM
    codes = {f"C{i + 1:02d}": j for i, j in enumerate(shown)}
    visited = "\n".join(f"{i + 1}. {name[p]} ({city[p]}; {label[p]})" for i, p in enumerate(s[:-1]))
    lines = "\n".join(f"{c}: {name[j]} | {city[j]} | {label[j]} | {d[j]:.1f} km from current | "
                      f"{trans[cur][j]} past tourists went here next" for c, j in codes.items())
    prompt = f"""You are a travel recommender helping a tourist in China choose the next attraction on their trip.

Travel party: {PARTNER.get(partner, partner)}
Attractions visited so far, in order (the last one is where the tourist is now):
{visited}

Candidate next attractions (code: name | city | category | distance | how many past tourists went there next from the current attraction):
{lines}

Rank the 5 candidates this tourist is most likely to visit next. Consider what the trip has already covered, the distance,
the travel party, and how often other tourists made this move. A candidate with no past moves can still be the best choice.
Reply with JSON only: {{"top5": ["C..", "C..", "C..", "C..", "C.."], "reason": "one sentence"}}"""
    return dict(prompt=prompt, codes=codes, cand=cand, markov_top5=markov_top5, target=target, cur=cur,
                seen_move=trans[cur][target] > 0)


def ask(client, prompt):
    for attempt in range(5):
        try:
            r = client.chat.completions.create(model=MODEL, temperature=0, max_tokens=200,
                                               messages=[{"role": "user", "content": prompt}])
            return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens
        except Exception as e:                                # network or rate limit: wait and retry
            print("retry:", e); time.sleep(3 * (attempt + 1))
    raise RuntimeError("LLM call failed 5 times")


def mcnemar(a, b):
    x = sum(1 for p, q in zip(a, b) if p and not q); y = sum(1 for p, q in zip(a, b) if q and not p); n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
    return {"only_A": x, "only_B": y, "p": p}


built = [build(p, s) for p, s in cases]
if DRY:
    print(built[0]["prompt"]); print(f"\n{len(built)} cases; about {sum(len(b['prompt']) for b in built) // 4:,} prompt tokens in total")
    sys.exit()

from openai import OpenAI
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OpenRouter_API_KEY"])
cache = {}
if os.path.exists(CACHE):
    for line in open(CACHE):
        r = json.loads(line); cache[r["i"]] = r
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
lock = threading.Lock()
todo = [i for i in range(len(built)) if i not in cache]
print(f"{len(built)} cases, {len(todo)} still to ask the LLM ({WORKERS} in parallel)")

def work(i):
    b = built[i]
    text, tin, tout = ask(client, b["prompt"])
    return i, {"i": i, "text": text, "tin": tin, "tout": tout,
               "codes": {c: ids[j] for c, j in b["codes"].items()}, "target": ids[b["target"]]}   # exact replay later

with open(CACHE, "a") as f, ThreadPoolExecutor(WORKERS) as pool:
    for n, fut in enumerate(as_completed([pool.submit(work, i) for i in todo]), 1):
        i, rec = fut.result()
        with lock:
            cache[i] = rec; f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(f"{n}/{len(todo)}", end="\r", flush=True)
print()

hits = collections.defaultdict(list); fallback = 0; tail = collections.Counter(); groups = []
NAMES = ["Markov", "LLM re-ranker", "Markov top 4 + LLM 1", "Markov top 3 + LLM 2"]
for i, b in enumerate(built):
    codes = {c: idx[p] for c, p in cache[i]["codes"].items()} if "codes" in cache[i] else b["codes"]
    found = [c for c in re.findall(r"C\d\d", cache[i]["text"]) if c in codes]
    llm = list(dict.fromkeys(codes[c] for c in found))[:5]
    if len(llm) < 5:                                         # invalid or short answer: fill from stage-1 order
        fallback += 1; llm += [j for j in b["cand"] if j not in llm][:5 - len(llm)]
    mk = b["markov_top5"]
    tops = {"Markov": mk, "LLM re-ranker": llm,
            "Markov top 4 + LLM 1": mk[:4] + [j for j in llm if j not in mk[:4]][:1],
            "Markov top 3 + LLM 2": mk[:3] + [j for j in llm if j not in mk[:3]][:2]}
    for k, top in tops.items():
        hits[k].append(b["target"] in top); tail[k] += sum(1 for j in top if not top20[j])
    hits["In the 20 candidates"].append(b["target"] in b["cand"])
    groups.append("seen" if b["seen_move"] else "unseen")

acc = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
pick = lambda xs, g: [h for h, gg in zip(xs, groups) if g is None or gg == g]
out = {"cases": len(built), "model": MODEL, "candidates": N_CAND, "fallback_answers": fallback,
       "acc5": {k: acc(v) for k, v in hits.items()},
       "by_move": {g: {"n": groups.count(g), **{k: acc(pick(v, g)) for k, v in hits.items()}} for g in ("seen", "unseen")},
       "mcnemar_acc5_vs_markov": {f"{k} | {scope}": mcnemar(pick(hits[k], g), pick(hits["Markov"], g))
                                  for k in NAMES[1:] for scope, g in (("all", None), ("seen", "seen"), ("unseen", "unseen"))},
       "suggestions_outside_city_top20": {k: round(tail[k] / (5 * len(built)), 3) for k in NAMES},
       "true_next_outside_city_top20": acc([not top20[b["target"]] for b in built]),
       "tokens": {"input": sum(c["tin"] for c in cache.values()), "output": sum(c["tout"] for c in cache.values())}}
out["cost_usd_estimate"] = round(out["tokens"]["input"] * 0.15e-6 + out["tokens"]["output"] * 0.60e-6, 4)
json.dump(out, open(RESULT, "w"), indent=1)
print(json.dumps(out, indent=1))
