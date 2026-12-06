"""Offline analysis of the LLM re-ranker answers (no new API calls).
Reads analysis/qunar_rerank_cache.jsonl, rebuilds the same 200 cases, and tests mixes:
Markov's top k kept, the remaining 5-k slots filled with the LLM's highest-ranked picks not already chosen.
Usage: python3 analysis/qunar_rerank_mix.py <Qunar/00_Raw_Data>
"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], sys.argv[1], "--dry-run"]
src = open(os.path.join(HERE, "qunar_rerank.py")).read().split("built = [build(p, s) for p, s in cases]")[0]
exec(src)
built = [build(p, s) for p, s in cases]
cache = {json.loads(l)["i"]: json.loads(l) for l in open(os.path.join(HERE, "qunar_rerank_cache.jsonl"))}
rows = []
for i, b in enumerate(built):
    if "codes" in cache[i]:                       # newer runs store the exact code -> attraction map
        b["codes"] = {c: idx[p] for c, p in cache[i]["codes"].items()}
    found = [c for c in re.findall(r"C\d\d", cache[i]["text"]) if c in b["codes"]]
    llm = list(dict.fromkeys(b["codes"][c] for c in found))[:5]
    llm += [j for j in b["cand"] if j not in llm][:5 - len(llm)]
    mk = b["markov_top5"]
    tops = {"Markov": mk, "LLM re-ranker": llm}
    for k in (4, 3):
        mix = mk[:k] + [j for j in llm if j not in mk[:k]][:5 - k]
        tops[f"Markov top {k} + LLM {5 - k}"] = mix
    rows.append((b, tops))
names = list(rows[0][1])
def acc(sel): return round(sum(b["target"] in t for b, t in sel) / len(sel), 3)
out = {"acc5": {}, "seen": {}, "unseen": {}, "mcnemar_vs_markov": {}, "outside_city_top20": {}}
for n in names:
    out["acc5"][n] = acc([(b, t[n]) for b, t in rows])
    out["seen"][n] = acc([(b, t[n]) for b, t in rows if b["seen_move"]])
    out["unseen"][n] = acc([(b, t[n]) for b, t in rows if not b["seen_move"]])
    out["outside_city_top20"][n] = round(sum(sum(1 for j in t[n] if not top20[j]) for b, t in rows) / (5 * len(rows)), 3)
    if n != "Markov":
        for scope, sel in (("all", rows), ("unseen", [r for r in rows if not r[0]["seen_move"]])):
            a = [b["target"] in t[n] for b, t in sel]; m = [b["target"] in t["Markov"] for b, t in sel]
            out["mcnemar_vs_markov"][f"{n} | {scope}"] = mcnemar(a, m)
json.dump(out, open(os.path.join(HERE, "qunar_rerank_mix.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
