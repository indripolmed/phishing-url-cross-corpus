"""Check that work/corpus.pkl and wp3/splits_domain_5seed.csv.xz match the paper.

1. The corpus rebuilt by src/preprocess/build_corpus.py has the same rows, in the same order,
   as the corpus used in the paper (SHA-256 over source, label and normalized URL).
2. For every target and seed, EVAL, CAL and REF are disjoint by registered domain, and none of
   their registered domains occurs in either of the other two corpora (external pool).
3. Part sizes, class counts and domain counts equal wp3/split_sizes.csv.
Run from the repository root:  python wp3/verify_splits.py
"""
import hashlib, sys
import pandas as pd

EXPECTED = "5392bf1408ed7e701b6bb3f619e47f667391670d0d75bfd7bec79250b31d1f60"
df = pd.read_pickle("work/corpus.pkl")
h = hashlib.sha256()
for s, y, n in zip(df.src, df.y, df.norm):
    h.update(f"{s}\t{y}\t{n}\n".encode())
ok = h.hexdigest() == EXPECTED
print(f"corpus fingerprint: {'OK' if ok else 'MISMATCH ' + h.hexdigest()}  ({len(df)} rows)")

S = pd.read_csv("wp3/splits_domain_5seed.csv.xz")
ref = pd.read_csv("wp3/split_sizes.csv")
dom = {src: set(df.regdom[df.src == src]) for src in df.src.unique()}
errors = 0
for (T, seed), sp in S.groupby(["target", "seed"]):
    parts = {p: df.loc[sp[sp.part == p].idx.values] for p in ["EVAL", "CAL", "REF"]}
    if any((d.src != T).any() for d in parts.values()):
        errors += 1; print(T, seed, "rows from another corpus")
    doms = {p: set(d.regdom) for p, d in parts.items()}
    others = set().union(*[dom[s] for s in dom if s != T])
    for a, b in [("EVAL", "CAL"), ("EVAL", "REF"), ("CAL", "REF")]:
        if doms[a] & doms[b]:
            errors += 1; print(T, seed, a, b, "share registered domains")
    for p in doms:
        if doms[p] & others:
            errors += 1; print(T, seed, p, "has domains present in another corpus")
        r = ref[(ref.target == T) & (ref.seed == seed) & (ref.part == p)].iloc[0]
        d = parts[p]
        if (len(d), int(d.y.sum()), int((1 - d.y).sum()), d.regdom.nunique()) != (r.n, r.phish, r.legit, r.domains):
            errors += 1; print(T, seed, p, "size differs from split_sizes.csv")
print(f"splits: {'OK' if errors == 0 else str(errors) + ' problem(s)'}  ({S.groupby(['target','seed']).ngroups} target-seed splits)")
sys.exit(0 if ok and errors == 0 else 1)
