"""Build harmonized multi-dataset URL corpus with uniform re-extracted features.
y = 1 phishing, 0 legitimate. Sources:
  PHI: PhiUSIIL (UCI 967, GitHub mirror)
  DEP: DEPHIDES small_dataset (github.com/ebubekirbbr/dephides), stratified subsample
  PDD: Sahingoz et al. 2019 (github.com/ebubekirbbr/pdd)
"""
import json, math, re, sys, warnings
from collections import Counter
import numpy as np
import pandas as pd
import tldextract
warnings.filterwarnings("ignore")

PHI_CSV, DEP_DIR, PDD_DIR, OUT = sys.argv[1:5]
DEP_N = 150_000
rng = 7

# ---------- load ----------
phi = pd.read_csv(PHI_CSV, usecols=["URL", "label"])
phi = pd.DataFrame({"url": phi.URL.astype(str), "y": (phi.label == 0).astype(int), "src": "PHI"})

dep_parts = []
for f in ["train.txt", "val.txt", "test.txt"]:
    d = pd.read_csv(f"{DEP_DIR}/{f}", sep="\t", header=None, names=["lab", "url"], quoting=3,
                    dtype=str, on_bad_lines="skip", engine="python")
    dep_parts.append(d)
dep = pd.concat(dep_parts).dropna()
dep = dep[dep.lab.isin(["phishing", "legitimate"])]
dep = pd.DataFrame({"url": dep.url.astype(str), "y": (dep.lab == "phishing").astype(int), "src": "DEP"})

legit = json.load(open(f"{PDD_DIR}/data_legitimate_36400.json"))
phish = json.load(open(f"{PDD_DIR}/data_phishing_37175.json"))
pdd = pd.DataFrame({"url": [str(u) for u in legit + phish],
                    "y": [0] * len(legit) + [1] * len(phish), "src": "PDD"})

# ---------- normalization ----------
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
def split_url(u):
    u = u.strip()
    scheme = ""
    m = SCHEME.match(u)
    if m:
        scheme = m.group(0)[:-3].lower()
        rest = u[m.end():]
    else:
        rest = u
    host = re.split(r"[/?#]", rest, 1)[0]
    tail = rest[len(host):]
    host_noport = host.rsplit("@", 1)[-1].split(":")[0].lower()
    return scheme, host, host_noport, tail

def normalized(u):
    scheme, host, h, tail = split_url(u)
    if h.startswith("www."):
        h = h[4:]
    tail = tail.rstrip("/")
    return h + tail

def entropy(s):
    if not s:
        return 0.0
    c = Counter(s); L = len(s)
    return -sum(v / L * math.log2(v / L) for v in c.values())

def lex(s):
    """Lexical features on an arbitrary string (full URL as stored, or normalized URL)."""
    L = len(s) or 1
    toks = [t for t in re.split(r"[^A-Za-z0-9]", s) if t]
    return [len(s), s.count("."), s.count("-"), s.count("_"), s.count("/"), s.count("?"), s.count("="),
            s.count("&"), s.count("@"), s.count("~"), s.count("%"),
            sum(c.isdigit() for c in s), sum(c.isdigit() for c in s) / L,
            sum(c.isupper() for c in s) / L, sum(not c.isalnum() for c in s) / L,
            entropy(s), len(toks), max((len(t) for t in toks), default=0),
            float(np.mean([len(t) for t in toks])) if toks else 0.0]
LEX_NAMES = ["len", "dots", "hyphens", "underscores", "slashes", "qmarks", "equals", "amps", "ats", "tildes",
             "pcts", "digits", "digit_ratio", "upper_ratio", "special_ratio", "entropy", "ntok", "max_tok", "mean_tok"]

def host_feats(h):
    if h.startswith("www."):
        h = h[4:]
    L = len(h) or 1
    toks = [t for t in re.split(r"[.-]", h) if t]
    letters = sum(c.isalpha() for c in h)
    return [len(h), h.count("."), sum(c.isdigit() for c in h), sum(c.isdigit() for c in h) / L,
            h.count("-"), entropy(h), sum(c in "aeiou" for c in h) / max(letters, 1),
            max((len(t) for t in toks), default=0), len(toks),
            len(h.rsplit(".", 1)[-1]) if "." in h else 0,
            int(bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", h)))]
HOST_NAMES = ["h_len", "h_dots", "h_digits", "h_digit_ratio", "h_hyphens", "h_entropy", "h_vowel_ratio",
              "h_max_tok", "h_ntok", "h_tld_len", "h_is_ip"]

def struct_flags(u):
    scheme, host, h, tail = split_url(u)
    return [int(scheme != ""), int(scheme == "https"), int(h.startswith("www.")),
            int(len(tail.strip("/")) > 0), int(tail == "/"), int("?" in tail)]
STRUCT_NAMES = ["s_has_scheme", "s_https", "s_www", "s_has_path", "s_trailing_slash_only", "s_has_query"]

ext = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
def regdom(h):
    r = ext(h)
    d = getattr(r, "top_domain_under_public_suffix", None) or r.registered_domain
    return d if d else h

# ---------- per dataset ----------
log = {}
frames = []
for name, d in [("PHI", phi), ("DEP", dep), ("PDD", pdd)]:
    n0 = len(d)
    d = d[d.url.str.len() > 0].copy()
    d["norm"] = d.url.map(normalized)
    # drop exact duplicates of normalized URL; drop conflicting-label duplicates entirely
    conflict = d.groupby("norm").y.nunique()
    conflict = set(conflict[conflict > 1].index)
    n_conf = int(d.norm.isin(conflict).sum())
    d = d[~d.norm.isin(conflict)].drop_duplicates("norm")
    if name == "DEP" and len(d) > DEP_N:
        frac = DEP_N / len(d)
        d = pd.concat([d[d.y == k].sample(int(round(frac * (d.y == k).sum())), random_state=rng) for k in (0, 1)])
    d["host"] = d.url.map(lambda u: split_url(u)[2])
    d["regdom"] = d.host.map(regdom)
    log[name] = dict(raw=n0, conflicting_label_rows_dropped=n_conf, final=len(d),
                     phishing=int(d.y.sum()), legit=int((1 - d.y).sum()), n_regdom=int(d.regdom.nunique()))
    frames.append(d.reset_index(drop=True))

df = pd.concat(frames, ignore_index=True)
R = pd.DataFrame([lex(u) for u in df.url], columns=["r_" + n for n in LEX_NAMES])
N = pd.DataFrame([lex(u) for u in df.norm], columns=["n_" + n for n in LEX_NAMES])
H = pd.DataFrame([host_feats(h) for h in df.host], columns=HOST_NAMES)
S = pd.DataFrame([struct_flags(u) for u in df.url], columns=STRUCT_NAMES)
df = pd.concat([df, R, N, H, S], axis=1)
df.to_pickle(OUT)
print(json.dumps(log, indent=1))
print(df.shape)
