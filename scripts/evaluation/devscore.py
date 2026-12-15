"""
Scores on the 500 reviewed dev documents, shared by every script that scores a system.

A system is a folder of answers (dev.shard*.jsonl, as scripts/evaluation/eval_student.py writes
them; the five fold<k>/ folders of a review-step run count as one system). Each label is compared
with the review: the reviewer's value where there is one, propella's stored Basque label where the
field was left untouched.

    import devscore as sr
    t = sr.table(sr.load("data/student_eval/latxa-qwen35-2b-eu-bc-unanimous-schema"))
    t["ok"]        500 x 16 booleans: the 16 propella labels right
    t["cexact"]    500 booleans: the country label right (it holds the Basque Country value)
    t["flagok"]    500 booleans: Basque Country yes/no right

Intervals are bootstrap intervals over documents. Every script uses the same 20,000 resamples
(sr.idx), so a difference between two systems is paired.

Dev only: the test split is never read.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from eval_student import DEV, MULTI, REVIEW_DATA, REVIEWS, ROOT, SKIP, norm  # noqa: E402,F401

S = ROOT / "data/student_eval"
REFERENCE = S / "latxa-qwen35-2b-eu-bc-unanimous-schema"


def load(folder):
    """id -> annotation, from every dev.shard*.jsonl under the folder."""
    out = {}
    for p in sorted(Path(folder).glob("**/dev.shard*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = d["annotation"] if isinstance(d["annotation"], dict) else {}
    return out


ids = [json.loads(l)["id"] for l in open(DEV, encoding="utf-8") if l.strip()]
rv = json.load(open(REVIEW_DATA, encoding="utf-8"))
prop = {d["id"]: d["a"]["eu"] for d in rv["docs"]}
edits = {}
for line in open(REVIEWS, encoding="utf-8"):
    if line.strip():
        d = json.loads(line)
        if d.get("reviewed"):
            edits[d["id"]] = d.get("values") or {}
fields = [f for f in next(iter(prop.values())) if f not in SKIP]
F16 = [f for f in fields if f != "country_relevance"]
SINGLE = [f for f in F16 if f not in MULTI]
ORDER = {f: rv["schema"][f]["values"] for f in SINGLE}
ORD = [f for f in SINGLE if f != "pii_presence"]
human = {k: {f: norm(f, edits[k].get(f, prop[k].get(f))) for f in fields} for k in ids}
stored = {k: {f: norm(f, prop[k].get(f)) for f in fields} for k in ids}
rng = np.random.default_rng(0)
idx = rng.integers(0, len(ids), size=(20000, len(ids)))

changed = np.array([[human[k][f] != stored[k][f] for f in F16] for k in ids])
nC, nA = changed.sum(axis=1), (~changed).sum(axis=1)


def bc(v):
    return v is not None and "basque_country" in v


def table(src):
    """Per-document results of one system's answers (see the module docstring)."""
    lab = {k: {f: norm(f, src.get(k, {}).get(f)) for f in fields} for k in ids}
    ok = np.array([[lab[k][f] is not None and lab[k][f] == human[k][f] for f in F16] for k in ids])
    near = np.mean([lab[k][f] in ORDER[f] and human[k][f] in ORDER[f]
                    and abs(ORDER[f].index(lab[k][f]) - ORDER[f].index(human[k][f])) <= 1
                    for k in ids for f in ORD]) * 100
    f1 = {}
    for f in ("content_type", "business_sector"):
        tp = fp = fn = 0
        for k in ids:
            x, h = set(lab[k][f] or ()), set(human[k][f] or ())
            tp += len(x & h)
            fp += len(x - h)
            fn += len(h - x)
        f1[f] = 2 * tp / max(1, 2 * tp + fp + fn)
    same = sum(lab[k][f] == stored[k][f] for k in ids for f in F16)
    flag = np.array([bc(lab[k]["country_relevance"]) for k in ids])
    hflag = np.array([bc(human[k]["country_relevance"]) for k in ids])
    cexact = np.array([lab[k]["country_relevance"] == human[k]["country_relevance"] for k in ids])
    pr = (flag & hflag).sum() / max(1, flag.sum())
    rc = (flag & hflag).sum() / max(1, hflag.sum())
    return dict(ok=ok, near=near, f1=f1, same=same, lab=lab,
                cexact=cexact, flagok=(flag == hflag), pr=pr, rc=rc, missing=sum(not src.get(k) for k in ids))


def split(t):
    """Labels right per document among the ones the review changed, and among the ones it accepted."""
    return (t["ok"] & changed).sum(axis=1), (t["ok"] & ~changed).sum(axis=1)


def boot(x):
    """Mean of a per-document quantity (in points) and its 95% bootstrap interval."""
    x = np.asarray(x, dtype=float)
    b = x[idx].mean(axis=1) * 100
    return x.mean() * 100, np.percentile(b, 2.5), np.percentile(b, 97.5)


def boot_ratio(num, den):
    """The same for a share of labels (labels right / labels of that kind), resampling documents."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    b = num[idx].sum(axis=1) / den[idx].sum(axis=1) * 100
    return num.sum() / den.sum() * 100, np.percentile(b, 2.5), np.percentile(b, 97.5)


def named(args):
    """["name=folder", ...] -> [(name, folder), ...]"""
    return [tuple(a.split("=", 1)) for a in args]
