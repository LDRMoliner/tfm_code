"""
Scores of the cross-validated training on the reviewed dev documents (build_sft_gold.py makes
the folds, train_chat_template.py trains each): every dev document is answered by the fold model that never saw
it, and the 500 answers are scored together against the review, next to the same student
before this training (--baseline, its free-decoding answers).

    python score_gold_cv.py --run data/student_eval/gold-cv/q2-A \
        --baseline data/student_eval/latxa-qwen35-2b-eu-bc-unanimous

Writes <run>/scores.txt.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_student import DEV, REVIEW_DATA, REVIEWS, SKIP, norm  # noqa: E402


def load(folder):
    out = {}
    for p in sorted(Path(folder).glob("**/dev.shard*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                if d["id"] in out:
                    sys.exit(f"{p}: document {d['id']} answered twice")
                out[d["id"]] = d["annotation"] if isinstance(d["annotation"], dict) else {}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="folder holding fold*/dev.shard*.jsonl")
    p.add_argument("--baseline", required=True, help="the same student before this training")
    args = p.parse_args()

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
    f16 = [f for f in fields if f != "country_relevance"]
    new, old = load(args.run), load(args.baseline)
    if set(new) != set(ids) or set(old) != set(ids):
        sys.exit(f"incomplete: {len(set(ids) - set(new))} documents missing in the run, "
                 f"{len(set(ids) - set(old))} in the baseline")

    human = {k: {f: norm(f, edits[k].get(f, prop[k].get(f))) for f in fields} for k in ids}
    lab = {name: {k: {f: norm(f, src[k].get(f)) for f in fields} for k in ids}
           for name, src in (("before", old), ("after", new), ("propella", prop))}
    C = {n: np.array([[lab[n][k][f] is not None and lab[n][k][f] == human[k][f] for f in fields] for k in ids])
         for n in lab}
    i16 = [fields.index(f) for f in f16]
    ic = fields.index("country_relevance")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ids), size=(20000, len(ids)))

    def diff(cols):
        d = C["after"][:, cols].mean(axis=1) - C["before"][:, cols].mean(axis=1)
        b = d[idx].mean(axis=1) * 100
        return d.mean() * 100, np.percentile(b, 2.5), np.percentile(b, 97.5)

    lines = [f"cross-validated training on the reviewed dev documents: {args.run}",
             f"before = {args.baseline}", "",
             f"{'':24s} {'before':>8s} {'after':>8s} {'propella':>9s}   after - before (95% interval)"]
    for name, cols in (("16 propella labels", i16), ("Basque Country label", [ic]), ("all 17", list(range(len(fields))))):
        m, lo, hi = diff(cols)
        lines.append(f"{name:24s} {C['before'][:, cols].mean():8.1%} {C['after'][:, cols].mean():8.1%} "
                     f"{C['propella'][:, cols].mean():9.1%}   {m:+.2f} points [{lo:+.2f}, {hi:+.2f}]")
    lines += ["", f"{'field':24s} {'before':>8s} {'after':>8s} {'propella':>9s}"]
    for j, f in enumerate(fields):
        lines.append(f"{f:24s} {C['before'][:, j].mean():8.1%} {C['after'][:, j].mean():8.1%} "
                     f"{C['propella'][:, j].mean():9.1%}")

    lines += ["", "against propella's stored labels (16 labels): labels changed, how many of the reviewer's "
                  "953 corrections it gives"]
    for n in ("before", "after"):
        ch = fix = brk = 0
        for k in ids:
            for f in f16:
                s, x, h = lab["propella"][k][f], lab[n][k][f], human[k][f]
                if x != s:
                    ch += 1
                    fix += x == h
                    brk += s == h
        lines.append(f"  {n:7s} changed {ch:4d}; gives the correction {fix:4d}; leaves a label the review accepted {brk:4d}")

    lines += ["", "the leanings (share of documents given each value): review / propella / before / after"]
    for f in ("content_quality", "educational_value", "information_density", "content_length", "commercial_bias"):
        cnt = {n: Counter((human if n == "review" else lab[n])[k][f] for k in ids)
               for n in ("review", "propella", "before", "after")}
        for v, _ in cnt["review"].most_common():
            lines.append(f"  {f:20s} {str(v):16s} " + " / ".join(f"{cnt[n].get(v, 0) / len(ids):5.1%}"
                                                              for n in ("review", "propella", "before", "after")))
    gi = {n: np.mean(["general_interest" in ((human if n == "review" else lab[n])[k]["business_sector"] or ())
                      for k in ids]) for n in ("review", "propella", "before", "after")}
    lines.append("  business_sector      general_interest " + " / ".join(f"{gi[n]:5.1%}" for n in gi))
    bad = sum(not new[k] for k in ids)
    lines += ["", f"answers that are not valid JSON after: {bad}"]
    report = "\n".join(lines)
    print(report)
    (Path(args.run) / "scores.txt").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
