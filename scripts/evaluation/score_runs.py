"""
Dev scores of any evaluation folders against the review: the 16 propella labels, the Basque Country
label, "exact or one step away" on the single-choice scales (order as in propella's schema) and tag
F1 on content_type and business_sector, with a paired 95% interval against a reference folder.
Then the country label on its own, the 16 labels split by what the review did with propella's
stored label (changed it / accepted it), and the share right of every label on its own.

    python score_runs.py <reference folder> <name=folder> [<name=folder> ...]

Read-only, CPU, dev only.
"""
import sys

import numpy as np

import devscore as sr

idx, changed, nC, nA = sr.idx, sr.changed, sr.nC, sr.nA
ref = sr.table(sr.load(sys.argv[1]))
print(f"reference: {sys.argv[1]}: 16 labels {ref['ok'].mean():.2%}")
print(f"{'system':26s} {'16 labels':>9s}  {'minus reference (95%)':>24s} {'1 step':>7s} {'F1 type':>7s} {'F1 sect':>7s} {'=stored':>8s} "
      f"{'country':>8s} {'flag ok':>8s} {'P':>6s} {'R':>6s} {'bad':>4s}")
rows = []
for name, folder in sr.named(sys.argv[2:]):
    src = sr.load(folder)
    if not src:
        print(f"{name:26s} (no answers in {folder})")
        continue
    t = sr.table(src)
    d = t["ok"].mean(axis=1) - ref["ok"].mean(axis=1)
    b = d[idx].mean(axis=1) * 100
    print(f"{name:26s} {t['ok'].mean():9.2%}  {d.mean() * 100:+6.2f} [{np.percentile(b, 2.5):+5.2f}, {np.percentile(b, 97.5):+5.2f}] "
          f"{t['near']:7.2f} {t['f1']['content_type']:7.3f} {t['f1']['business_sector']:7.3f} {t['same'] / 80:7.2f}% {t['cexact'].mean():8.1%} {t['flagok'].mean():8.1%} "
          f"{t['pr']:6.1%} {t['rc']:6.1%} {t['missing']:4d}")
    rows.append((name, t))
print("\nBasque Country label, minus the reference (95%): the whole label right / the Basque Country flag right")
print(f"  {'reference':26s} {ref['cexact'].mean():6.1%} {'':24s} {ref['flagok'].mean():6.1%}")
for name, t in rows:
    out = []
    for key in ("cexact", "flagok"):
        d = t[key].astype(float) - ref[key].astype(float)
        b = d[idx].mean(axis=1) * 100
        out.append(f"{t[key].mean():6.1%} {d.mean() * 100:+6.2f} [{np.percentile(b, 2.5):+5.2f}, {np.percentile(b, 97.5):+5.2f}]")
    print(f"  {name:26s} " + "   ".join(out))

print(f"\n16 labels split by what the review did: changed ({changed.sum()}) / accepted ({(~changed).sum()}); share right, minus the reference (95%)")
rc_, ra_ = sr.split(ref)
print(f"  {'reference':26s} {rc_.sum() / nC.sum():6.1%} {'':24s} {ra_.sum() / nA.sum():6.1%}")
for name, t in rows:
    c, a = sr.split(t)
    out = []
    for x, r, n in ((c, rc_, nC), (a, ra_, nA)):
        b = (x[idx].sum(axis=1) - r[idx].sum(axis=1)) / n[idx].sum(axis=1) * 100
        out.append(f"{x.sum() / n.sum():6.1%} {(x.sum() - r.sum()) / n.sum() * 100:+6.2f} [{np.percentile(b, 2.5):+5.2f}, {np.percentile(b, 97.5):+5.2f}]")
    print(f"  {name:26s} " + "   ".join(out))

print("\nEvery label on its own: share right (%). A star: the difference from the reference is beyond its 95% interval")
print(f"  {'label':22s} {'reference':>10s} " + " ".join(f"{name[:11]:>11s}" for name, _ in rows))
for j, f in enumerate(sr.F16 + ["country_relevance"]):
    key = (lambda t: t["ok"][:, j]) if j < len(sr.F16) else (lambda t: t["cexact"])
    r = key(ref).astype(float)
    cells = []
    for name, t in rows:
        x = key(t).astype(float)
        b = (x - r)[idx].mean(axis=1)
        star = "*" if np.percentile(b, 2.5) > 0 or np.percentile(b, 97.5) < 0 else " "
        cells.append(f"{x.mean() * 100:10.1f}{star}")
    print(f"  {f:22s} {r.mean() * 100:10.1f} " + " ".join(cells))
