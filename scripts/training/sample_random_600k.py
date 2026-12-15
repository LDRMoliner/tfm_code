"""
Create a new 600k-doc corpus by UNIFORM random sampling from the full annotated
latxa corpus (annotated_full/ + annotated/ = ~5.77M docs). Unlike the earlier
proportional samples, this is a flat random draw across the whole corpus.

Split: dev=500, test=750, train=remainder (598,750).
Output: data/random_600k/{train,dev,test}.jsonl  (propella annotations included, _source tagged)
"""

import json
import random
from pathlib import Path

FULL   = Path("/home/mmolina030/TFM/data/annotated_full")
SAMPLE = Path("/home/mmolina030/TFM/data/annotated")
OUT    = Path("/home/mmolina030/TFM/data/random_600k")
OUT.mkdir(parents=True, exist_ok=True)

TARGET = 600_000
N_DEV  = 500
N_TEST = 750
SEED   = 42

files = sorted(FULL.glob("latxa-corpus-v2/*/*.jsonl"))
files += [SAMPLE / f"{s}.jsonl" for s in ["train", "dev", "test"]]
print(f"{len(files)} annotated files in pool")

print("Counting pool size...")
total = 0
for f in files:
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                total += 1
print(f"  pool total: {total:,}")

rng = random.Random(SEED)
idx = set(rng.sample(range(total), TARGET))
print(f"  sampled {len(idx):,} indices")

print("Collecting...")
docs = []
gi = 0
for f in files:
    src_dir = f.parts[-2] if "annotated_full" in str(f) else None
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            if gi in idx:
                d = json.loads(line)
                if not d.get("_source") and src_dir:
                    d["_source"] = src_dir
                docs.append(d)
            gi += 1
print(f"  collected {len(docs):,}")

rng.shuffle(docs)
dev   = docs[:N_DEV]
test  = docs[N_DEV:N_DEV + N_TEST]
train = docs[N_DEV + N_TEST:]

for name, part in [("train", train), ("dev", dev), ("test", test)]:
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for d in part:
            f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
    print(f"  {name}: {len(part):,} -> {OUT / f'{name}.jsonl'}")

from collections import Counter
c = Counter(d.get("_source", "?") for d in docs)
print("\nSource distribution of the random draw:")
for s, n in c.most_common():
    print(f"  {s:<18} {n:>8,}  ({n/len(docs)*100:.1f}%)")
