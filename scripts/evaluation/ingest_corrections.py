#!/usr/bin/env python
"""
Take an export from the review page and turn it into a gold annotation file,
joined against propella's output so the two can be compared later.

    python ingest_corrections.py dev_corrections_2026-08-29-10-00-00.jsonl --split dev
"""
import argparse, json, sys, collections
from pathlib import Path

ROOT = Path("/home/mmolina030/TFM/data")
LANGS = ("eu", "es", "en")


def load_export(p):
    """Accepts the page's .json array, or one JSON object per line."""
    text = open(p, encoding="utf-8").read().strip()
    if not text:
        sys.exit(f"{p} is empty")
    if text[0] == "[":
        try:
            rows = json.loads(text)
        except json.JSONDecodeError as e:
            sys.exit(f"{p}: not valid JSON ({e})")
        if not isinstance(rows, list):
            sys.exit(f"{p}: expected a list of documents")
        return rows
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            sys.exit(f"{p}: line {n} is not valid JSON ({e})")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--reviewed-only", action="store_true",
                    help="drop rows the reviewer never marked")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = load_export(args.export)
    if not rows:
        sys.exit("export is empty")

    need = {"id", "_source", "annotation"}
    for i, r in enumerate(rows):
        missing = need - set(r)
        if missing:
            sys.exit(f"row {i} is missing {sorted(missing)} — is this a review export?")

    if args.reviewed_only:
        before = len(rows)
        rows = [r for r in rows if r.get("reviewed")]
        print(f"kept {len(rows)} of {before} rows marked reviewed")

    prop = {}
    for l in LANGS:
        p = ROOT / "random_600k_annotated" / l / f"{args.split}.jsonl"
        prop[l] = {}
        if p.exists():
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    prop[l][(d.get("id", ""), d.get("_source", ""))] = d

    out_dir = ROOT / "gold"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / f"{args.split}.jsonl"

    matched = unmatched = 0
    edits = collections.Counter()
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            k = (r["id"], r["_source"])
            rec = {"id": r["id"], "_source": r["_source"],
                   "reviewed": bool(r.get("reviewed")),
                   "edited_fields": r.get("edited_fields", []),
                   "annotation": r["annotation"]}
            for l in LANGS:
                if k in prop[l]:
                    rec[f"propella_{l}"] = prop[l][k]["annotation"]
                    rec.setdefault("confidence", {})[l] = prop[l][k].get("confidence")
            matched += 1 if k in prop["eu"] else 0
            unmatched += 0 if k in prop["eu"] else 1
            for fld in r.get("edited_fields", []):
                edits[fld] += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nwrote {out_path}  ({len(rows):,} documents)")
    print(f"  joined to propella: {matched:,}   not found: {unmatched:,}")
    tot_fields = sum(edits.values())
    n_scored = len(rows) * 18
    print(f"  fields corrected: {tot_fields:,} of {n_scored:,} "
          f"({tot_fields/max(n_scored,1)*100:.1f}%)")
    if edits:
        print("  most corrected:")
        for fld, n in edits.most_common(8):
            print(f"    {fld:24s} {n:>5,}")


if __name__ == "__main__":
    main()
