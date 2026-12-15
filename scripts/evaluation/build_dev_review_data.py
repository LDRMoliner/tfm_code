#!/usr/bin/env python
"""
Assemble the review payload for the dev split: for each document, its text in
all three languages, propella's three annotations, and the confidence attached
to every field. Written as one JSON blob the review page embeds.
"""
import json, re, sys
from pathlib import Path

sys.path.insert(0, "/home/mmolina030/scripts/propella_annotator")
from propella import get_annotation_response_schema, property_descriptions
from transformers import AutoTokenizer

ROOT = Path("/home/mmolina030/TFM/data")
LANGS = ("eu", "es", "en")
ANN_BUDGET = 8192 - 300 - 720
OUT = Path("/home/mmolina030/TFM/logs/dev_review_data.json")


def schema_options():
    s = get_annotation_response_schema(flatten=True)
    props = s.get("properties", s)
    out = {}
    for name, spec in props.items():
        if spec.get("type") == "array" or "items" in spec:
            item = spec.get("items", {})
            enum = item.get("enum")
            if enum is None:
                enum = []
                for branch in item.get("anyOf", []):
                    enum.extend(branch.get("enum", []))
            vals = sorted(set(enum))
            if name == "country_relevance":
                vals = ["basque_country"] + [v for v in vals if v != "basque_country"]
            out[name] = {"multi": True, "values": vals}
        elif "enum" in spec:
            out[name] = {"multi": False, "values": spec["enum"]}
        else:
            out[name] = {"multi": False, "values": None}
    return out


def guidelines():
    """propella's own annotation guidelines, split per property and per value."""
    heads = [(m.start(), m.group(1).strip())
             for m in re.finditer(r"^####\s*\d+\.\s*(.+)$", property_descriptions, re.M)]
    slug = lambda t: re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")
    out = {}
    for i, (pos, title) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(property_descriptions)
        body = property_descriptions[pos:end]
        field = slug(title)
        m = re.search(r"\*\*What we.re measuring\*\*:\s*(.+)", body)
        entry = {"title": title, "what": m.group(1).strip() if m else "", "values": {}}
        marks = [(mm.start(), mm.group(1)) for mm in re.finditer(r"\*\*`([^`]+)`\*\*", body)]
        for j, (vpos, name) in enumerate(marks):
            vend = marks[j + 1][0] if j + 1 < len(marks) else len(body)
            chunk = body[vpos:vend]
            chunk = re.sub(r"^\*\*`[^`]+`\*\*\s*-?\s*", "", chunk).strip()
            chunk = re.sub(r"\n{3,}", "\n\n", chunk)
            entry["values"][name] = chunk[:900]
        out[field] = entry
    return out


def read_text(lang, split):
    if lang == "eu":
        paths, field = [ROOT / "random_600k" / f"{split}.jsonl"], "text"
    else:
        paths = sorted((Path("/home/mmolina030/latxa-en-es-translations") / lang).glob(f"{split}.part*.jsonl"))
        field = f"text_{lang}"
    out = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                out[(d.get("id", ""), d.get("_source", ""))] = d.get(field, "")
    return out


def read_ann(lang, split):
    p = ROOT / "random_600k_annotated" / lang / f"{split}.jsonl"
    out = {}
    if p.exists():
        for line in open(p, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                out[(d.get("id", ""), d.get("_source", ""))] = d
    return out


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    ptok = AutoTokenizer.from_pretrained("ellamind/propella-1-4b")
    opts = schema_options()
    texts = {l: read_text(l, split) for l in LANGS}
    anns = {l: read_ann(l, split) for l in LANGS}
    keys = list(texts["eu"].keys())

    docs, missing = [], 0
    for k in keys:
        if k not in anns["eu"]:
            missing += 1
            continue
        d = {"id": k[0], "src": k[1], "t": {}, "a": {}, "c": {}}
        for l in LANGS:
            txt = texts[l].get(k, "")
            ids = ptok.encode(txt, add_special_tokens=False)
            cut = len(ids) > ANN_BUDGET
            if cut:
                txt = ptok.decode(ids[:ANN_BUDGET])
            d["t"][l] = txt
            d["tc"] = d.get("tc", {})
            d["tc"][l] = cut
            d["tn"] = d.get("tn", {})
            d["tn"][l] = len(ids)
            rec = anns[l].get(k)
            if rec:
                d["a"][l] = rec.get("annotation", {})
                conf = {}
                for f, c in (rec.get("confidence") or {}).items():
                    conf[f] = {"j": c.get("joint"), "p": c.get("per_tag")} if isinstance(c, dict) else c
                d["c"][l] = conf
        docs.append(d)

    payload = {"split": split, "schema": opts, "guide": guidelines(),
               "langs": list(LANGS), "docs": docs}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for l in LANGS:
        n = sum(1 for d in docs if d.get("tc", {}).get(l))
        print(f"  {l}: {n} of {len(docs)} shown truncated at the annotator's {ANN_BUDGET:,} tokens")
    mb = OUT.stat().st_size / 1e6
    have = {l: sum(1 for d in docs if d["a"].get(l)) for l in LANGS}
    print(f"{len(docs):,} documents ({missing} skipped, no basque annotation)")
    print(f"annotations present: {have}")
    print(f"{OUT}  ->  {mb:.2f} MB")


if __name__ == "__main__":
    main()
