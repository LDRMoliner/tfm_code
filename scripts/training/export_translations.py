"""
Lay the Spanish and English translations of the 600k sample out like latxa-corpus-v2.

Each translated document goes where its Basque original sits in the Latxa corpus: the
same <source>/ folder, the same train/validation/test split, the same id and meta, in
the same order, 100,000 documents per {split}_{NNNNN}.jsonl file; only "text" is the
translation. The TFM's own train/dev/test split is NOT used: it was drawn across Latxa's
splits, and keeping Latxa's means none of its validation/test documents ends up in train.

    python export_translations.py [--langs es en]

Rerunnable: it rebuilds from the current translation files (rerun it after the loop
repair), writes into a temporary folder and swaps it in only when complete.
Next to the corpus it writes translation_qc.jsonl, one row per document whose translation
is incomplete, listing every issue that applies:
    cut_at_length_limit   output stopped at max_tokens (the model looped or ran on)
    source_cut_7172       only the first 7,172 propella tokens were translated, by design
    source_cut_3614       TFM test document: never had the long-document pass, so only the
                          first 3,614 translator tokens were translated
A document that translate_full.py translated in full (<lang>/full.<phase>.jsonl, later
phases first) takes that translation instead, and has none of those issues; it is listed
only if one of its pieces kept looping and had its repeated tail cut (loop_trimmed),
stayed far shorter than its source after every retry (piece_short), or was a short title or a
bare link the model would only comment on or write about, so it was kept as it is, untranslated
(piece_untranslated). The same flag marks a piece the model gave back in Basque, or in the other
target language, in every attempt; piece_refused marks a piece it declined to translate in every
attempt, which is kept as it is in the source (never as the refusal); loop_suspected marks a
document that the final check of its phase still called a loop.

A line that stayed in Basque, or in the other target language, inside a translation and that
translate_lines.py then translated on its own (data/translation_qc/line_fixes.<lang>.jsonl) is
replaced by that translation.

The notes the model wrote into its translations ("Here is the translation:", "Note: The
translation keeps the original tone...", "No translation is needed as the text is already in
English.", ...) are removed first, unless the Basque source has one of their kind too
(translation_notes.py); what was removed from each document is listed in
data/translation_qc/notes_removed.<lang>.jsonl.
"""
import argparse
import collections
import json
import os
import re
import shutil
from multiprocessing import Pool
from pathlib import Path

from translation_notes import strip_notes

RAW = Path("/home/mmolina030/TFM/data/raw/latxa-corpus-v2")
S600 = Path("/home/mmolina030/TFM/data/random_600k")
TR = Path("/home/mmolina030/latxa-en-es-translations")
QC = Path("/home/mmolina030/TFM/data/translation_qc/capped.jsonl")
NOTES_LOG = "notes_removed.{}.jsonl"
LENGTHS = Path("/home/mmolina030/TFM/data/token_lengths")
SHARD = 100_000
RID = re.compile(r'^\{"id":\s*"((?:[^"\\]|\\.)*)"')
WINDOW, FIRST_PASS = 7172, 3614


def keys_of(path):
    for line in open(path, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            yield (d["id"], d.get("_source", "")), d


def still_capped(lang):
    """Capped translations, minus those the loop repair has since replaced."""
    capped = {(d["id"], d["_source"]) for _, d in keys_of(QC) if d["lang"] == lang}
    for side in (TR / lang).glob("*.retranslated.fix-loops.jsonl"):
        for k, d in keys_of(side):
            if d.get("finish_reason") != "length":
                capped.discard(k)
    return capped


def full_translations(lang):
    """Documents translate_full.py translated in full: (id, source) -> record (smoke tests
    left out; with several phases, the later one wins)."""
    full = {}
    for side in sorted((TR / lang).glob("full.*.jsonl")):
        if side.name.startswith("full.smoke"):
            continue
        for line in open(side, encoding="utf-8"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            d["_phase"] = side.name[len("full."):-len(".jsonl")]
            full[(d["id"], d.get("_source", ""))] = d
    return full


def still_looping(lang):
    """phase -> the documents its final check still called loops (full_<phase>.check.jsonl). The
    rebuild no longer waits for a clean check (two faithful translations of repetitive sources held
    one up on 2026-12-09); such a document is delivered and listed as loop_suspected."""
    loops = collections.defaultdict(set)
    for f in QC.parent.glob("full_*.check.jsonl"):
        phase = f.name[len("full_"):-len(".check.jsonl")]
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            if d.get("lang") == lang and d.get("verdict") == "loop":
                loops[phase].add((d["id"], d["_source"]))
    return loops


def fix_lines(text, fixes):
    """The text with every line that has a translation in fixes replaced by it (the spaces
    around the line stay), and how many lines were replaced."""
    out, n = [], 0
    for line in text.split("\n"):
        t = line.strip()
        r = fixes.get(t) if len(t) >= 40 else None
        if r is not None:
            line = line[:len(line) - len(line.lstrip())] + r + line[len(line.rstrip()):]
            n += 1
        out.append(line)
    return ("\n".join(out), n) if n else (text, 0)


def strip_chunk(args):
    """The documents of a chunk that had notes: (key, translation without them, what was removed)."""
    lang, docs = args
    out = []
    for k, text, source in docs:
        clean, removed = strip_notes(lang, text, source)
        if removed:
            out.append((k, clean, removed))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--langs", nargs="+", default=["es", "en"])
    args = p.parse_args()

    tfm_split, source = {}, {}
    for split in ("train", "dev", "test"):
        for k, d in keys_of(S600 / f"{split}.jsonl"):
            tfm_split[k] = split
            source[k] = d["text"]
    print(f"sample: {len(tfm_split):,} documents", flush=True)

    layout = collections.defaultdict(list)
    for f in sorted(RAW.glob("*/*.jsonl")):
        src, split = f.parent.name, f.name.split("_")[0]
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            m = RID.match(line)
            doc_id = json.loads('"%s"' % m.group(1)) if m else json.loads(line)["id"]
            if (doc_id, src) in tfm_split:
                d = json.loads(line)
                layout[(src, split)].append((d["id"], d.get("meta", {})))
    placed = sum(len(v) for v in layout.values())
    if placed != len(tfm_split):
        raise SystemExit(f"only {placed:,} of {len(tfm_split):,} documents found in {RAW}")

    lengths = {}
    for split in ("train", "dev", "test"):
        for k, d in keys_of(LENGTHS / f"{split}.jsonl"):
            lengths[k] = (d["latxa"], d["propella"])

    for lang in args.langs:
        text = {}
        for f in sorted((TR / lang).glob("*.part*of2.jsonl")):
            for k, d in keys_of(f):
                text[k] = d[f"text_{lang}"]
        missing = [k for k in tfm_split if not text.get(k, "").strip()]
        if missing:
            raise SystemExit(f"{lang}: {len(missing):,} documents without a translation, e.g. {missing[:3]}")
        capped = still_capped(lang)
        full = full_translations(lang)
        loops = still_looping(lang)
        for k, d in full.items():
            text[k] = d[f"text_{lang}"]
        print(f"{lang}: {len(full):,} documents translated in full", flush=True)

        keys, kinds, log = list(tfm_split), collections.Counter(), []
        chunks = ((lang, [(k, text[k], source[k]) for k in keys[i:i + 2000]]) for i in range(0, len(keys), 2000))
        with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))) as pool:
            for changed in pool.imap_unordered(strip_chunk, chunks):
                for k, clean, removed in changed:
                    text[k] = clean
                    kinds.update(r["kind"] for r in removed)
                    log.append({"id": k[0], "source": k[1], "removed": removed})
        with open(QC.parent / NOTES_LOG.format(lang), "w", encoding="utf-8") as out:
            for row in sorted(log, key=lambda r: (r["source"], r["id"])):
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{lang}: translator's notes removed from {len(log):,} documents: {dict(kinds)}", flush=True)

        fixes, fixes_path = {}, QC.parent / f"line_fixes.{lang}.jsonl"
        if fixes_path.exists():
            for line in open(fixes_path, encoding="utf-8"):
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                fixes[d["line"]] = d["translation"]
        if fixes:
            n_lines = n_docs = 0
            for k in keys:
                if tfm_split[k] != "test":
                    text[k], n = fix_lines(text[k], fixes)
                    n_lines += n
                    n_docs += n > 0
            print(f"{lang}: {n_lines:,} lines left in another language replaced by their translation, "
                  f"in {n_docs:,} documents", flush=True)

        name = f"latxa-corpus-v2-600k-{lang}"
        final, tmp = TR / name, TR / f"{name}.building"
        if tmp.exists():
            shutil.rmtree(tmp)
        counts, qc = collections.Counter(), []
        for (src, split), docs in sorted(layout.items()):
            (tmp / src).mkdir(parents=True, exist_ok=True)
            for n in range(0, len(docs), SHARD):
                with open(tmp / src / f"{split}_{n // SHARD:05d}.jsonl", "w", encoding="utf-8") as out:
                    for doc_id, meta in docs[n:n + SHARD]:
                        k = (doc_id, src)
                        out.write(json.dumps({"id": doc_id, "text": text[k], "meta": meta},
                                             ensure_ascii=False) + "\n")
                        lx, pr = lengths[k]
                        if k in full:
                            issues = [name for name, hit in (
                                ("loop_trimmed", full[k].get("trimmed", 0) > 0),
                                ("piece_short", full[k].get("short_kept", 0) > 0),
                                ("piece_untranslated", full[k].get("kept_source", 0) > 0
                                 or full[k].get("left_language", 0) > 0),
                                ("piece_refused", full[k].get("refused", 0) > 0),
                                ("loop_suspected", k in loops.get(full[k]["_phase"], ()))) if hit]
                        else:
                            issues = [name for name, hit in (
                                ("cut_at_length_limit", k in capped),
                                ("source_cut_3614", tfm_split[k] == "test" and lx > FIRST_PASS),
                                ("source_cut_7172", tfm_split[k] != "test" and pr > WINDOW)) if hit]
                        if issues:
                            qc.append({"id": doc_id, "source": src, "split": split, "issues": issues})
            counts[split] += len(docs)
        with open(tmp / "translation_qc.jsonl", "w", encoding="utf-8") as out:
            for row in qc:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        old = TR / f"{name}.old"
        if final.exists():
            final.rename(old)
        tmp.rename(final)
        if old.exists():
            shutil.rmtree(old)
        issues = collections.Counter(i for r in qc for i in r["issues"])
        print(f"{lang}: {sum(counts.values()):,} documents -> {final}  "
              f"{dict(counts)}  incomplete: {dict(issues)}", flush=True)


if __name__ == "__main__":
    main()
