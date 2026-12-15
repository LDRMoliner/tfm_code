#!/usr/bin/env python
"""
Lines left untranslated inside the delivered translations, translated one by one.

After translate_full.py a little of the delivered text still reads as Basque (0.7% of the
Spanish corpus on 2026-12-09), or as the other target language: a headline in a list of
headlines, a notice at the foot of a page, a quotation. Each of those is less than what fails
a piece (200 characters of Basque), or the model gave it back as it was in every attempt.
Here every such line is translated on its own, with a request that names the language it is
in, and export_translations.py puts the translation in its place.

    python translate_lines.py collect                 # CPU: which lines, from the delivery corpora
    python translate_lines.py translate --lang es     # GPU (tp=2)
    python translate_lines.py recheck                 # CPU: the tables against the rules as they are now

A line gets a translation of its own when it is in Basque; when it is Spanish inside an English
translation (the Spanish half of a bilingual page); or when it is English inside a Spanish
translation and comes back in three documents or more (a cookie notice, a share button: a
single English line is most often a title or a quotation, and stays).

collect writes data/translation_qc/lines_todo.<lang>.jsonl: {line, src, docs}, a line being a
line of a delivered translation, stripped, of 40 characters or more, that reads as Basque or
as the other target language (translate_full.reads_as). Documents still cut at the annotator's
window are left out (translate_full.py is redoing them), and so is the TFM test split, which
is never read.
translate writes data/translation_qc/line_fixes.<lang>.jsonl: {line, translation} for every
line whose translation passes the checks: in the target language (or of no language: names),
on one line, neither a refusal nor a loop, between 0.4 and 2.5 times as long, with every link
and every figure of three digits or more as it was. The others go to
line_fixes.<lang>.rejected.jsonl and stay as they are. Stoppable at any moment; a rerun skips
the lines already decided.
"""
import argparse
import collections
import json
import os
import re
import signal
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, "/home/mmolina030/TFM/scripts/training")
import translate_full as tf                                           # noqa: E402
from translate_corpus import SYSTEM, LANG_NAME, IN_DIR, OUT_ROOT      # noqa: E402

QC_DIR = tf.QC_DIR
RID = re.compile(r'^\{"id":\s*"((?:[^"\\]|\\.)*)"')
MIN_CHARS = 40
LINK = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\w+")
FIGURES = re.compile(r"\d{3,}")


def wanted(line, lang):
    """The language a delivered line is still in, if it is not the target's: eu, or the other
    target language; None for a line that is fine (or too short, or of no language)."""
    if len(line) < MIN_CHARS or len(line.split()) < 4:
        return None
    r = tf.reads_as(LINK.sub(" ", line))
    return r if r in ("eu", tf.OTHER[lang]) else None


def worth(lang, src, docs):
    """Whether a line in language src, seen in that many documents, gets a translation of its own.
    Basque always. Spanish inside an English translation always: it is the Spanish half of a
    bilingual page. English inside a Spanish translation only when it comes back in three documents
    or more (a cookie notice, a share button): a single English line is most often the title of a
    paper, a song, a quotation, which a translator leaves as it is."""
    return src == "eu" or lang == "en" or docs >= 3


def scan_file(args):
    path, lang, keys, cut = args
    src_name = Path(path).parent.name
    found = collections.Counter()
    for raw in open(path, encoding="utf-8"):
        m = RID.match(raw)
        k = (json.loads('"%s"' % m.group(1)), src_name) if m else None
        if k is None or k not in keys or k in cut:
            continue
        seen = set()
        for line in json.loads(raw)["text"].split("\n"):
            line = line.strip()
            if line not in seen and wanted(line, lang):
                seen.add(line)
                found[line] += 1
    return found


def collect(args):
    keys = set()
    for split in ("train", "dev"):
        for raw in open(IN_DIR / f"{split}.jsonl", encoding="utf-8"):
            d = json.loads(raw)
            keys.add((d["id"], d.get("_source", "")))
    for lang in args.langs:
        corpus = OUT_ROOT / f"latxa-corpus-v2-600k-{lang}"
        cut = set()
        for raw in open(corpus / "translation_qc.jsonl", encoding="utf-8"):
            d = json.loads(raw)
            if any(i.startswith("source_cut") or i == "cut_at_length_limit" for i in d["issues"]):
                cut.add((d["id"], d["source"]))
        files = sorted(corpus.glob("*/*.jsonl"))
        lines = collections.Counter()
        with Pool(args.workers, initializer=signal.signal, initargs=(signal.SIGTERM, signal.SIG_DFL)) as pool:
            for found in pool.imap_unordered(scan_file, [(str(f), lang, keys, cut) for f in files]):
                lines.update(found)
        out = QC_DIR / f"lines_todo.{lang}.jsonl"
        by = collections.Counter()
        with open(out, "w", encoding="utf-8") as f:
            for line, n in sorted(lines.items(), key=lambda x: (-x[1], x[0])):
                src = wanted(line, lang)
                if not worth(lang, src, n):
                    by["left: English seen in fewer than 3 documents"] += 1
                    continue
                by[src] += 1
                f.write(json.dumps({"line": line, "src": src, "docs": n}, ensure_ascii=False) + "\n")
        print(f"{lang}: {len(lines):,} different lines to translate ({sum(len(l) for l in lines) / 1e6:.2f} M characters), "
              f"in {sum(lines.values()):,} places; by language {dict(by)} -> {out}", flush=True)


BULLET = re.compile(r"^(?:[-*•·#>+]+|\d{1,3}[.)])[ \t]+")


def framed(line, out):
    """The translation with the line's bullet put back if the model dropped it."""
    out = out.strip()
    m = BULLET.match(line)
    if m and not out.startswith(m.group(0).strip()):
        out = m.group(0) + out
    return out


def accept(lang, line, out, hit):
    """None if the translation of the line can take its place, else why not."""
    out = out.strip()
    if hit:
        return "limit"
    if out.count("|") != line.count("|"):
        return "table bars changed"
    if not out or out == line:
        return "unchanged"
    if "\n" in out:
        return "several lines"
    if any(x.rstrip(".,;:)") not in out for x in LINK.findall(line)):
        return "link changed"
    if any(x not in out for x in FIGURES.findall(line)):
        return "figure changed"
    if tf.refused(line, out):
        return "refusal"
    if not 0.4 * len(line) <= len(out) <= 2.5 * len(line) + 20:
        return "length"
    if tf.reads_as(out) in ("eu", tf.OTHER[lang], "xx"):
        return "language"
    if tf.is_loop(line, out):
        return "loop"
    return None


STOP = False


def _on_signal(signum, frame):
    global STOP
    STOP = True
    print(f"\n[signal {signum}] finishing the current batch, then stopping", flush=True)


def translate(args):
    from vllm import LLM, SamplingParams
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    lang, lang_full = args.lang, LANG_NAME[args.lang]
    todo = [json.loads(l) for l in open(QC_DIR / f"lines_todo.{lang}.jsonl", encoding="utf-8")]
    good_path, bad_path = QC_DIR / f"line_fixes.{lang}.jsonl", QC_DIR / f"line_fixes.{lang}.rejected.jsonl"
    done = set()
    for p in (good_path, bad_path):
        if p.exists():
            kept = []
            for raw in open(p, encoding="utf-8"):
                try:
                    done.add(json.loads(raw)["line"]); kept.append(raw)
                except json.JSONDecodeError:
                    pass
            p.write_text("".join(kept), encoding="utf-8")
    todo = [r for r in todo if r["line"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"[{lang_full}] {len(todo):,} lines to translate, {len(done):,} already decided", flush=True)
    if not todo:
        return
    llm = LLM(model=args.model, max_model_len=args.max_model_len, tensor_parallel_size=args.tp,
              gpu_memory_utilization=args.gpu_mem_util, kv_cache_dtype=args.kv_cache_dtype,
              enforce_eager=os.environ.get("ENFORCE_EAGER", "1") == "1",
              disable_custom_all_reduce=os.environ.get("DISABLE_CUSTOM_AR", "1") == "1",
              trust_remote_code=True)
    tok = llm.get_tokenizer()

    def prompt(line, src):
        return tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": f"Translate the following {tf.LANG_OF[src]} text into {lang_full}. "
                                         f"The translation must be entirely in {lang_full}:\n\n{line}"}],
            tokenize=False, add_generation_prompt=True)

    def run(rows, temp, seed):
        params = [SamplingParams(temperature=temp, seed=seed,
                                 max_tokens=2 * len(tok.encode(r["line"], add_special_tokens=False)) + 64)
                  for r in rows]
        outs = llm.generate([prompt(r["line"], r["src"]) for r in rows], params, use_tqdm=False)
        return [(o.outputs[0].text, o.outputs[0].finish_reason == "length") for o in outs]

    t0, n_ok, n_bad, why_not = time.time(), 0, 0, collections.Counter()
    with open(good_path, "a", encoding="utf-8") as good, open(bad_path, "a", encoding="utf-8") as bad:
        for i in range(0, len(todo), args.batch):
            if STOP:
                break
            rows = todo[i:i + args.batch]
            left = []
            for r, (out, hit) in zip(rows, run(rows, 0.0, 0)):
                out = framed(r["line"], out)
                why = accept(lang, r["line"], out, hit)
                if why is None:
                    good.write(json.dumps({"line": r["line"], "translation": out}, ensure_ascii=False) + "\n")
                    n_ok += 1
                else:
                    left.append(r)
            if left:
                for r, (out, hit) in zip(left, run(left, 0.3, 1)):
                    out = framed(r["line"], out)
                    why = accept(lang, r["line"], out, hit)
                    if why is None:
                        good.write(json.dumps({"line": r["line"], "translation": out}, ensure_ascii=False) + "\n")
                        n_ok += 1
                    else:
                        bad.write(json.dumps({"line": r["line"], "why": why}, ensure_ascii=False) + "\n")
                        n_bad += 1; why_not[why] += 1
            for f in (good, bad):
                f.flush(); os.fsync(f.fileno())
            el = time.time() - t0
            print(f"  {min(i + args.batch, len(todo)):,}/{len(todo):,} lines in {el / 60:.1f} min; translated {n_ok:,}, "
                  f"left as they are {n_bad:,} {dict(why_not)}", flush=True)
    if STOP:
        print("stopped cleanly; rerun to continue", flush=True)
        sys.exit(3)
    print(f"done: {n_ok:,} lines translated, {n_bad:,} left as they are", flush=True)


def recheck(args):
    """The table of a language against the rules as they are now (CPU): a translation that no longer
    passes, or a line that is no longer worth one, moves to the rejected file."""
    for lang in args.langs:
        good_path, bad_path = QC_DIR / f"line_fixes.{lang}.jsonl", QC_DIR / f"line_fixes.{lang}.rejected.jsonl"
        if not good_path.exists():
            continue
        todo = {}
        for raw in open(QC_DIR / f"lines_todo.{lang}.jsonl", encoding="utf-8"):
            d = json.loads(raw)
            todo[d["line"]] = d
        keep, drop = [], collections.Counter()
        with open(bad_path, "a", encoding="utf-8") as bad:
            for raw in open(good_path, encoding="utf-8"):
                try:
                    d = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                t = todo.get(d["line"])
                src = t["src"] if t else wanted(d["line"], lang)
                out = framed(d["line"], d["translation"])
                why = ("no longer wanted" if src is None or (t is not None and not worth(lang, src, t["docs"]))
                       else accept(lang, d["line"], out, False))
                if why is None:
                    keep.append(json.dumps({"line": d["line"], "translation": out}, ensure_ascii=False) + "\n")
                else:
                    drop[why] += 1
                    bad.write(json.dumps({"line": d["line"], "why": why}, ensure_ascii=False) + "\n")
        tmp = good_path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(keep), encoding="utf-8")
        tmp.replace(good_path)
        print(f"{lang}: {len(keep):,} translations kept, {sum(drop.values()):,} dropped {dict(drop)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recheck")
    r.add_argument("--langs", nargs="+", default=["es", "en"])
    c = sub.add_parser("collect")
    c.add_argument("--langs", nargs="+", default=["es", "en"])
    c.add_argument("--workers", type=int, default=12)
    t = sub.add_parser("translate")
    t.add_argument("--lang", required=True, choices=["es", "en"])
    t.add_argument("--limit", type=int, default=0, help="first N lines only (smoke test)")
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--model", default="HiTZ/Latxa-Llama-3.1-70B-Instruct-v2-FP8")
    t.add_argument("--tp", type=int, default=2)
    t.add_argument("--max-model-len", type=int, default=8192)
    t.add_argument("--gpu-mem-util", type=float, default=0.94)
    t.add_argument("--kv-cache-dtype", default="fp8")
    args = p.parse_args()
    {"collect": collect, "translate": translate, "recheck": recheck}[args.cmd](args)


if __name__ == "__main__":
    main()
