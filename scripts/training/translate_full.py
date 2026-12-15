#!/usr/bin/env python
"""
Translate documents in full, with no loops left.

The earlier passes translated at most the annotator's window (7,172 propella tokens) and
kept a looping translation whenever the repair could not fix it. This pass has no length
cap. Each document is cut into pieces of ~1,500 translator tokens at line, then sentence,
then word boundaries; every piece is translated greedily with the same model and prompt as
the first pass, and every piece is checked. A piece whose translation runs into its token
limit, or repeats itself more than its source does, is a loop: it is split in two and both
halves are retried, down to pieces of a few dozen tokens. A piece that still loops is
retried with light sampling, and if every attempt loops, its repeated tail is cut off and
the document is counted as trimmed. No looping text is ever kept.

Since 2026-12-08 a piece also fails when its translation is not in the target language
(still Basque, or Spanish where English was asked for) or when the model declined it or
talked about it instead of translating it. Such a piece is split and retried the same way;
a piece the model will not translate in any attempt stays as it is in the source, never as
the refusal, and one that stays in the wrong language is counted (left_language).

    python translate_full.py scan [--long]           # CPU: which translations to redo
    python translate_full.py translate --lang es --todo data/translation_qc/full_step1.jsonl \
        --phase step1                                # GPU (tp=2)

scan writes data/translation_qc/full_step1.jsonl (with --long: full_step2.jsonl), one row
per document and language with the reasons:
    loop          the stored translation still hits the length limit (the repair gave up)
    loop_hidden   it ended normally but repeats itself far more than its source
    short         it is far shorter than its source: part of the document is missing
    test_cut_3614 a TFM test document, translated only up to 3,614 translator tokens
    window_7172   (--long) translated only up to the annotator's 7,172-token window

translate writes <OUT_ROOT>/<lang>/full.<phase>.jsonl, one line per document:
    {id, _source, split, text_<lang>, src_tokens, pieces, resplit, sampled, short_kept, trimmed,
     kept_source, refused, left_language, rescued, kept_target_chars}
Stoppable at any moment: every batch is fsynced and a rerun skips what is there.
"""
import argparse
import json
import os
import re
import signal
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/home/mmolina030/TFM/scripts/training")
from translate_corpus import SYSTEM, LANG_NAME, IN_DIR, OUT_ROOT     # noqa: E402

ROOT = Path("/home/mmolina030/TFM")
QC_DIR = ROOT / "data/translation_qc"
LENGTHS = ROOT / "data/token_lengths"
WINDOW, FIRST_PASS = 7172, 3614

WORD = re.compile(r"\w+", re.U)


def repeats(text):
    """(share of substantial lines that are duplicates, share of word 5-grams that are
    repeats). None where the text is too short to judge."""
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 25]
    line_dup = (len(lines) - len(set(lines))) / len(lines) if len(lines) >= 8 else None
    w = WORD.findall(text.lower())
    if len(w) >= 50:
        grams = list(zip(w, w[1:], w[2:], w[3:], w[4:]))
        gram_rep = 1 - len(set(grams)) / len(grams)
    else:
        gram_rep = None
    return line_dup, gram_rep


def tail_period(text, tail=3000, min_span=240, max_period=400):
    """Length of the block the text ends on if that block repeats back to back over at least
    min_span characters (and at least 4 times), else 0. The signature of greedy looping."""
    t = text.rstrip()[-tail:]
    n = len(t)
    for p in range(4, min(max_period, n // 4) + 1):
        k = n - 1 - p
        while k >= 0 and t[k] == t[k + p]:
            k -= 1
        if n - 1 - k >= max(min_span, 3 * p):
            return p
    return 0


def tail_repeats(text, lo=4, hi=400, tail=12000):
    """How many times, back to back, the text ends on a block of lo-hi characters (the block it
    repeats most); 1.0 if it ends on no repeat."""
    t = text.rstrip()[-tail:]
    n, best = len(t), 1.0
    for p in range(max(lo, 4), min(hi, n // 2) + 1):
        k = n - 1 - p
        while k >= 0 and t[k] == t[k + p]:
            k -= 1
        if n - 1 - k >= 40:
            best = max(best, (n - 1 - k + p) / p)
    return best


def source_endings(src):
    """The source's ending as it is, without trailing marks, and without a short last line."""
    t = src.rstrip()
    yield t
    yield t.rstrip(".,;:!?…·•‹›«»<>|/\\-–—*~ \t\n")
    head, _, last = t.rpartition("\n")
    if head and len(last.strip()) <= 20:
        yield head


def line_repeats(src, tail=60):
    """How many of the source's last lines open the same way (their first 15 characters)."""
    lines = [l.strip() for l in src.rstrip().split("\n") if len(l.strip()) >= 15][-tail:]
    return max(Counter(l[:15] for l in lines).values()) if lines else 0


def looping_tail(src, out):
    """The translation ends on a looping block, repeated more than one extra time beyond the
    source's own ending. The source's repeats are also counted once a trailing mark or a short
    last line is set aside: on 2026-11-28 two sources ended on 4 and 28 repeats hidden behind a
    final '.' and a '‹ ›' line, and their faithful translations were called loops."""
    p = tail_period(out)
    if not p:
        return False
    r_out = tail_repeats(out, p, p)
    r_src = max(tail_repeats(e, int(p / 2.5), int(p / 0.4) + 1) for e in source_endings(src))
    r_src = max(r_src, line_repeats(src))
    return r_out > 1.25 * r_src + 1


def gram_share(text):
    """Share of word 5-grams that are repeats, however short the text (0 under five words)."""
    w = WORD.findall(text.lower())
    if len(w) < 5:
        return 0.0
    grams = list(zip(w, w[1:], w[2:], w[3:], w[4:]))
    return 1 - len(set(grams)) / len(grams)


def loop_signals(src, out):
    """How much more the translation repeats than its source. The source's repeats are counted
    even when it is too short to judge alone: a title said four times in 45 Basque words is
    60 words in Spanish, and counting the source as 0 made that look like a loop."""
    ls, gs = repeats(src)
    lo, go = repeats(out)
    return {"line_excess": (lo - ls) if lo is not None and ls is not None else 0.0,
            "gram_excess": (go - (gs if gs is not None else gram_share(src))) if go is not None else 0.0,
            "tail": looping_tail(src, out),
            "ratio": len(out) / max(len(src), 1)}


LINE_EXCESS, GRAM_EXCESS, MAX_RATIO, MIN_RATIO = 0.10, 0.20, 2.5, 0.45


def is_loop(src, out, s=None, strict=False):
    s = s or loop_signals(src, out)
    if strict:
        return (s["gram_excess"] > 0.30 or s["tail"]
                or (s["line_excess"] > 0.20 and s["gram_excess"] > 0.10)
                or (s["ratio"] > MAX_RATIO and len(out) > 400))
    return (s["line_excess"] > LINE_EXCESS or s["gram_excess"] > GRAM_EXCESS or s["tail"]
            or (s["ratio"] > MAX_RATIO and len(out) > 400))


def incomplete(src, out):
    """Far shorter than its source: part of it was left out (calibration: 1.5-2.4% of ordinary
    translations, e.g. a blog post whose article was skipped and only its link list kept)."""
    return len(src) > 400 and len(out) < MIN_RATIO * len(src)


def too_long(src, out):
    """A title answered with a paragraph about it instead of its translation (seen on sources
    of 22-74 characters: a made-up bertso, notes on why a name is left as it is)."""
    return len(src) <= 80 and len(out) > MAX_RATIO * len(src) + 150


FUNC = {
    "eu": set("eta da du ez bat ere edo baina dira zen dute egin izan dago behar dela zuen beste hau hori honek "
              "dugu duzu baino zer nola bere ziren zituen dituzte ditu diren daude gabe bezala ondoren baita ezin "
              "nahi horiek hauek gure zure nire izango egiten asko guztiak orain gero zein edota dut naiz gara "
              "zait zaio digu diote zion zioten zuten genuen nuen direla duela dutela duen duten izateko egiteko "
              "buruz arabera bidez artean batzuk berriz ahal".split()),
    "es": set("de la que el en y los del las por con una para es se al lo como más pero sus le ya este porque "
              "esta entre cuando muy sin sobre también su fue han hay ser está están desde hasta todo todos nos "
              "él ella eso esto donde quien qué cada otro otra otros".split()),
    "en": set("the and of to in is for with on that this are be as by it from at or an was have not you your "
              "we our they them his her their its which will would can been were had but if there what when "
              "who all one more about into than then so out up did".split()),
}
NOT = {
    "es": set("et est des une du dans pour qui pas aux avec cette sont nous vous ont été être mais où leur très "
              "els amb és dels aquest aquesta són però més també això "
              "não uma em do são foi mais ao pelo pela você isso "
              "che il è non sono della delle degli gli anche questo più nel nella alla dei".split()),
    "en": set("der das und ist nicht ein eine für auf zu sich auch sie wir ich het een dat niet zijn voor ook bij "
              "von dem".split()),
}
WORDS = re.compile(r"[a-zà-öø-ÿœ]+")
NAMES = re.compile(r"(?<![^\W\d_])[A-ZÀ-ÖØ-ÞŒ][^\W\d_]*")
LETTERS = re.compile(r"[^\W\d_]{2}")
OTHER = {"es": "en", "en": "es"}
LANG_OF = {"eu": "Basque", "es": "Spanish", "en": "English"}


def reads_as(line):
    """en, es or eu when the line has at least two function words of that language, they are 8% of
    its words or more, and no other language has half as many; "xx" when it only looks Spanish or
    English (French, Catalan, German...); else None (names, lists, codes)."""
    words = WORDS.findall(line.lower())
    if len(words) < 5:
        return None
    named = NAMES.findall(line)
    if len(named) >= 0.6 * len(words):
        return None
    (n1, l1), (n2, _) = sorted(((sum(w in S for w in words), l) for l, S in FUNC.items()), reverse=True)[:2]
    if not (n1 >= 2 and n1 >= 0.08 * len(words) and n1 > 2 * n2):
        return None
    if l1 in NOT:
        other = sum(w in NOT[l1] for w in words)
        if other >= 2 and 3 * other >= n1:
            return "xx"
    return l1


def line_langs(text, min_chars=40):
    """Characters in the text's lines of min_chars or more, by the language each line reads as."""
    c = Counter()
    for line in text.split("\n"):
        line = line.strip()
        if len(line) >= min_chars:
            c[reads_as(line)] += len(line)
    return c


def wrong_language(lang, out):
    """Not in the target language: Basque is left in it (200 characters of lines that read as
    Basque, or 80 that are 15% of its longer lines), or 200 characters and 30% of its longer lines
    are in the other target language (an English translation written in Spanish). A text of short
    lines only is judged as a whole. Lines without function words -- names, addresses, lists,
    codes -- count for no language."""
    c = line_langs(out)
    judged = sum(c.values())
    if judged < 200:
        whole = reads_as(out)
        return len(out) >= 100 and whole in ("eu", OTHER[lang])
    if c["eu"] >= 200 or (c["eu"] >= 80 and c["eu"] >= 0.15 * judged):
        return True
    return c[OTHER[lang]] >= 200 and c[OTHER[lang]] >= 0.3 * judged


REFUSAL = re.compile(
    r"\bI (?:cannot|can[’']?t|can not|am unable to|am not able to|won[’']?t|will not) (?:translate|"
    r"provide (?:you with )?(?:a |an |the )?(?:\w+ )?translation|create (?:explicit|content)|generate (?:explicit|content)|"
    r"fulfil+ (?:that|this|your) request)"
    r"|\b(?:I(?:[’']m| am) sorry|I apologi[sz]e),? but (?:I (?:cannot|can[’']?t|am unable|am not able)|it (?:seems|appears)|the text|there is no text|this text)"
    r"|\bthe text you(?:[’']ve| have)? provided (?:does not|doesn[’']t|is not|isn[’']t|appears|seems)"
    r"|\b(?:not|contain|be|is) a translation request\b|\bplease provide (?:the|more|a) (?:text|context)\b"
    r"|\bis there (?:anything|something) else I can help you with\b|\bcan I help you with something else\b"
    r"|\bas a professional translator, I\b|\bexceeds the character limit\b|\bunable to provide an? (?:accurate |full |complete )?translation\b"
    r"|\bno puedo (?:traducir|proporcionar (?:una |la )?traducci[oó]n|crear contenido|generar contenido|cumplir con (?:esa|esta|tu|su) solicitud)"
    r"|\blo siento,? pero no puedo (?:traducir|proporcionar|ayudar|cumplir)|\bno se puede traducir contenido\b"
    r"|\bsi puedes proporcionar (?:el|un|más) (?:texto|contexto)\b|\b¿?hay algo más en lo que (?:te |le )?pueda ayudar"
    r"|\bpuedo ofrecerte una traducci[oó]n parcial\b"
    r"|\bno (?:actual |real )?translation (?:is |was )?(?:needed|necessary|required)\b"
    r"|\b(?:rather than|not) a text that (?:requires|needs) (?:a )?translation\b"
    r"|\b(?:this|the (?:provided |given )?text) (?:appears|seems) to be (?:a |an )?(?:sequence|list|series|table|collection|string|set|mix|jumble) of "
    r"(?:numbers|digits|codes|characters|symbols|letters|unrelated|random)"
    r"|\bI(?:[’']ll| will) provide the same (?:sequence|text|list)\b|\bnumbers are universally understood\b"
    r"|\bno (?:se )?(?:necesita|requiere) (?:ninguna )?traducci[oó]n\b|\bno hay (?:nada|texto) que traducir\b"
    r"|\b(?:este|el) texto parece ser (?:una |un )?(?:secuencia|lista|serie|tabla|conjunto|mezcla) de (?:n[uú]meros|d[ií]gitos|c[oó]digos|caracteres|s[ií]mbolos|letras)", re.I)
REFUSAL_PLAIN = re.compile(r"\bI (?:cannot|can[’']?t) (?:help|assist) (?:you )?with (?:that|this)\b"
                           r"|\bno puedo ayudar(?:te|le)? con (?:eso|esto)\b", re.I)
SRC_ON_TASK = re.compile(r"openai|chatgpt|adimen artifizial|hizkuntza[- ]eredu|translation request|I (?:cannot|can[’']?t) translate"
                         r"|no puedo traducir|ezin (?:dut|dugu|da) (?:\w+ ){0,3}itzul|itzul\w* (?:\w+ ){0,3}ezin"
                         r"|itzulpen\w* (?:\w+ ){0,2}(?:behar|beharrik)|itzuli beharrik|no translation|traducci[oó]n", re.I)
SRC_CANNOT = re.compile(r"\bezin\b|\bI (?:cannot|can[’']?t)\b|\bno puedo\b", re.I)


def refused(src, out):
    """The model declined the piece, or talked about it instead of translating it, and the piece
    says nothing of the kind itself (a dialogue, a page quoting a chatbot)."""
    if REFUSAL.search(out) and not SRC_ON_TASK.search(src):
        return True
    return bool(REFUSAL_PLAIN.search(out)) and not SRC_CANNOT.search(src) and not SRC_ON_TASK.search(src)


def verdict(src, out):
    """What the final check makes of a finished translation: None if fine, else
    'loop'        a looping tail, or far too long and repeating itself -- fails the phase;
    'too_long'    far too long without a loop: commentary instead of a translation (on a title
                  of up to 80 characters only a looping tail counts as a loop, since the
                  commentary quotes the title over and over);
    'repetitive'  repeats more than its source but no loop signature. Pieces are checked one by
                  one while translating, so this comes from repeats across pieces: bilingual pages
                  whose Basque and Spanish halves translate alike, or list lines whose shared
                  phrase takes more words in the translation."""
    s = loop_signals(src, out)
    if not is_loop(src, out, s, strict=True):
        return None
    far = s["ratio"] > MAX_RATIO and len(out) > 400
    if s["tail"] or (far and len(src) > 80 and (s["gram_excess"] > 0.10 or s["line_excess"] > 0.10)):
        return "loop"
    return "too_long" if far else "repetitive"


def trim_tail(text):
    """Cut a looping tail back to its first occurrence."""
    t = text.rstrip()
    p = tail_period(t)
    if not p:
        return t
    k = len(t) - 1 - p
    while k >= 0 and t[k] == t[k + p]:
        k -= 1
    return t[:k + 1 + p].rstrip()


SENT = re.compile(r"(?<=[.!?;:])(\s+)")


def sentences(text):
    """[(sentence, the whitespace after it)], the whitespace kept exactly as it was."""
    parts = SENT.split(text)
    return [(parts[i], parts[i + 1] if i + 1 < len(parts) else "") for i in range(0, len(parts), 2)]


def units_of(text):
    """(unit, separator after it) at line breaks; empty lines are kept as separators."""
    lines = text.split("\n")
    return [(l, "\n" if i < len(lines) - 1 else "") for i, l in enumerate(lines)]


def split_long(unit, sep, n, limit):
    """A line longer than the limit: by sentences, then by words."""
    if n(unit) <= limit:
        return [(unit, sep)]
    out = []
    sents = sentences(unit)
    if len(sents) > 1:
        for i, (s, ws) in enumerate(sents):
            out += split_long(s, ws if i < len(sents) - 1 else sep, n, limit)
        return out
    words = unit.split(" ")
    if len(words) == 1:
        return [(unit, sep)]
    cur = []
    for w in words:
        cur.append(w)
        if n(" ".join(cur)) > limit and len(cur) > 1:
            out.append((" ".join(cur[:-1]), " "))
            cur = [w]
    out.append((" ".join(cur), sep))
    return out


def pieces(text, n, limit):
    """[(piece, separator after it)] of at most ~limit tokens each, in document order."""
    units = []
    for u, sep in units_of(text):
        units += split_long(u, sep, n, limit)
    out, cur, cur_n, has, prev_sep = [], "", 0, False, ""
    for u, sep in units:
        k = n(u) + 1
        if has and cur_n + k > limit:
            out.append((cur, prev_sep))
            cur, cur_n, has = "", 0, False
        if has:
            cur += prev_sep
        cur += u
        cur_n += k
        prev_sep, has = sep, True
    if has or not out:
        out.append((cur, ""))
    return out


def halve(text):
    """Two halves and the exact text between them -- at a line break, else a sentence end,
    else a space, nearest the middle -- or None when it cannot be split."""
    lines, words = text.split("\n"), text.split(" ")
    for parts in ([(l, "\n") for l in lines[:-1]] + [(lines[-1], "")],
                  sentences(text),
                  [(w, " ") for w in words[:-1]] + [(words[-1], "")]):
        if len(parts) >= 2:
            total, acc = len(text), 0
            for i, (p, ws) in enumerate(parts[:-1]):
                acc += len(p) + len(ws)
                if acc >= total / 2:
                    break
            a = "".join(p + ws for p, ws in parts[:i]) + parts[i][0]
            b = "".join(p + ws for p, ws in parts[i + 1:])
            if a.strip() and b.strip():
                return a, b, parts[i][1]
    return None


def lang_pieces(text, n, limit, lang, min_keep=200):
    """pieces(), with the stretches that are already in the target language set apart, to be kept
    as they are: [(piece, separator after it, keep)]. A stretch is kept when it is made of lines
    that read as the target language, with nothing between them but empty lines and lines without
    a word (figures, rules), and those lines come to min_keep characters. Every other line goes to
    the model, also a short one between two kept paragraphs: on a bilingual page that is where a
    Basque heading sits. Measured on 2026-12-08: an eighth of the long documents' text is Spanish
    already, and a quarter of the pages whose translation came back with Basque in it; the model
    copied such pages whole, Basque included."""
    lines = units_of(text)
    tag = []
    for l, _ in lines:
        t = l.strip()
        if not LETTERS.search(t):
            tag.append("E")
        else:
            tag.append("T" if len(t) >= 40 and reads_as(t) == lang else "X")
    keep, i = [False] * len(lines), 0
    while i < len(lines):
        if tag[i] != "T":
            i += 1
            continue
        j, last, chars = i, i, 0
        while j < len(lines) and tag[j] != "X":
            if tag[j] == "T":
                last, chars = j, chars + len(lines[j][0])
            j += 1
        if chars >= min_keep:
            keep[i:last + 1] = [True] * (last + 1 - i)
        i = last + 1
    out, i = [], 0
    while i < len(lines):
        j = i
        while j < len(lines) and keep[j] == keep[i]:
            j += 1
        block = "".join(l + sp for l, sp in lines[i:j - 1]) + lines[j - 1][0]
        after = lines[j - 1][1]
        if keep[i]:
            out.append((block, after, True))
        else:
            ps = pieces(block, n, limit)
            out += [(p, sp, False) for p, sp in ps[:-1]] + [(ps[-1][0], after, False)]
        i = j
    return out


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def current_translations(lang):
    """(id, source) -> stored translation, as the export reads them."""
    out = {}
    for f in sorted((OUT_ROOT / lang).glob("*.part*of2.jsonl")):
        for d in read_jsonl(f):
            out[(d["id"], d.get("_source", ""))] = d[f"text_{lang}"]
    return out


def still_capped(lang):
    """Translations that hit the length limit and that no repair has replaced."""
    capped = {(d["id"], d["_source"]) for d in read_jsonl(QC_DIR / "capped.jsonl") if d["lang"] == lang}
    for side in (OUT_ROOT / lang).glob("*.retranslated.fix-loops.jsonl"):
        for d in read_jsonl(side):
            if d.get("finish_reason") != "length":
                capped.discard((d["id"], d["_source"]))
    return capped


def scan(args):
    src, split_of = {}, {}
    for split in ("train", "dev", "test"):
        for d in read_jsonl(IN_DIR / f"{split}.jsonl"):
            k = (d["id"], d.get("_source", ""))
            src[k], split_of[k] = d["text"], split
    lengths = {(d["id"], d["_source"]): (d["latxa"], d["propella"])
               for split in ("train", "dev", "test") for d in read_jsonl(LENGTHS / f"{split}.jsonl")}
    def covered(k):
        """The part of the source the stored translation covers: all of it, or its first part."""
        lx, pr = lengths[k]
        test = split_of[k] == "test"
        cut = (test and lx > FIRST_PASS) or (not test and pr > WINDOW)
        share = (FIRST_PASS / lx if test else WINDOW / pr) if cut else 1.0
        return src[k][:int(len(src[k]) * share)]

    from multiprocessing import Pool
    trs = {lang: current_translations(lang) for lang in ("es", "en")}
    jobs = [(lang, k) for lang in trs for k in trs[lang]]
    with Pool(args.workers) as pool:
        vals = pool.starmap(loop_signals, ((covered(k), trs[lang][k]) for lang, k in jobs), chunksize=2000)
    sigs = dict(zip(jobs, vals))

    rows, stats = [], Counter()
    for lang in ("es", "en"):
        tr, capped = trs[lang], still_capped(lang)
        for k, out in tr.items():
            lx, pr = lengths[k]
            test = split_of[k] == "test"
            s_src = covered(k)
            sig = sigs[(lang, k)]
            why = []
            if k in capped:
                why.append("loop")
            elif is_loop(s_src, out, sig, strict=True):
                why.append("loop_hidden")
            if k not in capped and incomplete(s_src, out):
                why.append("short")
            if test and lx > FIRST_PASS:
                why.append("test_cut_3614")
            if args.long and not test and pr > WINDOW:
                why.append("window_7172")
            for w in why:
                stats[(lang, w)] += 1
                stats[(lang, w, "tokens")] += lx
            if why:
                rows.append({"id": k[0], "_source": k[1], "split": split_of[k], "lang": lang,
                             "reasons": why, "latxa_tokens": lx,
                             **{f: round(v, 3) if isinstance(v, float) else v for f, v in sig.items()}})
    rows.sort(key=lambda r: r["latxa_tokens"])
    out_path = Path(args.out or QC_DIR / ("full_step2.jsonl" if args.long else "full_step1.jsonl"))
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for lang in ("es", "en"):
        docs = [r for r in rows if r["lang"] == lang]
        print(f"{lang}: {len(docs):,} documents to translate in full, "
              f"{sum(r['latxa_tokens'] for r in docs) / 1e6:.1f} M source tokens")
        for w in ("loop", "loop_hidden", "short", "test_cut_3614", "window_7172"):
            if stats[(lang, w)]:
                print(f"   {w:14s} {stats[(lang, w)]:7,} docs  {stats[(lang, w, 'tokens')] / 1e6:7.1f} M tokens")
    print(f"-> {out_path}")


STOP = False


def _on_signal(signum, frame):
    global STOP
    STOP = True
    print(f"\n[signal {signum}] finishing the current batch, then stopping", flush=True)


def translate(args):
    from vllm import LLM, SamplingParams
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    lang_full = LANG_NAME[args.lang]

    todo = [r for r in read_jsonl(args.todo) if r["lang"] == args.lang]
    side = OUT_ROOT / args.lang / f"full.{args.phase}.jsonl"
    done = set()
    if side.exists():
        good = []
        for line in open(side, encoding="utf-8"):
            try:
                d = json.loads(line)
                done.add((d["id"], d["_source"])); good.append(line)
            except json.JSONDecodeError:
                pass
        side.write_text("".join(good), encoding="utf-8")
    todo = [r for r in todo if (r["id"], r["_source"]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    wanted = {(r["id"], r["_source"]) for r in todo}
    text = {}
    for split in sorted({r["split"] for r in todo}):
        for d in read_jsonl(IN_DIR / f"{split}.jsonl"):
            k = (d["id"], d.get("_source", ""))
            if k in wanted:
                text[k] = d["text"]
    total_tok = sum(r["latxa_tokens"] for r in todo)
    print(f"[{lang_full}] phase {args.phase}: {len(todo):,} documents to translate "
          f"({total_tok / 1e6:.1f} M source tokens), {len(done):,} already done", flush=True)
    if not todo:
        return

    llm = LLM(model=args.model, max_model_len=args.max_model_len, tensor_parallel_size=args.tp,
              gpu_memory_utilization=args.gpu_mem_util, kv_cache_dtype=args.kv_cache_dtype,
              enforce_eager=os.environ.get("ENFORCE_EAGER", "1") == "1" and not args.cuda_graphs,
              disable_custom_all_reduce=os.environ.get("DISABLE_CUSTOM_AR", "1") == "1",
              trust_remote_code=True)
    tok = llm.get_tokenizer()
    n = lambda s: len(tok.encode(s, add_special_tokens=False))

    def prompt(t):
        return tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": f"Translate into {lang_full}:\n\n{t}"}],
                                       tokenize=False, add_generation_prompt=True)

    from tqdm import tqdm

    class Lines:
        """tqdm ends each update with a carriage return, and srun passes on whole lines only: an
        update would sit in a buffer until its round is over. Here every update is a line."""
        def write(self, x):
            x = x.strip("\r\n ")
            if x:
                sys.stderr.write(x + "\n")

        def flush(self):
            sys.stderr.flush()

    beat = lambda *a, **k: tqdm(*a, **{**k, "mininterval": 120, "maxinterval": 600, "file": Lines(),
                                       "dynamic_ncols": False, "ncols": 160})

    def prompt_named(t, src_name):
        """The last resort for a piece that comes back untranslated, or in the other target
        language, in every attempt: the same system prompt, the request says what the text is in."""
        return tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": f"Translate the following {src_name} text into {lang_full}. "
                                         f"The translation must be entirely in {lang_full}:\n\n{t}"}],
            tokenize=False, add_generation_prompt=True)

    overhead = n(prompt_named("", "Basque"))

    def gen(prompts, params):
        """llm.generate. The engine checks every request before it runs any, and one it refuses
        (VLLMValidationError, a ValueError) fails them all: then the batch is tried in halves, and
        the refused request alone gets None. Any other error (the engine dying) is raised."""
        try:
            return llm.generate(prompts, params, use_tqdm=beat)
        except ValueError as e:
            if len(prompts) == 1:
                print(f"  the engine refused a request ({str(e)[:160]}): the piece is kept as it is", flush=True)
                return [None]
            h = len(prompts) // 2
            return gen(prompts[:h], params[:h]) + gen(prompts[h:], params[h:])

    def run(units, temp=0.0, rep=1.0, seed=0, named=None):
        """Translate [(key, source)] -> {key: (text, hit_limit)}. Leading and trailing
        whitespace (blank lines between pieces) stays outside the model and is put back.
        named: {key: language name} for the pieces to be asked for with prompt_named."""
        fits = lambda s: n(s) + overhead + 64 <= args.max_model_len
        live = [(k, s) for k, s in units if LETTERS.search(s) and fits(s)]
        res = {k: (s, False) for k, s in units if not (LETTERS.search(s) and fits(s))}
        for k, s in units:
            if LETTERS.search(s) and not fits(s):
                print(f"  a piece of {n(s):,} tokens is too long for the model: kept as it is", flush=True)
        if live:
            params = [SamplingParams(temperature=temp, repetition_penalty=rep, seed=seed,
                                     max_tokens=min(args.max_tokens, 2 * n(s) + 128)) for _, s in live]
            outs = gen([prompt_named(s.strip(), named[k]) if named and k in named else prompt(s.strip())
                        for k, s in live], params)
            for (k, s), o in zip(live, outs):
                if o is None:
                    res[k] = (s, False)
                    continue
                lead, trail = s[:len(s) - len(s.lstrip())], s[len(s.rstrip()):]
                res[k] = (lead + o.outputs[0].text.strip() + trail, o.outputs[0].finish_reason == "length")
        return res

    from wandb_progress import Progress
    prog = Progress(f"full-translation-{args.phase}-{args.lang}", total=len(todo) + len(done),
                    already_done=len(done), job_type="translation-full",
                    config={"model": args.model, "lang": args.lang, "phase": args.phase,
                            "chunk_tokens": args.chunk_tokens, "keep_target": args.keep_target,
                            "cuda_graphs": args.cuda_graphs})
    t0, n_docs, n_tok, totals = time.time(), 0, 0, Counter()
    i = 0
    with open(side, "a", encoding="utf-8") as f:
        while i < len(todo) and not STOP:
            batch, sep, src, final, n_pieces, kept = [], {}, {}, {}, 0, Counter()
            while i < len(todo) and (not batch or n_pieces < args.batch_pieces):
                r = todo[i]; i += 1
                k = (r["id"], r["_source"])
                ps = (lang_pieces(text[k], n, args.chunk_tokens, args.lang) if args.keep_target
                      else [(p, s, False) for p, s in pieces(text[k], n, args.chunk_tokens)])
                for j, (p, s, keep) in enumerate(ps):
                    sep[(k, (j,))] = s
                    if keep:
                        final[(k, (j,))] = p
                        kept[k] += len(p)
                    else:
                        src[(k, (j,))] = p
                        n_pieces += 1
                batch.append((r, len(ps)))
            stats = {(r["id"], r["_source"]): Counter() for r, _ in batch}

            def why_bad(s, out, hit):
                """None if the piece's translation passes, else why not: it ran into its limit,
                repeats itself, is a refusal, left part of the piece out, answered a title with a
                paragraph, or is not in the target language."""
                if hit:
                    return "limit"
                if len(s) > 80 and is_loop(s, out):
                    return "loop"
                if refused(s, out):
                    return "refusal"
                if incomplete(s, out):
                    return "short"
                if too_long(s, out):
                    return "long"
                if wrong_language(args.lang, out):
                    return "language"
                return None

            units, stuck = list(src.items()), []
            while units:
                res = run(units)
                nxt = []
                for key, s in units:
                    out, hit = res[key]
                    why = why_bad(s, out, hit)
                    if why is None:
                        final[key] = out
                        continue
                    totals["failed:" + why] += 1
                    floor = args.min_lang_piece if why == "language" else args.min_piece
                    h = halve(s) if n(s) >= floor else None
                    if h is None:
                        stuck.append((key, s)); continue
                    a, b, between = h
                    doc, path = key
                    stats[doc]["resplit"] += 1
                    for idx, part in ((0, a), (1, b)):
                        child = (doc, path + (idx,))
                        src[child] = part
                        nxt.append((child, part))
                    sep[(doc, path + (0,))] = between
                    sep[(doc, path + (1,))] = sep[key]
                units = nxt
            tries = {key: [] for key, _ in stuck}
            for temp, rep, seed in ((0.3, 1.0, 1), (0.7, 1.0, 2), (0.3, 1.1, 3)):
                if not stuck:
                    break
                res = run(stuck, temp, rep, seed)
                left = []
                for key, s in stuck:
                    out, hit = res[key]
                    why = why_bad(s, out, hit)
                    if why is None:
                        final[key] = out; stats[key[0]]["sampled"] += 1
                        continue
                    if why in ("short", "language"):
                        tries[key].append(out)
                    left.append((key, s)); final[key] = out
                stuck = left
            named = {}
            for key, s in stuck:
                if tries[key] and all(wrong_language(args.lang, o) for o in tries[key]):
                    c = line_langs(s)
                    lang_s = max((l for l in ("eu", OTHER[args.lang]) if c[l]), key=lambda l: c[l], default=reads_as(s))
                    if lang_s in LANG_OF and lang_s != args.lang:
                        named[key] = LANG_OF[lang_s]
            if named:
                res = run([(key, s) for key, s in stuck if key in named], named=named)
                for key, s in stuck:
                    if key in named:
                        out, hit = res[key]
                        why = why_bad(s, out, hit)
                        if why is None:
                            final[key] = out; tries[key] = []; stats[key[0]]["rescued"] += 1
                        elif why == "short" and not wrong_language(args.lang, out):
                            tries[key].append(out)
                stuck = [(key, s) for key, s in stuck if not (key in named and not tries[key])]
            for key, s in stuck:
                if tries[key]:
                    best = max(tries[key], key=lambda o: (not wrong_language(args.lang, o), len(o)))
                    final[key] = best
                    stats[key[0]]["left_language" if wrong_language(args.lang, best) else "short_kept"] += 1
                    continue
                if refused(s, final[key]):
                    final[key] = s
                    stats[key[0]]["kept_source"] += 1; stats[key[0]]["refused"] += 1
                    continue
                cut = trim_tail(final[key])
                if len(cut) > MAX_RATIO * len(s) + 150:
                    final[key] = s; stats[key[0]]["kept_source"] += 1
                else:
                    final[key] = cut; stats[key[0]]["trimmed"] += 1

            def build(doc, path):
                if (doc, path) in final:
                    return final[(doc, path)]
                return build(doc, path + (0,)) + sep[(doc, path + (0,))] + build(doc, path + (1,))

            for r, n_top in batch:
                doc = (r["id"], r["_source"])
                out = "".join(build(doc, (j,)) + (sep[(doc, (j,))] if j < n_top - 1 else "")
                              for j in range(n_top))
                st = stats[doc]
                f.write(json.dumps({"id": r["id"], "_source": r["_source"], "split": r["split"],
                                    f"text_{args.lang}": out, "src_tokens": r["latxa_tokens"],
                                    "pieces": n_top, "resplit": st["resplit"], "sampled": st["sampled"],
                                    "short_kept": st["short_kept"], "trimmed": st["trimmed"],
                                    "kept_source": st["kept_source"], "refused": st["refused"],
                                    "left_language": st["left_language"], "rescued": st["rescued"],
                                    "kept_target_chars": kept[doc]},
                                   ensure_ascii=False) + "\n")
                totals.update(st); n_docs += 1; n_tok += r["latxa_tokens"]
                totals["kept_target_chars"] += kept[doc]; totals["chars"] += len(text[doc])
            f.flush(); os.fsync(f.fileno())
            el = time.time() - t0
            rate = n_tok / max(el, 1e-9) * 3600
            failed = ", ".join(f"{w} {totals['failed:' + w]}" for w in ("limit", "loop", "refusal", "short", "long", "language")
                               if totals["failed:" + w])
            print(f"  {n_docs:,}/{len(todo):,} docs, {n_tok / 1e6:.2f}/{total_tok / 1e6:.1f} M tokens "
                  f"({rate / 1e6:.2f} M tokens/h, ~{(total_tok - n_tok) / max(rate, 1e-9):.1f} h left); "
                  f"pieces re-split {totals['resplit']} (first attempts failed: {failed or 'none'}), "
                  f"sampled {totals['sampled']}, trimmed {totals['trimmed']}, refused and kept as they are "
                  f"{totals['refused']}, left in the wrong language {totals['left_language']} (got right when "
                  f"told the source language: {totals['rescued']}); already in "
                  f"{lang_full} and kept: {totals['kept_target_chars'] / max(totals['chars'], 1):.1%} of the text",
                  flush=True)
            prog.log(len(done) + n_docs, tokens_per_hour=rate, resplit=totals["resplit"],
                     sampled=totals["sampled"], trimmed=totals["trimmed"])
    prog.finish()
    if STOP:
        print(f"stopped cleanly after {n_docs:,} documents; rerun to continue", flush=True)
        sys.exit(3)
    print(f"done: {n_docs:,} documents; {totals['trimmed']} pieces had to be trimmed", flush=True)


def check(args):
    """Re-check a finished phase against its sources: anything still looping fails the job."""
    rows = list(read_jsonl(args.todo))
    wanted = {(r["id"], r["_source"]) for r in rows}
    src = {}
    for split in sorted({r["split"] for r in rows}):
        for d in read_jsonl(IN_DIR / f"{split}.jsonl"):
            k = (d["id"], d.get("_source", ""))
            if k in wanted:
                src[k] = d["text"]
    failed, listed = False, []
    for lang in ("es", "en"):
        side = OUT_ROOT / lang / f"full.{args.phase}.jsonl"
        expected = {(r["id"], r["_source"]) for r in rows if r["lang"] == lang}
        want = len(expected)
        got = {(d["id"], d["_source"]): d for d in read_jsonl(side)} if side.exists() else {}
        missing = expected - got.keys()
        extra = got.keys() - expected
        no_source = expected - src.keys()
        if missing or extra or no_source:
            print(f"{lang}: {len(missing)} missing outputs, {len(extra)} unexpected outputs, "
                  f"{len(no_source)} missing sources")
            failed = True
        got = {k: d for k, d in got.items() if k in expected and k in src}
        found = {"loop": [], "too_long": [], "repetitive": [], "short": [], "language": [], "refusal": []}
        for k, d in got.items():
            out = d[f"text_{lang}"]
            v = verdict(src[k], out)
            if v:
                found[v].append(k)
            if incomplete(src[k], out):
                found["short"].append(k)
            if wrong_language(lang, out):
                found["language"].append(k)
            if refused(src[k], out):
                found["refusal"].append(k)
        for v, ks in found.items():
            listed += [{"lang": lang, "id": k[0], "_source": k[1], "verdict": v} for k in ks]
        print(f"{lang}: {len(got):,} of {want:,} documents translated; still looping: {len(found['loop'])}; "
              f"far too long (comment instead of translation): {len(found['too_long'])}; "
              f"repeating like their source (bilingual pages, lists): {len(found['repetitive'])}; "
              f"far shorter than the source: {len(found['short'])}; with a trimmed piece: "
              f"{sum(d['trimmed'] > 0 for d in got.values())}; with a short piece kept: "
              f"{sum(d.get('short_kept', 0) > 0 for d in got.values())}; with a piece left untranslated: "
              f"{sum(d.get('kept_source', 0) > 0 for d in got.values())} (the model refused it: "
              f"{sum(d.get('refused', 0) > 0 for d in got.values())}); with a piece left in the wrong language: "
              f"{sum(d.get('left_language', 0) > 0 for d in got.values())}; whole documents still with Basque or "
              f"the other language in them: {len(found['language'])}; with a refusal in the text: {len(found['refusal'])}")
        for k in found["loop"][:5]:
            print(f"   still looping: {k[1]}/{k[0]}")
        failed |= bool(found["loop"])
    out_path = QC_DIR / f"full_{args.phase}.check.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in listed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"flagged documents listed in {out_path}")
    sys.exit(1 if failed else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--phase", required=True)
    c.add_argument("--todo", required=True, type=Path)
    s = sub.add_parser("scan")
    s.add_argument("--long", action="store_true", help="also every document cut at the 7,172-token window")
    s.add_argument("--out", default=None)
    s.add_argument("--workers", type=int, default=8)
    t = sub.add_parser("translate")
    t.add_argument("--lang", required=True, choices=["es", "en"])
    t.add_argument("--todo", required=True, type=Path)
    t.add_argument("--phase", required=True)
    t.add_argument("--limit", type=int, default=0, help="first N documents only (smoke test)")
    t.add_argument("--model", default="HiTZ/Latxa-Llama-3.1-70B-Instruct-v2-FP8")
    t.add_argument("--tp", type=int, default=2)
    t.add_argument("--max-model-len", type=int, default=8192)
    t.add_argument("--max-tokens", type=int, default=3072)
    t.add_argument("--chunk-tokens", type=int, default=1500)
    t.add_argument("--min-piece", type=int, default=40, help="do not split pieces below this many tokens")
    t.add_argument("--no-keep-target", dest="keep_target", action="store_false",
                   help="send the stretches already in the target language through the model too")
    t.add_argument("--cuda-graphs", action="store_true", help="do not force eager mode (untested on this node before 2026-12-08)")
    t.add_argument("--min-lang-piece", type=int, default=200,
                   help="do not split a piece below this many tokens only because its translation is not in the target language")
    t.add_argument("--batch-pieces", type=int, default=1024)
    t.add_argument("--gpu-mem-util", type=float, default=0.94)
    t.add_argument("--kv-cache-dtype", default="fp8")
    args = p.parse_args()
    {"scan": scan, "translate": translate, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
