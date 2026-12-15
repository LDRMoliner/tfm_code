#!/usr/bin/env python
"""
Annotate the random_600k corpus with propella, using the corrected confidence
extraction (per-token spans, exp(sum), logprobs=20 so the numbers are
confidence among the legal labels).

Designed to be killed at any moment: every batch is appended and fsynced, and
on restart the documents already done are skipped. Give it --time on the SLURM
side and it will release its GPUs on schedule so a queued job can take them.

    python annotate_600k.py --shard-index 0 --shard-count 2
"""
import argparse, json, math, os, shutil, signal, sys, time
from pathlib import Path

sys.path.insert(0, "/home/mmolina030/scripts/propella_annotator")
from propella import create_messages, get_annotation_response_schema

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

EU_DIR = Path("/home/mmolina030/TFM/data/random_600k")
TR_DIR = Path("/home/mmolina030/latxa-en-es-translations")
OUT_ROOT = Path("/home/mmolina030/TFM/data/random_600k_annotated")
FIELDS = ["content_integrity","content_ratio","content_length","one_sentence_description",
          "content_type","business_sector","technical_content","information_density",
          "content_quality","audience_level","commercial_bias","time_sensitivity",
          "content_safety","educational_value","reasoning_indicators","pii_presence",
          "regional_relevance","country_relevance"]
STOP = False


def _sig(signum, frame):
    global STOP
    STOP = True
    print(f"\n[signal {signum}] finishing this batch then stopping; resubmit to resume", flush=True)


signal.signal(signal.SIGTERM, _sig)
signal.signal(signal.SIGINT, _sig)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", default="train,dev,test")
    p.add_argument("--lang", default="eu", choices=["eu", "es", "en"],
                   help="eu reads the source corpus; es/en read the translations")
    p.add_argument("--model", default="ellamind/propella-1-4b")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--max-tokens", type=int, default=300,
                   help="propella's own default; the longest real annotation is 235 tokens, "
                        "and every token reserved here is taken from the document")
    p.add_argument("--max-retries", type=int, default=3,
                   help="a generation that overruns the ceiling is degenerate, not long; "
                        "retry it before giving up")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--redo", type=Path, default=None,
                   help="JSONL of documents whose text changed since they were annotated. Their "
                        "rows are dropped, after a backup, so this run annotates them again. Rows "
                        "may carry 'split' and 'lang' to say where they apply")
    return p.parse_args()


def read_split(lang, split):
    """Rows for one split. Basque comes from one file, the translations from
    the shard parts they were written in. Returns dicts carrying a 'text' key
    whatever the language."""
    if lang == "eu":
        paths = [EU_DIR / f"{split}.jsonl"]
        field = "text"
    else:
        paths = sorted((TR_DIR / lang).glob(f"{split}.part*.jsonl"))
        field = f"text_{lang}"
        if not paths:
            sys.exit(f"no translated files for {lang}/{split} under {TR_DIR / lang}")
    rows = []
    for path in paths:
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line)
            rows.append({"id": d.get("id", ""), "_source": d.get("_source", ""),
                         "text": d.get(field, "")})
    rows.sort(key=lambda r: (r["_source"], r["id"]))   # parts are interleaved; make the order stable
    return rows


def load_done(path):
    """ids already annotated; repairs a truncated last line from a hard kill"""
    if not path.exists():
        return set()
    done, good, broken = set(), [], False
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                done.add((d.get("id", ""), d.get("_source", "")))
                good.append(line)
            except json.JSONDecodeError:
                broken = True
    if broken:
        print(f"  repaired truncated tail of {path.name}", flush=True)
        path.write_text("".join(good), encoding="utf-8")
    return done


def drop_stale(path, redo, split, lang):
    """Remove the rows of documents being redone, so load_done no longer skips them.

    The backup is named after the redo file and doubles as a marker: when it exists the
    rows were already dropped, and a resubmitted job resumes instead of dropping the
    fresh annotations it wrote before it was killed.
    """
    if redo is None or not path.exists():
        return 0
    backup = path.with_name(f"{path.name}.pre-{redo.stem}")
    if backup.exists():
        print(f"  {backup.name} exists: stale rows already dropped, resuming", flush=True)
        return 0
    want = set()
    for line in open(redo, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("split", split) == split and r.get("lang", lang) == lang:
                want.add((r.get("id", ""), r.get("_source", "")))
    if not want:
        return 0
    kept, dropped = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue                      # a cut tail; load_done would drop it too
            if (d.get("id", ""), d.get("_source", "")) in want:
                dropped += 1
            else:
                kept.append(line if line.endswith("\n") else line + "\n")
    shutil.copy2(path, backup)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(kept), encoding="utf-8")
    os.replace(tmp, path)
    print(f"  dropped {dropped:,} stale rows from {path.name} (backup: {backup.name})", flush=True)
    return dropped


def token_spans(token_ids, logprobs):
    """(char_start, char_end, logprob) per generated token"""
    spans, cursor = [], 0
    for i, tid in enumerate(token_ids):
        pos = logprobs[i] if logprobs and i < len(logprobs) else None
        if not pos or tid not in pos:
            continue
        o = pos[tid]
        piece = o.decoded_token or ""
        spans.append((cursor, cursor + len(piece), o.logprob))
        cursor += len(piece)
    return spans


def field_confidence(text, spans, field, value):
    """P(model wrote this value) = product of its token probabilities"""
    def span(a, b):
        lps = [lp for (s, e, lp) in spans if s < b and e > a]
        return round(math.exp(sum(lps)) * 100, 1) if lps else None

    if isinstance(value, list):
        s0 = text.find("[", text.find(f'"{field}"'))
        e0 = text.find("]", s0)
        per, cur = {}, s0
        for tag in value:
            q = text.find(f'"{tag}"', cur)
            if q == -1:
                continue
            per[str(tag)] = span(q + 1, q + 1 + len(str(tag)))
            cur = q + 1
        vals = [v for v in per.values() if v is not None]
        return {"joint": span(s0, e0 + 1),
                "mean_tag": round(sum(vals) / len(vals), 1) if vals else None,
                "per_tag": per}

    pos = text.find(f'"{field}"')
    i = text.find(":", pos) + 1
    while i < len(text) and text[i] in ' \t"':
        i += 1
    return span(i, text.find('"', i))


def record(row, out, fields):
    """Parse one generation into an output record, or raise."""
    data = json.loads(out.text)
    spans = token_spans(out.token_ids, out.logprobs)
    conf = {f: field_confidence(out.text, spans, f, data[f])
            for f in fields if data.get(f) is not None}
    lps = [lp for _, _, lp in spans]
    return {"annotation": data, "confidence": conf,
            "mean_logprob": round(sum(lps) / len(lps), 4) if lps else None}


def main():
    args = parse_args()
    out_dir = OUT_ROOT / args.lang
    out_dir.mkdir(parents=True, exist_ok=True)

    schema = get_annotation_response_schema(flatten=True)
    def sampling(temp):
        return SamplingParams(structured_outputs=StructuredOutputsParams(json=schema),
                              max_tokens=args.max_tokens, logprobs=args.topk, temperature=temp)
    params = sampling(0.0)
    # first retry stays greedy: batched inference is not bitwise reproducible, so a
    # different batch can already break a degenerate loop. Later attempts add noise.
    RETRY_TEMPS = [0.0, 0.3, 0.7, 1.0]
    llm = LLM(model=args.model, max_model_len=args.max_model_len)
    tok = llm.get_tokenizer()
    reserve = args.max_model_len - args.max_tokens - 720

    def build(text):
        ids = tok.encode(text)
        if len(ids) > reserve:
            text = tok.decode(ids[:reserve])
        return tok.apply_chat_template(create_messages(text), tokenize=False,
                                       add_generation_prompt=True)

    for split in args.splits.split(","):
        if STOP:
            break
        suffix = "" if args.shard_count == 1 else f".part{args.shard_index}of{args.shard_count}"
        out_path = out_dir / f"{split}{suffix}.jsonl"
        rows = read_split(args.lang, split)
        if args.shard_count > 1:
            rows = rows[args.shard_index::args.shard_count]
        drop_stale(out_path, args.redo, split, args.lang)
        done = load_done(out_path)
        todo = [r for r in rows if (r.get("id", ""), r.get("_source", "")) not in done]
        print(f"\n[{split} / {args.lang}] {len(rows):,} docs, {len(done):,} done, "
              f"{len(todo):,} to annotate", flush=True)
        if not todo:
            continue

        n, err, retried, t0 = 0, 0, 0, time.time()
        with open(out_path, "a", encoding="utf-8") as fout:
            for i in range(0, len(todo), args.batch_size):
                batch = todo[i:i + args.batch_size]
                prompts = [build(r.get("text", "")) for r in batch]
                outs = llm.generate(prompts, params)

                done_rows, pending = [], []
                for r, p_, o in zip(batch, prompts, outs):
                    try:
                        done_rows.append((r, record(r, o.outputs[0], FIELDS)))
                    except Exception:
                        pending.append((r, p_))

                # a generation that overran the ceiling is looping, not verbose:
                # retry it rather than discard the document
                for attempt in range(min(args.max_retries, len(RETRY_TEMPS) - 1)):
                    if not pending:
                        break
                    temp = RETRY_TEMPS[attempt + 1]
                    outs2 = llm.generate([p_ for _, p_ in pending], sampling(temp))
                    still = []
                    for (r, p_), o in zip(pending, outs2):
                        try:
                            done_rows.append((r, record(r, o.outputs[0], FIELDS)))
                            retried += 1
                        except Exception:
                            still.append((r, p_))
                    pending = still

                for r, rec in done_rows:
                    rec.update({"id": r.get("id", ""), "_source": r.get("_source", "")})
                    fout.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    n += 1
                for r, _ in pending:
                    err += 1
                    print(f"  unparseable after {args.max_retries} retries: "
                          f"{r.get('_source','')}/{r.get('id','')}", flush=True)
                fout.flush()
                os.fsync(fout.fileno())
                rate = n / max(time.time() - t0, 1) * 3600
                print(f"  {len(done)+n:,}/{len(rows):,}  ({rate:,.0f} docs/h, "
                      f"~{(len(todo)-n)/max(rate,1e-9):.1f} h left, "
                      f"{err} errors, {retried} recovered)", flush=True)
                if STOP:
                    print(f"  stopped cleanly at {len(done)+n:,}", flush=True)
                    return
    print("\ndone", flush=True)


if __name__ == "__main__":
    main()
