"""
Field-by-field evaluation of a LoRA student on dev.

The student writes its own answer for each of the 500 dev documents (greedy, the same
prompt and truncation it was trained with), and its 17 labels are compared with
propella's (the teacher it imitates) and with the human-reviewed labels.
one_sentence_description is left out: free text, not a label.

By default the answer is decoded freely with transformers. --schema propella decodes it
the way annotate_600k.py labelled the corpus instead (vLLM, propella's JSON schema
enforced, greedy, failures retried at 0.3/0.7/1.0), so a student and propella's own
labels are compared under the same decoding; --schema propella+bc also allows the
basque_country value. A LoRA adapter is merged into its base once, saved as
<adapter>-merged, for vLLM to load.

    python eval_student.py --generate [--shard 0 --nshards 2]   # GPU; resumable
    python eval_student.py --score                               # CPU, any time

Human labels: the reviewer's correction where
there is one, propella's Basque label where the reviewed field was left untouched.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from collections.abc import Hashable
from pathlib import Path

ROOT = Path("/home/mmolina030/TFM")
VALID = ROOT / "data/sft/random_600k-eu-pc8192/valid_00000.jsonl"
DEV = ROOT / "data/random_600k/dev.jsonl"
REVIEWS = ROOT / "data/human_reviews/dev_reviews.jsonl"
REVIEW_DATA = ROOT / "logs/dev_review_data.json"
MULTI = {"content_type", "business_sector", "technical_content",
         "regional_relevance", "country_relevance"}
SKIP = {"one_sentence_description"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--base", default="HiTZ/Latxa-Qwen3-VL-2B-Instruct")
    p.add_argument("--adapter", default=str(ROOT / "models/latxa-qwen3-2b-eu-adapter"),
                   help='the LoRA adapter, or "none" to evaluate the base model untrained')
    p.add_argument("--out", default=str(ROOT / "data/student_eval/latxa-qwen3-2b-eu"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="first N documents only (smoke test)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--prompts", default=None,
                   help="validation_prompts.jsonl from build_sft_masked.py: the exact prompts a "
                        "student trained on that data saw. Default: the first student's prompts")
    p.add_argument("--schema", default="none",
                   choices=["none", "propella", "propella+bc", "propella+bc-nodesc"],
                   help="none: transformers, free greedy decoding. propella: decode the way "
                        "annotate_600k.py labelled the corpus -- vLLM, propella's JSON schema enforced, "
                        "temperature 0, retries at 0.3/0.7/1.0 for answers that fail. propella+bc: the "
                        "same schema plus the basque_country value the flag-trained models learned. "
                        "propella+bc-nodesc: that, without one_sentence_description (for a model "
                        "trained on answers that leave it out)")
    p.add_argument("--gpu-mem-util", type=float, default=0.85, help="vLLM only")
    return p.parse_args()


def parse_answer(text):
    """The JSON object in the student's answer, or None."""
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None


def generate(args):
    if args.prompts:
        rows = [json.loads(l) for l in open(args.prompts, encoding="utf-8") if l.strip()]
    else:
        dev = [json.loads(l) for l in open(DEV, encoding="utf-8") if l.strip()]
        val = [json.loads(l) for l in open(VALID, encoding="utf-8") if l.strip()]
        rows = [{"id": d["id"], "_source": d.get("_source", ""), "prompt": v["prompt"]}
                for d, v in zip(dev, val)]
    todo = [i for i in range(len(rows)) if i % args.nshards == args.shard]
    if args.limit:
        todo = todo[:args.limit]
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"dev.shard{args.shard}of{args.nshards}.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [i for i in todo if rows[i]["id"] not in done]
    print(f"shard {args.shard}/{args.nshards}: {len(todo)} to do, {len(done)} done", flush=True)
    if args.schema != "none":
        return generate_schema(args, rows, todo, out_path)

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel
    dtype = torch.bfloat16
    vision = getattr(AutoConfig.from_pretrained(args.base), "vision_config", None) is not None
    model = (AutoModelForImageTextToText if vision else AutoModelForCausalLM).from_pretrained(
        args.base, dtype=dtype, device_map={"": args.device})
    if args.adapter.lower() == "none":
        model = model.eval()
        proc = AutoProcessor.from_pretrained(args.base)
    else:
        model = PeftModel.from_pretrained(model, args.adapter, torch_device=args.device).merge_and_unload().eval()
        proc = AutoProcessor.from_pretrained(args.adapter)
    tok = getattr(proc, "tokenizer", proc)
    stop = sorted({i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id)
                   if isinstance(i, int) and i >= 0})

    with open(out_path, "a", encoding="utf-8") as fout:
        for n, i in enumerate(todo, 1):
            prompt = proc.apply_chat_template(rows[i]["prompt"], tokenize=False,
                                              add_generation_prompt=True,
                                              enable_thinking=False)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(args.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                                     eos_token_id=stop, pad_token_id=tok.pad_token_id or stop[0])
            new = gen[0, enc["input_ids"].shape[1]:]
            text = tok.decode(new, skip_special_tokens=True).strip()
            fout.write(json.dumps({"id": rows[i]["id"], "_source": rows[i].get("_source", ""),
                                   "raw": text, "n_tokens": int(new.shape[0]),
                                   "annotation": parse_answer(text)}, ensure_ascii=False) + "\n")
            fout.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)


def response_schema(kind):
    """propella's answer schema exactly as annotate_600k.py enforced it; with "propella+bc" the
    country list also accepts basque_country, the value the flag-trained models were taught."""
    sys.path.insert(0, "/home/mmolina030/scripts/annotators")
    import propella
    schema = propella.get_annotation_response_schema(flatten=True)
    if kind.startswith("propella+bc"):
        schema["properties"]["country_relevance"]["items"]["anyOf"].append(
            {"type": "string", "enum": ["basque_country"]})
    if kind.endswith("-nodesc"):
        schema["properties"].pop("one_sentence_description")
        schema["required"] = [f for f in schema["required"] if f != "one_sentence_description"]
        if isinstance(schema.get("example"), dict):
            schema["example"].pop("one_sentence_description", None)
    return schema


def merged_model(args):
    """The adapter folded into its base model and saved once next to the adapter, so that vLLM
    loads it like any checkpoint. The merge is the same one the transformers path does in memory."""
    import fcntl
    import shutil
    out = Path(str(args.adapter).rstrip("/") + "-merged")
    with open(f"{out}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "config.json").exists():
            return out
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor
        from peft import PeftModel
        tmp = out.with_name(out.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        base_dir = Path(snapshot_download(args.base, local_files_only=True))
        for f in base_dir.iterdir():
            if f.suffix in (".json", ".txt") and not f.name.endswith(".index.json") \
                    and not f.name.startswith(("tokenizer", "chat_template", "special_tokens", "vocab",
                                               "merges", "added_tokens")):
                shutil.copy(f, tmp / f.name)
        vision = getattr(AutoConfig.from_pretrained(args.base), "vision_config", None) is not None
        model = (AutoModelForImageTextToText if vision else AutoModelForCausalLM).from_pretrained(
            args.base, dtype=torch.bfloat16, device_map={"": "cpu"})
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        model.save_pretrained(tmp)
        AutoProcessor.from_pretrained(args.adapter).save_pretrained(tmp)
        tmp.rename(out)
        print(f"merged {args.adapter} into {args.base} -> {out}", flush=True)
        return out


def generate_schema(args, rows, todo, out_path):
    """Answers decoded as the corpus was annotated (annotate_600k.py): vLLM with propella's schema
    enforced, greedy, and the failures retried at 0.3, 0.7 and 1.0. The prompt text and its tokens
    are built exactly as in the transformers path."""
    import os
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    untrained = args.adapter.lower() == "none"
    path = args.base if untrained else str(merged_model(args))
    proc = AutoProcessor.from_pretrained(args.base if untrained else args.adapter)
    tok = getattr(proc, "tokenizer", proc)
    prompts = {}
    for i in todo:
        text = proc.apply_chat_template(rows[i]["prompt"], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
        prompts[i] = {"prompt_token_ids": tok(text, add_special_tokens=False)["input_ids"]}
    stop = sorted({i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id)
                   if isinstance(i, int) and i >= 0})
    schema = response_schema(args.schema)
    llm = LLM(model=path, max_model_len=8192 + args.max_new_tokens,
              gpu_memory_utilization=args.gpu_mem_util, seed=0)

    results, pending = {}, list(todo)
    for attempt, temp in enumerate([0.0, 0.3, 0.7, 1.0]):
        if not pending:
            break
        params = SamplingParams(structured_outputs=StructuredOutputsParams(json=schema),
                                max_tokens=args.max_new_tokens, temperature=temp, seed=attempt,
                                stop_token_ids=stop)
        outs = llm.generate([prompts[i] for i in pending], params)
        still = []
        for i, o in zip(pending, outs):
            c = o.outputs[0]
            ann = parse_answer(c.text) if c.finish_reason != "length" else None
            results[i] = (c, ann, attempt)
            if ann is None:
                still.append(i)
        pending = still
        print(f"  attempt {attempt} (temperature {temp}): {len(still)} answers still failing", flush=True)

    with open(out_path, "a", encoding="utf-8") as fout:
        for i in todo:
            c, ann, attempt = results[i]
            fout.write(json.dumps({"id": rows[i]["id"], "_source": rows[i].get("_source", ""),
                                   "raw": c.text.strip(), "n_tokens": len(c.token_ids),
                                   "annotation": ann, "retries": attempt,
                                   "finish_reason": c.finish_reason}, ensure_ascii=False) + "\n")
    print(f"  {len(todo)}/{len(todo)}", flush=True)


def schema_values():
    """Allowed values per field, from the Enums in propella's annotator module."""
    import enum
    sys.path.insert(0, "/home/mmolina030/scripts/annotators")
    import propella
    out = {}
    for name, obj in vars(propella).items():
        if isinstance(obj, type) and issubclass(obj, enum.Enum) and obj is not enum.Enum:
            field = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
            out[field] = {e.value for e in obj}
    if "country" in out:
        out["country_relevance"] = out.pop("country") | out.pop("country_relevance_special", set())
    return out


def norm(f, v):
    if v is None:
        return None
    if f in MULTI:
        return frozenset(x if isinstance(x, Hashable) else json.dumps(x, sort_keys=True)
                         for x in (v if isinstance(v, list) else [v]))
    if isinstance(v, list) and len(v) == 1:
        v = v[0]
    return v if isinstance(v, Hashable) else json.dumps(v, sort_keys=True)


def iou(a, b):
    return 1.0 if not (a | b) else len(a & b) / len(a | b)


def score(args):
    with open(DEV, encoding="utf-8") as dev:
        keys = [(d["id"], d.get("_source", "")) for d in map(json.loads, filter(str.strip, dev))]
    if len({k[0] for k in keys}) != len(keys):
        sys.exit("dev IDs must be unique for the ID-keyed human reviews")
    expected = set(keys)
    observed = set()
    preds = {}
    for f in sorted(Path(args.out).glob("dev.shard*.jsonl")):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                key = (d["id"], d.get("_source", ""))
                if key in observed or key not in expected:
                    sys.exit(f"{f}: duplicate or unexpected dev key {key!r}")
                observed.add(key)
                preds[d["id"]] = d
    if not preds:
        sys.exit(f"no predictions in {args.out}")
    if not args.limit and expected != observed:
        sys.exit(f"incomplete dev evaluation: {len(expected - observed)} documents missing")
    rv = json.load(open(REVIEW_DATA, encoding="utf-8"))
    prop = {d["id"]: d["a"]["eu"] for d in rv["docs"]}
    edits = {}
    for line in open(REVIEWS, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            if d.get("reviewed"):
                edits[d["id"]] = d.get("values", {}) or {}
    fields = [f for f in next(iter(prop.values())) if f not in SKIP]

    bad = [k for k, d in preds.items() if not isinstance(d["annotation"], dict)]
    ok = {k: d["annotation"] for k, d in preds.items() if isinstance(d["annotation"], dict)}
    pairs = {"student vs propella": defaultdict(lambda: [0, 0]),
             "student vs human": defaultdict(lambda: [0, 0]),
             "propella vs human": defaultdict(lambda: [0, 0])}
    ious = {k: defaultdict(list) for k in pairs}
    invalid = defaultdict(int)
    allowed = schema_values()
    for k in preds:
        s = ok.get(k, {})
        h_doc = edits.get(k)
        for f in fields:
            sv, pv = norm(f, s.get(f)), norm(f, prop[k].get(f))
            if sv is not None and f in allowed and not all(x in allowed[f] for x in (sv if f in MULTI else [sv])):
                invalid[f] += 1
            comps = [("student vs propella", sv, pv)]
            if h_doc is not None:
                hv = norm(f, h_doc.get(f, prop[k].get(f)))
                comps += [("student vs human", sv, hv), ("propella vs human", pv, hv)]
            for name, a, b in comps:
                pairs[name][f][0] += a is not None and a == b
                pairs[name][f][1] += 1
                if f in MULTI and a is not None and b is not None:
                    ious[name][f].append(iou(set(a), set(b)))

    lines = [f"predictions: {len(preds)} documents, {len(bad)} answers not valid JSON; "
             f"{len(preds.keys() & edits.keys())} human-reviewed", ""]
    hdr = f"{'field':24s} {'stud=prop':>9s} {'stud=human':>10s} {'prop=human':>10s}"
    lines += [hdr, "-" * len(hdr)]
    for f in fields:
        row = [pairs[n][f] for n in pairs]
        cells = [f"{c / t:9.1%}" if t else " " * 9 for c, t in row]
        lines.append(f"{f:24s} {cells[0]:>9s} {cells[1]:>10s} {cells[2]:>10s}")
    tot = {n: (sum(v[0] for v in pairs[n].values()), sum(v[1] for v in pairs[n].values())) for n in pairs}
    lines += ["-" * len(hdr),
              f"{'OVERALL':24s} " + " ".join(f"{c / t:>9.1%}" if i == 0 else f"{c / t:>10.1%}"
                                             for i, (c, t) in enumerate(tot.values()) if t)]
    lines += ["", "multi-select fields, mean overlap (IoU):"]
    for f in fields:
        if f in MULTI:
            vals = [sum(ious[n][f]) / len(ious[n][f]) if ious[n][f] else float("nan") for n in pairs]
            lines.append(f"  {f:22s} " + "  ".join(f"{n}: {v:.3f}" for n, v in zip(pairs, vals)))
    lines += ["", "student field coverage (present and non-null; IoU above uses available pairs):"]
    for f in fields:
        present = sum(a.get(f) is not None for a in ok.values())
        lines.append(f"  {f}: {present}/{len(preds)}")
    if invalid:
        lines += ["", "labels outside propella's schema: " + ", ".join(f"{f} {n}" for f, n in invalid.items())]
    toks = sorted(d["n_tokens"] for d in preds.values())
    lines += ["", f"answer length: median {toks[len(toks) // 2]} tokens, max {toks[-1]}"
                  f"{' (hit the limit: ' + str(sum(t >= args.max_new_tokens for t in toks)) + ')' if toks[-1] >= args.max_new_tokens else ''}"]
    report = "\n".join(lines)
    print(report)
    (Path(args.out) / "dev_scores.txt").write_text(report + "\n", encoding="utf-8")
    try:
        import os
        import wandb
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "tfm-latxa-annotator"),
                         name=f"eval-{Path(args.out).name}", job_type="evaluation",
                         config={"base": args.base, "adapter": args.adapter, "documents": len(preds),
                                 "not_valid_json": len(bad)})
        run.summary.update({f"overall/{n.replace(' ', '_')}": c / t for n, (c, t) in tot.items() if t})
        table = wandb.Table(columns=["field"] + list(pairs), data=[
            [f] + [pairs[n][f][0] / pairs[n][f][1] if pairs[n][f][1] else None for n in pairs] for f in fields])
        run.log({"agreement_per_field": table})
        run.finish()
        print(f"scores also on wandb: {run.url}")
    except Exception as e:                       # noqa: BLE001 - the report above is what counts
        print(f"wandb not available ({e}); scores only in {args.out}/dev_scores.txt")


def main():
    args = parse_args()
    if args.generate:
        generate(args)
    if args.score:
        score(args)
    if not (args.generate or args.score):
        sys.exit("say --generate and/or --score")


if __name__ == "__main__":
    main()
