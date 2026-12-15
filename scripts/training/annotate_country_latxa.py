"""
Annotate ONLY the `country_relevance` field over the 600k train set using a
Latxa instruct model, with a new value added: `basque_country` (document is
from / primarily about the Basque Country).

Label set = 245 ISO countries (from propella's Country enum) + supranational +
none + basque_country. Multi-select, 1-10 values.

Input  : data/annotated/train.jsonl + data/annotated_600k_new/train.jsonl (480k; uses id, _source, text)
Output : $COUNTRY_OUT/train.jsonl
         {id, _source, country_relevance: [...], annotation_meta: {mean_logprob, country_logprob}}

Resume-safe. Smoke test: SAMPLE_LIMIT=N.
"""

import os
import sys
import json
from pathlib import Path

sys.path.insert(0, "/home/mmolina030/scripts/propella_scripts")
from propella import (Country, CountryRelevanceSpecial,
                      ANNOTATOR_SYSTEM_PROMPT, property_descriptions)

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

SPLIT = os.environ.get("SPLIT", "")
DOC_LANG = os.environ.get("DOC_LANG", "eu")
TEXT_FIELD = "text" if DOC_LANG == "eu" else f"text_{DOC_LANG}"
if SPLIT and DOC_LANG != "eu":
    IN_FILES = sorted(Path(f"/home/mmolina030/latxa-en-es-translations/{DOC_LANG}")
                      .glob(f"{SPLIT}.part*.jsonl"))
    if not IN_FILES:
        raise SystemExit(f"no {DOC_LANG} translations for split {SPLIT}")
elif SPLIT:
    IN_FILES = [Path(f"/home/mmolina030/TFM/data/random_600k/{SPLIT}.jsonl")]
else:
    IN_FILES = [
        Path("/home/mmolina030/TFM/data/annotated/train.jsonl"),
        Path("/home/mmolina030/TFM/data/annotated_600k_new/train.jsonl"),
    ]
OUT_DIR  = Path(os.environ.get("COUNTRY_OUT", "/home/mmolina030/TFM/data/annotated_country_latxa"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / (f"{SPLIT or 'train'}" + ("" if DOC_LANG == "eu" else f".{DOC_LANG}") + ".jsonl")

MODEL         = os.environ.get("REGION_MODEL", "HiTZ/Latxa-Qwen3-VL-4B-Instruct")
TP            = int(os.environ.get("TP", "1"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "8192"))
MAX_TOKENS    = 96
BATCH_SIZE    = int(os.environ.get("BATCH_SIZE", "128"))
SAMPLE_LIMIT  = int(os.environ.get("SAMPLE_LIMIT", "0"))

COUNTRIES = [m.value for m in Country]
SPECIAL   = [m.value for m in CountryRelevanceSpecial]
LABELS    = ["basque_country"] + COUNTRIES + SPECIAL

SCHEMA = {
    "type": "object",
    "properties": {
        "country_relevance": {
            "type": "array",
            "items": {"type": "string", "enum": LABELS},
            "minItems": 1, "maxItems": 10,
        }
    },
    "required": ["country_relevance"],
    "additionalProperties": False,
}

_ci = property_descriptions.find("Country Relevance")
_country_desc = property_descriptions[_ci:] if _ci != -1 else ""
if os.environ.get("BC_CLAUSE", "1") != "0":
    _country_desc += '''

**`basque_country`** - Use this value when the document is from, or primarily about, the Basque Country / Euskal Herria: its territories (Araba, Bizkaia, Gipuzkoa, Nafarroa, Lapurdi, Nafarroa Beherea, Zuberoa), its towns, institutions, politics, culture, events, or the Basque-language community. Combine it with the sovereign state where applicable, e.g. ["basque_country", "spain"] or ["basque_country", "france"].'''

SYSTEM = ANNOTATOR_SYSTEM_PROMPT.format(
    json_schema=json.dumps(SCHEMA, indent=2),
    property_descriptions=_country_desc,
)


def build_prompt(tokenizer, text):
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"<start_of_document>\n{text}\n<end_of_document>"},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def first_value_logprob(output_text, logprobs_list):
    if not logprobs_list:
        return None
    char_to_tok, cursor = {}, 0
    for tok_lps in logprobs_list:
        if not tok_lps:
            continue
        lp_obj = next(iter(tok_lps.values()))
        for _ in (lp_obj.decoded_token or ""):
            char_to_tok[cursor] = lp_obj.logprob
            cursor += 1
    b = output_text.find("[")
    if b == -1:
        return None
    vs = b + 1
    while vs < len(output_text) and output_text[vs] in ' \t"':
        vs += 1
    return round(char_to_tok[vs], 4) if vs in char_to_tok else None


def mean_logprob(logprobs_list):
    lps = [next(iter(t.values())).logprob for t in (logprobs_list or []) if t]
    return round(sum(lps) / len(lps), 4) if lps else None


print(f"Label set: {len(LABELS)} values ({len(COUNTRIES)} countries + basque_country + specials)")
print(f"Loading docs from {[str(p) for p in IN_FILES]}")
docs = []
for p in IN_FILES:
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                docs.append({"id": d.get("id", ""), "_source": d.get("_source", ""),
                             "text": d.get(TEXT_FIELD, "")})
print(f"  {len(docs):,} docs")

done = set()
if OUT_PATH.exists():
    good, broken = [], False
    with open(OUT_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                broken = True
                continue
            done.add((d.get("id", ""), d.get("_source", "")))
            good.append(line if line.endswith("\n") else line + "\n")
    if broken:
        OUT_PATH.write_text("".join(good), encoding="utf-8")
        print(f"  repaired truncated tail of {OUT_PATH.name}")
    print(f"  {len(done):,} already done, skipping")

docs = [d for d in docs if (d["id"], d["_source"]) not in done]
if SAMPLE_LIMIT:
    docs = docs[:SAMPLE_LIMIT]
    print(f"  SMOKE TEST: limiting to {len(docs):,} docs")
print(f"  {len(docs):,} to annotate")


guided = StructuredOutputsParams(json=SCHEMA)
params = SamplingParams(structured_outputs=guided, max_tokens=MAX_TOKENS, logprobs=1, temperature=0.0)
llm    = LLM(model=MODEL, max_model_len=MAX_MODEL_LEN, tensor_parallel_size=TP,
             gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.90")),
             enforce_eager=os.environ.get("ENFORCE_EAGER", "0") == "1",
             disable_custom_all_reduce=os.environ.get("DISABLE_CUSTOM_AR", "0") == "1",
             trust_remote_code=True)
tokenizer = llm.get_tokenizer()

_overhead = len(tokenizer.encode(build_prompt(tokenizer, "")))
DOC_BUDGET = MAX_MODEL_LEN - _overhead - MAX_TOKENS - 64
print(f"prompt overhead={_overhead} tokens, doc budget={DOC_BUDGET} tokens")
if DOC_BUDGET < 256:
    raise SystemExit(f"System prompt too large ({_overhead} tok) for MAX_MODEL_LEN={MAX_MODEL_LEN}")


def truncate_doc(text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.decode(ids[:DOC_BUDGET]) if len(ids) > DOC_BUDGET else text


mode = "a" if done else "w"
total, errors, flagged = 0, 0, 0
from wandb_progress import Progress
prog = Progress(f"country-{MODEL.split('/')[-1]}-{SPLIT or 'train'}-{DOC_LANG}", total=len(done) + len(docs),
                already_done=len(done), job_type="basque-country-pass",
                config={"model": MODEL, "split": SPLIT, "doc_lang": DOC_LANG, "batch_size": BATCH_SIZE,
                        "max_model_len": MAX_MODEL_LEN, "out": str(OUT_PATH)})
with open(OUT_PATH, mode, encoding="utf-8") as fout:
    for i in range(0, len(docs), BATCH_SIZE):
        batch = docs[i:i + BATCH_SIZE]
        prompts = [build_prompt(tokenizer, truncate_doc(d["text"])) for d in batch]
        outputs = llm.generate(prompts, params)
        for d, o in zip(batch, outputs):
            try:
                o0 = o.outputs[0]
                parsed = json.loads(o0.text)
                countries = parsed["country_relevance"]
                rec = {
                    "id": d["id"], "_source": d["_source"],
                    "country_relevance": countries,
                    "annotation_meta": {
                        "mean_logprob": mean_logprob(o0.logprobs or []),
                        "country_logprob": first_value_logprob(o0.text, o0.logprobs or []),
                    },
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total += 1
                flagged += "basque_country" in countries
                if SAMPLE_LIMIT:
                    print(f"  [{d['_source']}] -> {countries}")
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"  Error: {e}")
        fout.flush(); os.fsync(fout.fileno())
        prog.log(total, basque_country_share=flagged / max(total, 1), errors=errors)
        if not SAMPLE_LIMIT and (i // BATCH_SIZE + 1) % 50 == 0:
            print(f"  {total:,} annotated, {errors} errors...")

prog.finish()
print(f"\nDone. {total:,} annotated, {errors} errors -> {OUT_PATH}")
