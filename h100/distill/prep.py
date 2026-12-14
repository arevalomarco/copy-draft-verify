"""Problem list for job dist: training problems (AIME 2012-2023, LiveCodeBench outside every split), plus the
tuning and held-out problems of shared/split.json for evaluation only.

  python prep.py eval-prompts            # once, where experiments/results/R/A/ exists: data/eval_prompts.jsonl
                                         # (an earlier SGLang run's rendered prompts; cluster/ss does not upload
                                         # experiments/, and that run is not in this repository)
  python prep.py problems --out <run>/problems.jsonl   # on the cluster (SGLang env: pyarrow, transformers)
  python prep.py heldout --out <run>/heldout.json      # held-out problems for h100/decoder.py; prints the ids

A LiveCodeBench row is excluded if its question_id is an evaluation id, if it belongs to a contest of any
evaluation problem, or if its statement appears in any evaluation prompt. Every exclusion is written to
<out>.exclusions.json.
"""

import argparse
import csv
import glob
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EVAL_PROMPTS = os.path.join(HERE, "data", "eval_prompts.jsonl")
SPLIT = os.path.join(ROOT, "shared", "split.json")
REPO = "Qwen/Qwen3-4B"
AIME_CSV = ("di-zhang-fdu/AIME_1983_2024", "AIME_Dataset_1983_2024.csv")
AIME_YEARS = range(2012, 2024)
AIME_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
LCB_ARROW = "datasets/livecodebench___code_generation/default/0.0.0/*/code_generation-test-*.arrow"
# lcb_hard-000k is row k of TTS's lcb_hard list (hard rows of livecodebench/code_generation in file order).
LCB_HARD_IDS = ["abc301_f", "abc301_e", "abc302_f", "abc302_e", "abc303_e", "abc304_e", "abc305_d", "abc305_e",
                "abc306_e", "abc307_e"]


def chat(tok, text):
    p = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False,
                                enable_thinking=True)
    return tok.encode(p, add_special_tokens=False)


def tts_code_prompt(question, starter):
    """TTS's lcb_hard user turn (experiments/tts/benchmarks.py:load_lcb_hard of the fork)."""
    return (f"You are given a programming problem.\n\n{question}\n\nStarter code:\n```\n{starter}\n```\n\n"
            "Please reason step by step, then provide your complete solution in a Python code block.")


def mlx_code_prompt(title, question):
    """mlx/data/problems.json's code text: title, statement, one instruction line."""
    return f"{title}\n\n{question}\n\nWrite a complete Python solution to this problem."


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def contest_of(qid):
    return qid.rsplit("_", 1)[0] if "_" in qid else None


def eval_prompts(out):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO)
    split = json.load(open(SPLIT))
    job_a = {r["pid"]: r for r in map(json.loads, open(os.path.join(ROOT, "experiments/results/R/A/prompts.jsonl")))}
    aime24 = {p["id"]: p for p in json.load(open(os.path.join(ROOT, "h100/data/aime30.json")))}
    mlx = {p["id"]: p for p in json.load(open(os.path.join(ROOT, "mlx/data/problems.json")))}
    rows = []
    for sp in ("tuning", "heldout"):
        for kind in ("math", "code"):
            for pid in split[sp][kind]:
                if pid in job_a:
                    ids, text = job_a[pid]["prompt_ids"], job_a[pid]["formatted"]
                else:
                    src = aime24.get(pid) or mlx[pid]
                    ids, text = chat(tok, src["text"]), src["text"]
                qid = LCB_HARD_IDS[int(pid.split("-")[1])] if pid.startswith("lcb_hard-") else (
                    pid[4:] if pid.startswith("lcb-") else None)
                rows.append({"id": pid, "kind": kind, "split": sp, "question_id": qid, "prompt_ids": ids,
                             "text": text})
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} evaluation prompts -> {out}")


def lcb_rows(hf_home):
    import pyarrow as pa

    cols = ["question_id", "question_title", "question_content", "starter_code", "difficulty", "platform",
            "contest_id"]
    files = sorted(glob.glob(os.path.join(hf_home, LCB_ARROW)))
    assert files, f"no LiveCodeBench arrow files under {hf_home}"
    rows = []
    for fn in files:
        with pa.memory_map(fn) as src:
            rows += pa.ipc.open_stream(src).read_all().select(cols).to_pylist()
    return rows


def select_code(rows, evals, rng):
    """LiveCodeBench training rows: drop evaluation ids, their contests, and any statement found in an
    evaluation prompt. Returns (kept rows, exclusion record)."""
    ev_ids = {e["question_id"] for e in evals if e["question_id"]}
    ev_contests = {contest_of(q) for q in ev_ids} - {None}
    ev_text = [norm(e["text"]) for e in evals]
    hard = [r for r in rows if str(r["difficulty"]).lower() == "hard"]
    excl = {"by_id": [], "by_contest": [], "by_text": []}
    kept = []
    for r in rows:
        qid = r["question_id"]
        head = norm(r["question_content"])[:300]
        if qid in ev_ids:
            excl["by_id"].append(qid)
        elif contest_of(qid) in ev_contests or str(r.get("contest_id")) in ev_contests:
            excl["by_contest"].append(qid)
        elif head and any(head in t for t in ev_text):
            excl["by_text"].append(qid)
        else:
            kept.append(r)
    # The lcb_hard ids must be the rows TTS numbered; check the statements against the evaluation prompts.
    by_id = {r["question_id"]: r for r in rows}
    for e in evals:
        if e["id"].startswith("lcb_hard-"):
            r = hard[int(e["id"].split("-")[1])]
            assert r["question_id"] == e["question_id"], (e["id"], r["question_id"])
            assert norm(r["question_content"])[:300] in norm(e["text"]), e["id"]
    excl["eval_ids_in_dataset"] = sorted(q for q in ev_ids if q in by_id)
    excl["eval_ids_not_in_dataset"] = sorted(q for q in ev_ids if q not in by_id)
    excl["contests"] = sorted(ev_contests)
    assert not ({r["question_id"] for r in kept} & ev_ids)
    rng.shuffle(kept)
    return kept, excl


def problems(out, hf_home, n_code, n_math):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO)
    rng = random.Random(0)
    evals = [json.loads(line) for line in open(EVAL_PROMPTS)]
    split = json.load(open(SPLIT))
    held = set(split["heldout"]["math"] + split["heldout"]["code"])
    assert {e["id"] for e in evals if e["split"] == "heldout"} == held
    rows = [{"id": e["id"], "kind": e["kind"], "split": e["split"], "prompt_ids": e["prompt_ids"]} for e in evals]

    csv_path = hf_hub_download(AIME_CSV[0], AIME_CSV[1], repo_type="dataset")
    aime = [r for r in csv.DictReader(open(csv_path)) if int(r["Year"]) in AIME_YEARS]
    ev_text = [norm(e["text"]) for e in evals if e["kind"] == "math"]
    aime = [r for r in aime if not any(norm(r["Question"])[:200] in t for t in ev_text)]
    rng.shuffle(aime)
    # Alternate the AIME 2025 tuning prompts' style (with the instruction line) and h100/data's AIME 2024 style (bare).
    math_rows = [{"id": f"aime-{r['ID']}", "kind": "math", "split": "train", "prompt_ids": chat(
        tok, r["Question"] + (AIME_SUFFIX if i % 2 == 0 else ""))} for i, r in enumerate(aime[:n_math])]

    code, excl = select_code(lcb_rows(hf_home), evals, rng)
    code_rows = []
    for i, r in enumerate(code[:n_code]):  # alternate the two prompt styles the evaluation problems use
        text = (tts_code_prompt(r["question_content"], r["starter_code"] or "") if i % 2 == 0
                else mlx_code_prompt(r["question_title"], r["question_content"]))
        code_rows.append({"id": f"lcbtrain-{r['question_id']}", "kind": "code", "split": "train",
                          "difficulty": r["difficulty"], "prompt_ids": chat(tok, text)})
    # Interleaved so that whatever the time budget finishes is a balanced mix.
    train = []
    for i in range(max(len(math_rows), len(code_rows))):
        train += [r for r in (math_rows[i:i + 1] + code_rows[i:i + 1])]
    assert not ({r["id"] for r in train} & held)
    rows += train
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    excl.update(aime_years=[min(AIME_YEARS), max(AIME_YEARS)], aime_problems=len(math_rows),
                code_problems=len(code_rows), code_eligible=len(code))
    json.dump(excl, open(out + ".exclusions.json", "w"), indent=1)
    print(f"{len(evals)} eval + {len(math_rows)} AIME + {len(code_rows)} LiveCodeBench problems -> {out}; "
          f"excluded {len(excl['by_id'])} by id, {len(excl['by_contest'])} by contest, {len(excl['by_text'])} by text")


def heldout(out):
    """The held-out problems for h100/decoder.py (--problems), math and code alternating in split order: the
    decode stage finishes only a few problems before the time limit, and both tasks must be among them."""
    ev = [{k: e[k] for k in ("id", "kind", "prompt_ids")} for e in map(json.loads, open(EVAL_PROMPTS))
          if e["split"] == "heldout"]
    by = [[r for r in ev if r["kind"] == k] for k in ("math", "code")]
    rows = [r for pair in zip(*by) for r in pair] + by[1][len(by[0]):] + by[0][len(by[1]):]
    with open(out, "w") as f:
        json.dump(rows, f)
    print(",".join(r["id"] for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["eval-prompts", "problems", "heldout"])
    ap.add_argument("--out")
    ap.add_argument("--hf-home", default=os.environ.get("HF_HOME", ""))
    ap.add_argument("--n-code", type=int, default=400)
    ap.add_argument("--n-math", type=int, default=400)
    a = ap.parse_args()
    if a.what == "eval-prompts":
        eval_prompts(a.out or EVAL_PROMPTS)
    elif a.what == "heldout":
        heldout(a.out)
    else:
        problems(a.out, a.hf_home, a.n_code, a.n_math)


if __name__ == "__main__":
    main()
