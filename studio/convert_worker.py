"""Turns a document dataset (plain-text passages, e.g. from a PDF) into a question-answer dataset.

Usage: python convert_worker.py <source_dataset_dir> <new_dataset_id> <writer_model> <questions_per_passage>

The writer model reads each passage and writes question-answer pairs about its facts (augment.write_doc_questions;
answers with a number that is not in the passage are dropped). With questions_per_passage 0 ("every fact") the whole
document is read in order instead (docfacts.write_every_fact): match boxes read directly, the rest part by part with
its article and match, then a gap check; the sentences still without a question go to uncovered.jsonl. The pairs, with their passage as the context, then go
through the Studio's normal cleaning (dataprep.prepare): duplicates and contradicting answers removed, split into
train / validation / test. The result is a new Q&A dataset next to the document one; the document dataset is kept.
Progress and the outcome are written to <source_dataset_dir>/questions.json, which the Datasets page shows.
"""
import gc
import shutil
import sys
import time
import traceback
from pathlib import Path

import augment
import common
import dataprep
import docfacts
import planner


def main(src_dir: Path, new_id: str, model_id: str, per_passage: int):
    meta = common.read_json(src_dir / "meta.json")
    state_path = src_dir / "questions.json"
    state = common.read_json(state_path, {}) or {}
    state.update(status="running", new_id=new_id, model=model_id, per_passage=per_passage, error=None)

    def save():
        common.write_json(state_path, state)

    part_rows = {part: [r for r in common.read_jsonl(src_dir / f"{part}.jsonl") if r.get("text")]
                 if (src_dir / f"{part}.jsonl").exists() else [] for part in ("train", "val", "test")}
    # in the document's own order (the dataset keeps its passages shuffled), so a match or section that runs over
    # two passages is read as one
    passages = docfacts.ordered(part_rows["val"], part_rows["train"], part_rows["test"])
    every_fact = per_passage == 0
    state.update(stage="loading", done=0, total=len(passages), unit="parts" if every_fact else "passages")
    save()
    print(f"[studio] writing {'a question for every fact in' if every_fact else f'{per_passage} questions for each of'} "
          f"{len(passages)} passages with {model_id}", flush=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(model_id)
    kwargs = {"dtype": common.gpu_dtype() if cuda else torch.float32}
    if cuda:
        kwargs["device_map"] = {"": 0}
        params_b = planner.model_spec(model_id)["params_b"]
        if params_b * 2 + 3 > torch.cuda.mem_get_info()[0] / 1e9:  # 16-bit does not fit: write with the 4-bit model
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=kwargs["dtype"],
                bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()

    def on_progress(done, total, eta):
        state.update(stage="writing", done=done, total=total, eta_sec=round(eta))
        save()

    state.update(stage="writing")
    save()
    batch = (8 if planner.model_spec(model_id)["params_b"] >= 3 else 16) if cuda else 2
    uncovered = []
    if every_fact:
        rows, stats, uncovered = docfacts.write_every_fact(model, tok, passages, src_dir / "facts_raw.jsonl",
                                                           on_progress, batch=batch, doc_name=meta.get("name", ""))
    else:
        rows, stats = augment.write_doc_questions(model, tok, passages, per_passage, src_dir / "questions_raw.jsonl",
                                                  on_progress, batch=batch, doc_name=meta.get("name", ""))
    del model
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    if every_fact:
        print(f"[studio] {stats['questions_written']} questions kept: {stats['from_match_boxes']} read from "
              f"{stats['matches']} match boxes, {stats['from_parts']} written for {stats['parts']} parts, "
              f"{stats['from_gap_check']} from the gap check ({stats['gap_prompts']} prompts); "
              f"{stats['dropped']} dropped by the checks, {stats['unreadable']} replies unreadable. Coverage: "
              f"{stats['covered']} of {stats['fact_sentences']} fact sentences have a question "
              f"({stats['coverage_pct']}%; {stats['covered_before_gap_check']} before the gap check)", flush=True)
    else:
        print(f"[studio] {stats['questions_written']} questions kept ({stats.get('from_result_lines', 0)} read from "
              f"result lines), {stats['dropped']} dropped by the checks, {stats['unreadable']} replies unreadable, "
              f"{stats['passages_skipped']} passages skipped (references, links), {stats.get('parts')} parts asked",
              flush=True)
    if not rows:
        raise ValueError("No usable questions were written. A larger writer model (on a GPU) usually helps.")

    state.update(stage="cleaning")
    save()
    gen_file = src_dir / "questions_generated.jsonl"
    common.write_jsonl(gen_file, rows)
    out = common.DATASETS / new_id
    fields, report = dataprep.prepare(gen_file, out, {"question": "question", "answer": "answer", "context": "context"})
    fields.update(structure="generated")
    report.update({f"doc_{k}": v for k, v in stats.items()})
    new_meta = dict(fields, id=new_id, created_at=time.time(),
                    name=f"{meta.get('name', 'Document')} ({'every fact' if every_fact else 'questions'})",
                    source=f"Questions written from {meta.get('name', 'a document')}",
                    structure_label="Questions written from a document", stats=report,
                    from_dataset=meta.get("id"), writer_model=model_id, pages=meta.get("pages"),
                    note=((f"Every match box of '{meta.get('name', '')}' was read directly (score, scorers, stadium, "
                           f"attendance, referee and other officials, managers, captains, Man of the Match), each "
                           f"question naming its match; {model_id} wrote a question for every fact of the other text, "
                           f"part by part with its article and match, and again for sentences no question covered; "
                           if every_fact else
                           f"{model_id} wrote about {per_passage} questions per passage of '{meta.get('name', '')}'; ")
                          + "each answer uses only its passage: answers with a number, score or name not in the "
                            "passage were dropped."))
    common.write_json(out / "meta.json", new_meta)
    if every_fact:  # the fact sentences that still have no question, to look at
        common.write_jsonl(out / "uncovered.jsonl", uncovered)
        state["uncovered_sample"] = uncovered[:40]
    state.update(status="completed", stage="done", finished_at=time.time(), counts=fields["counts"],
                 stats=dict(stats, kept=report.get("kept")))
    save()
    print(f"[studio] DONE: dataset {new_id} with {fields['counts']}", flush=True)


if __name__ == "__main__":
    src, new_id, model_id, n = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
    try:
        main(src, new_id, model_id, n)
    except Exception as exc:
        traceback.print_exc()
        st = common.read_json(src / "questions.json", {}) or {}
        st.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=time.time())
        common.write_json(src / "questions.json", st)
        if (common.DATASETS / new_id).exists() and not (common.DATASETS / new_id / "meta.json").exists():
            shutil.rmtree(common.DATASETS / new_id, ignore_errors=True)
        sys.exit(1)
