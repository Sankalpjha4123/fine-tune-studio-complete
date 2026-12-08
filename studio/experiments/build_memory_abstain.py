"""Experiment dataset (18 Nov): better memory for known facts + "I don't know" for unknown ones (no RAG).

train = the POC's 5,760 training rows (the known facts)
      + numeric questions from the POC validation set, answered "I don't have reliable figures ..."
        (the model never trained on these facts, so the honest answer is that it does not know)
val   = 150 other validation rows with their real answers (for the validation loss)
test  = the POC test set (6 companies never seen in training), unchanged

Writes a Studio dataset folder: data/datasets/<id>/{train,val,test}.jsonl + meta.json, and prints the id.
Run from the studio folder: python experiments/build_memory_abstain.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

ABSTAIN = "I don't have reliable figures for that, so I won't guess."


def main():
    src = {s: common.read_jsonl(common.SAMPLE_DIR / f"{s}.jsonl") for s in ("train", "val", "test")}
    val = list(src["val"])
    random.Random(42).shuffle(val)
    keep_val, rest = val[:150], val[150:]
    # the same generic question can appear for several companies: never teach "I don't know" for a question
    # that also has a real answer in the training data, or that is asked in the test set
    asked = {r["messages"][0]["content"].strip().lower() for r in src["train"] + src["test"]}
    abstain = []
    for r in rest:
        q, gold = r["messages"][0]["content"], r["messages"][-1]["content"]
        if q.strip().lower() in asked:
            continue
        if common.main_number(gold) is not None:  # a numeric fact the model has never seen
            abstain.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ABSTAIN}]})
    train = src["train"] + abstain
    random.Random(42).shuffle(train)

    ds_id = common.new_id("ds")
    d = common.DATASETS / ds_id
    d.mkdir(parents=True)
    for name, rows in (("train", train), ("val", keep_val), ("test", src["test"])):
        common.write_jsonl(d / f"{name}.jsonl", rows)
    lengths = sorted(sum(len(m["content"]) for m in r["messages"]) for r in train)
    meta = {"id": ds_id, "name": "financial-qa-10K: memory + I-don't-know (experiment)", "source": "experiment",
            "kind": "qa", "structure": "chat", "structure_label": "Chat format (messages)",
            "counts": {"train": len(train), "val": len(keep_val), "test": len(src["test"])},
            "stats": {"rows_in": len(train) + len(keep_val) + len(src["test"]), "kept": len(train) + len(keep_val) + len(src["test"]),
                      "known_facts": len(src["train"]), "abstain_examples": len(abstain)},
            "avg_chars": round(sum(lengths) / len(lengths)), "p95_chars": lengths[int(len(lengths) * 0.95)],
            "has_context": False, "has_group": False, "created_at": __import__("time").time(),
            "note": f"{len(src['train'])} known facts + {len(abstain)} 'I don't know' answers for numeric facts it never saw"}
    common.write_json(d / "meta.json", meta)
    print(f"DATASET {ds_id}: train {len(train)} ({len(src['train'])} known + {len(abstain)} I-don't-know), "
          f"val {len(keep_val)}, test {len(src['test'])}")


if __name__ == "__main__":
    main()
