import random
from datasets import load_dataset

ds = load_dataset("virattt/financial-qa-10K", split="train")

# Keep some whole companies out of training, so the test includes new companies
tickers = sorted(set(ds["ticker"]))
random.Random(42).shuffle(tickers)
test_tickers = set(tickers[:max(1, len(tickers) // 10)])

test = ds.filter(lambda r: r["ticker"] in test_tickers)
rest = ds.filter(lambda r: r["ticker"] not in test_tickers)
split = rest.train_test_split(test_size=0.1, seed=42)


def to_chat(r):
    return {"messages": [
        {"role": "user", "content": r["question"]},
        {"role": "assistant", "content": r["answer"]},
    ]}


print("companies:", len(tickers), "held out for test:", sorted(test_tickers))
for name, data in [("train", split["train"]), ("val", split["test"]), ("test", test)]:
    data.map(to_chat, remove_columns=data.column_names).to_json(f"{name}.jsonl")
    print(name, len(data))
