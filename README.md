# Fine-Tune Studio — complete project

Everything from the fine-tuning work: the **Fine-Tune Studio** (a web app that fine-tunes LLMs from any data file),
the first proof-of-concept training scripts, the guides, and the result reports.

## What is in this repo

| Folder | What it is |
|---|---|
| [`studio/`](studio/) | **Fine-Tune Studio**: web UI + backend. Upload a dataset (any format, or a PDF), make questions from documents, pick a model, method (LoRA / QLoRA / full) and goal, train on a GPU, evaluate base vs fine-tuned, save to a Model Hub and serve an OpenAI-compatible API. See [`studio/README.md`](studio/README.md). |
| [`studio/tests/`](studio/tests/) | Tests: data formats, generated questions, document questions, "every fact" questions (`python tests/test_docfacts.py` from `studio/`). |
| [`studio/experiments/`](studio/experiments/) | Scripts that built the experiment datasets (SEC memory set, pilot sets, RAFT pilot). |
| [`poc/`](poc/) | The first proof-of-concept scripts: prepare data, train (CPU, GPU, QLoRA), merge, evaluate, chat. |
| [`docs/`](docs/) | How the FIFA World Cup 2026 dataset was made, step by step ([`FIFA-Dataset-Steps-Explained.md`](docs/FIFA-Dataset-Steps-Explained.md)). |
| [`docs/guides/`](docs/guides/) | HTML guides: POC plan, POC results, reference guide, step-by-step guide, Studio notes. |
| [`reports/`](reports/) | Result reports (PDF + HTML): **Fine-Tuning Results** (financial Q&A, 7% → 90%) and **World Cup 2026 Results** (10% → 95%). |
| [`reports/source/`](reports/source/) | Scripts and data that build the reports (`python build_fifa_report.py ../FIFA-World-Cup-2026-Report.html`). |
| [`tools/`](tools/) | Small helpers used to move files between a laptop and the GPU workstation. |

## Results so far

| Model | Data | Base model | Fine-tuned |
|---|---|---|---|
| qwen-financial-qa-10k-poc-spl-11301601 | financial-qa-10K, 100 questions | 7% | **90%** |
| pilot-augmented-seen | 10 companies of financial-qa-10K | 3% | **90%** |
| qwen-fifa-world-cup-2026-ever-12071856 | 2026 FIFA World Cup PDF (207 pages), 100 questions | 10% | **95%** |

Base model: **Qwen 2.5 7B Instruct** (released September 2024). The 2026 World Cup was played after that, so the base
model had never seen any of the FIFA facts: everything the fine-tuned model knows about the tournament comes from the
dataset made with the Studio's **Make questions → Every fact**.

## Not in this repo

Datasets, uploaded files, trained adapters, merged models and API keys are created by the Studio in `studio/data/`
and are not committed (too large, and keys must stay private). Base models are downloaded from Hugging Face on first use.

## Quick start

```bash
cd studio
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8800   # or run.bat on Windows, start_gpu.sh on a GPU machine
```
Then open http://127.0.0.1:8800.
