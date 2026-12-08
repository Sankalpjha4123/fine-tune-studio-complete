# Fine-Tune Studio (local)

A local web app for fine-tuning language models, built from the fine-tuning POC. It runs on this
laptop at **http://127.0.0.1:8800** and really trains, evaluates, merges and serves models. With no GPU,
it trains small models (SmolLM2) on the CPU; on a GPU machine the same app uses CUDA and QLoRA.

## Start it

Double-click `run.bat`, or run:

```
cd D:\finetune-poc\studio
..\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8800
```

Then open http://127.0.0.1:8800.

## Run it on the GPU workstation (AI MicroCloud)

1. Find the permanent volume with `df -h` (not `overlay`). On the POC workstation it was `/home/jovyan/work`;
   on the 18 Nov workstation it is the home folder (`/home/<user>`). Unpack the zip in a `work` folder there:
   `mkdir -p ~/work && cd ~/work && python3 -m zipfile -e ~/fine-tune-studio-gpu.zip .`
2. One-time setup: `bash fine-tune-studio/studio/setup_gpu.sh`. Everything it creates (venv, model cache,
   GCC, temp files) goes in that same `work` folder. It reuses a working venv, PyTorch and GCC, otherwise
   installs them (PyTorch from the CUDA 12.6 index), then checks the GPU, a bf16 matmul and a 4-bit layer.
3. Start: `bash fine-tune-studio/studio/start_gpu.sh` (stop: `... start_gpu.sh stop`). The log is `studio.log`.
4. Open `<JupyterLab address>/proxy/8800/` (with the final `/`). All links in the page are relative, so
   the app works behind that proxy (it needs `jupyter-server-proxy` in JupyterLab). Models are cached in
   `<work folder>/hf-cache`.

On a GPU only one heavy task runs at a time (training, evaluation or saving), the chat model is freed
before each one, and Playground / API calls that need a new model wait until the task ends (HTTP 503).

## The flow

The **Fine-tune** menu has four pages: 1 Fine-tune jobs, 2 New fine-tune, 3 Datasets, 4 Playground.
**Model Hub** and **Inference** sit under **Deploy**.

**New fine-tune** is a 6-step wizard. Each step opens only after the one before it is done:

| Step | What happens |
|---|---|
| 1 Select model | Model cards with size, licence, whether it is downloaded and whether it can train on this machine |
| 2 Select dataset | Upload a file in any supported format, or pick a saved dataset. Cleaning and conversion are automatic (see below). Column mapping is asked only when the column names are not recognised |
| 3 Training method | QLoRA / LoRA / full fine-tuning. Each shows whether it fits this model and this hardware, the memory it needs, and the reason when it is not available. The best one is preselected |
| 4 Settings | Filled in automatically from the data size, example length, model size and hardware. Hidden until you press **Show settings**; rarer ones are under **Show advanced settings**. Every setting explains what it is, why it matters and the suggested value with the reason |
| 5 Compute | Detected device (CPU or each GPU), time limit, CPU threads, precision, suggestions and a live estimate of time and memory |
| 6 Review and start | Everything on one page, the estimate and any warnings |

The job page then continues:

| Step | What happens |
|---|---|
| 7 Training | Live step count, epoch, time left, training and validation loss chart, log. **Stop and keep progress** saves what was learned so far; **Force stop** ends at once. Training also stops by itself at the time limit and keeps its progress |
| 8 Evaluation | Starts by itself after training. At least 10 questions (5 seen in training, 5 unseen) go to the original and the fine-tuned model. Shows accuracy, error rate, average F1, numeric accuracy, average % error (MAPE), relative RMSE, answers with no number, validation loss, and every answer side by side. Then: **save**, **try in the Playground**, or **change settings and train again** |
| 9 Save and deploy | Merges the adapter into the base model (PEFT `merge_and_unload`) and saves it to the **Model Hub**, then **Deploy** gives an API key (shown once) for the OpenAI-compatible API |

## Automatic data preparation (`dataprep.py`)

**Formats:** JSONL / NDJSON, JSON, YAML, CSV, TSV (delimiter detected), Excel `.xlsx`, Parquet, Feather / Arrow, XML,
SQLite (the biggest table with 2+ columns), PDF, Word `.docx`, TXT, Markdown, HTML (its biggest table, else its text),
and `.zip` / `.tar` / `.tar.gz` / `.gz` / `.bz2` / `.xz` archives of these (files with the same layout are combined).
Text in UTF-8, UTF-16 (with or without a BOM), UTF-32 or Windows-1252 is detected.

**Nested JSON** (TAT-QA, FinQA, ConvFinQA, SQuAD and similar): the questions are found inside, and the text and tables
next to them become the context (ids, scores and other metadata are left out). When most answers are calculated
from the context rather than copied (e.g. 5829 - 5735 = 94), the "number must be in the context" check is switched off.

**Archive safety:** nothing is written outside the unpack folder, links and hidden files are skipped, and unpacking
stops at 2 GB or 2,000 files (zip bombs). YAML is read with `safe_load`, XML with the standard-library parser, SQLite
read-only. Tests: `python tests/test_formats.py`.

**Data without questions (generated Q&A, `qa_generate.py`):**
- **SEC Financial Statement Data Sets** (the quarterly zip from sec.gov with `sub.txt`, `num.txt`, `pre.txt`) are
  recognised automatically. For one 10-K or 10-Q per company (up to 1,000), the income statement and balance sheet
  become the context, and questions are generated from them: direct lookups, period-over-period changes (calculated,
  marked so the number check keeps them) and "not reported" items. Every answer comes from the data. `num.txt` (about
  0.9 GB) is streamed and the result is saved next to the upload, so it is read once: about 20 s for 2026 Q3
  (7,800 questions from 996 companies; 10 of 10 sampled answers matched the raw SEC values).
- **Any other table without question/answer columns:** the upload offers "Generate questions from the table": each row
  is asked about one of its values (a column that differs between rows), with a block of 8 rows as the context.
- Tables in `.txt` files (tab, `|` or `;` separated) are read as data; big tables are read up to 200,000 rows.
  Tests: `python tests/test_generate.py`.

**Layouts:** question and answer columns with any names (`question`, `query`, `prompt`, `input`, `sawaal`,
`answer`, `response`, `output`, `jawab`, and names that contain them such as `Question Text`), chat
`messages`, multi-turn chats, ShareGPT `conversations`, Alpaca `instruction/input/output`,
`prompt/completion`, nested JSON (`data.query`), and preference data (`chosen` is used).
Context and company / group columns are found too and added to each question.

**Documents:** PDF and Word text is extracted. FAQ-style text (`Q:` / `A:` pairs, or lines ending in `?`
followed by an answer) becomes Q&A rows. Other documents become plain-text pieces of about 1,500
characters, and the model learns from the text directly (continued pre-training). Scanned PDFs (images
only) are not supported yet.

**Cleaning:** fixes broken characters (mojibake), HTML tags and control characters; removes empty and
placeholder rows (`N/A`, `null`, `-`), rows whose answer only repeats the question, and duplicates;
sets aside rows that are too long, rows whose answer has a number missing from its context, and the same
question with different answers (you can review them); masks emails, phone numbers and PAN numbers.
It then writes chat JSONL and splits 80 / 10 / 10 into train, validation and test.

## Files

| File | Job |
|---|---|
| `app.py` | FastAPI server: API, job queue, auto-evaluation, Model Hub, deployments, `/v1` API |
| `dataprep.py` | Reads any supported file, detects the layout, cleans, converts and splits |
| `planner.py` | Detects the hardware, decides which methods fit, suggests settings and estimates time and memory |
| `train_worker.py` | Runs one training job (TRL + PEFT LoRA / QLoRA, or full fine-tuning) in its own process |
| `eval_worker.py` | Grades the original and the fine-tuned model on the same questions |
| `merge_worker.py` | Merges the adapter into the base model and saves it to the Model Hub |
| `common.py` | Paths, model list, scoring (scale-aware numbers: "$12.9 billion" = "12,900 million"), model loading |
| `static/` | The web UI (plain HTML, CSS and JavaScript) |
| `data/` | `datasets/`, `jobs/`, `models/` (the Model Hub), `uploads/`, `deployments.json` |

## Notes

- **Models:** SmolLM2 360M is already in `..\hf-cache`. SmolLM2 135M downloads about 270 MB the first time.
  Qwen 2.5 7B is listed but can be selected only when a GPU is found.
- **On this laptop** (8 CPU threads, 8 GB RAM, no GPU) the planner picks LoRA on the CPU and limits the
  number of training rows so a run fits the time limit (20 minutes by default). Raise the limit in
  Compute and press **Fit settings to this time limit** to use more rows.
- **On a GPU machine** (for example an AI MicroCloud workstation) QLoRA becomes available, the batch size
  is chosen to fit GPU memory, and gradient checkpointing is turned on for large models.
- **Numbers are graded by value:** an answer is right when its key number is within 1% of the correct one.
- **API keys** are shown once and stored only as a SHA-256 hash in `data/deployments.json`.
- The server listens on 127.0.0.1 only, so other computers cannot reach it.
