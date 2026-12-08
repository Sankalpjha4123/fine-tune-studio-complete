# Adding a new base model to Fine-Tune Studio

This guide adds a new model to the **Select model** page (and the **Model Hub → Base models** tab).
The worked example is **Qwen 2.5 1.5B Instruct**, added on the AI MicroCloud (AIMB) GPU workstation.

## How it works

A model in the Studio has two parts:

| Part | Where it comes from |
|---|---|
| **The card** you see on Select model | One entry in the `MODELS` list in `common.py`. The app draws one card per entry. |
| **The model itself** (its weights) | Downloaded from Hugging Face into the cache folder, once. On AIMB: `~/work/hf-cache`. On the laptop: `D:\finetune-poc\hf-cache`. |

So adding a model = **add one entry to the list** + **download the model** + **restart the Studio**.

---

## Step 1: Pick the model on Hugging Face

Go to <https://huggingface.co> and open the model's page, for example
<https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct>.

Check:

- **Instruct / chat version**: names usually end in `-Instruct`, `-Chat` or `-it`.
- **Size**: on the AIMB GPU (24 GB), models up to about **7–14B** fit with QLoRA. 70B does not.
- **License**: must allow your use. Apache 2.0 and MIT are the simplest.
- **Gated or not**: some models (Llama, Gemma) ask you to accept their terms and log in before downloading.
- **Layer names**: the Studio trains layers named `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
  Llama, Mistral, Qwen and Gemma use these names. A few models (for example Phi-3) use other names and need a code change.

## Step 2: Collect the model's values

| Field in the entry | Example (Qwen 2.5 1.5B) | Where to find it |
|---|---|---|
| `id` | `Qwen/Qwen2.5-1.5B-Instruct` | The end of the model's link on Hugging Face |
| `name` | `Qwen 2.5 1.5B Instruct` | You choose it: the title shown on the card |
| `params`, `params_b` | `1.5B`, `1.54` | Model page: "Model size: 1.54B params" |
| `hidden` | `1536` | **Files and versions → `config.json`** → `hidden_size` |
| `layers` | `28` | `config.json` → `num_hidden_layers` |
| `vocab` | `151936` | `config.json` → `vocab_size` |
| `context` | `32768` | `config.json` → `max_position_embeddings` |
| `download_gb` | `3.1` | **Files and versions**: total size of the files |
| `license` | `Apache 2.0` | Model page: the License tag |
| `gpu_required` | `False` | Your choice: `True` for big models (7B+) that cannot train on a CPU |
| `note` | `Small Qwen: quick to download and train.` | You write it: a short description for the card |

`hidden`, `layers` and `vocab` are used to estimate memory and training time, so copy them exactly.

## Step 3: Add the entry to `common.py`

1. Open JupyterLab: AI MicroCloud portal → **Workstations** → your workstation → **Open**.
2. In the left **Files** panel, open `work` → `fine-tune-studio` → `studio` → **`common.py`**.
3. Press **Ctrl+F** and search for `Qwen2.5-7B`. The Qwen 7B entry ends with this line:

   ```python
        "note": "The POC model. Needs a GPU (QLoRA uses about 6 GB)."},
   ```

4. Click at the end of that line, press **Enter**, and paste the new entry:

   ```python
       {"id": "Qwen/Qwen2.5-1.5B-Instruct", "name": "Qwen 2.5 1.5B Instruct", "params": "1.5B",
        "params_b": 1.54, "hidden": 1536, "layers": 28, "vocab": 151936, "download_gb": 3.1,
        "license": "Apache 2.0", "gpu_required": False, "context": 32768,
        "note": "Small Qwen: quick to download and train."},
   ```

5. The line after the new entry must be `]` (the end of the list). Press **Ctrl+S** to save.

**About the format:** `MODELS` is a Python **list** (`[ … ]`) of **dictionaries** (`{ … }`), one per model.
Each detail is `"key": value`. Text goes in quotes, numbers do not, and yes/no is `True` / `False`
(capital letter, no quotes). Every `{ … }` block ends with `},`.

## Step 4: Check the file

Open a terminal (**File → New → Terminal**) and run:

```bash
cd ~/work/fine-tune-studio/studio && ~/work/.venv/bin/python -c "import common; print([m['name'] for m in common.MODELS])"
```

It should print every model name, ending with `'Qwen 2.5 1.5B Instruct'`.
If it prints `SyntaxError … line N`, look at that line in `common.py`: usually a missing `},`, comma, quote or `]`.

## Step 5: Download the model

Run these one at a time:

```bash
source ~/work/.venv/bin/activate
```

```bash
export HF_HOME=~/work/hf-cache HF_HUB_DISABLE_XET=1
```

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct
```

- It downloads into `~/work/hf-cache`, the folder that survives workstation restarts, so it happens only once.
- `HF_HUB_DISABLE_XET=1` uses a plain HTTPS download (Hugging Face's faster Xet download got stuck on this workstation).
- If it stops moving for a long time, press **Ctrl+C** and run the same command again: it continues where it stopped.
- **Gated models only:** first accept the terms on the model's Hugging Face page, then run `hf auth login`
  and paste **your own** Hugging Face token. Never share the token.

You can also skip this step: the Studio downloads the model by itself the first time you start a training with it
(the Review step warns how many GB it will download). Downloading first is safer on AIMB.

## Step 6: Restart the Studio

Make sure no training is running (Fine-tune jobs: nothing **running** or **queued**), then:

```bash
bash ~/work/fine-tune-studio/studio/start_gpu.sh
```

It should end with **"Fine-Tune Studio is running"**.

## Step 7: Check it in the browser

1. Open the Studio (`<JupyterLab address>/proxy/8800/`) and press **Ctrl+F5**.
2. **New fine-tune → Select model**: the new card shows
   **Qwen 2.5 1.5B Instruct · 1.5B parameters · Apache 2.0 · Downloaded · Trains on this machine**.
3. **Model Hub → Base models**: the new model is listed as **Downloaded** and **Trains here**.

---

## Problems and fixes

| What you see | Cause | Fix |
|---|---|---|
| `SyntaxError … line N` in Step 4 | A typo in the new entry | Check that line: commas, quotes, `},` at the end, `]` after the last entry |
| Step 6 says "did not answer within 60 s" | Usually the same typo, so the app cannot start | Run Step 4 again to find the line, fix it, run Step 6 again |
| The new card does not appear | The browser shows an old copy of the page | Press **Ctrl+F5** |
| Card says "Downloads … GB" instead of "Downloaded" | The download did not finish, or went to another folder | Run Step 5 again with `HF_HOME=~/work/hf-cache` set |
| Card says "Needs a GPU" on AIMB | The Studio does not see the GPU | Run `nvidia-smi` in the terminal and restart the Studio (Step 6) |
| Training fails with a message about target modules | The model uses different layer names | That model needs a code change (ask before using it) |

## On the laptop

The steps are the same, with these differences:

- The file is `D:\finetune-poc\studio\common.py`.
- Models download into `D:\finetune-poc\hf-cache` (or by themselves on the first training).
- Restart the Studio from the app (the `fine-tune-studio` launch configuration) or with `run.bat`.
- The laptop has no GPU: set `"gpu_required": True` only for models that are too big for a CPU (7B+).
