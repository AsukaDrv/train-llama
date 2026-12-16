# Train LLaMA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AsukaDrv/train-llama/blob/main/train_llama_colab_demo.ipynb)

A containerized pipeline for training and fine-tuning LLaMA-style models using DeepSpeed and Hugging Face's TRL library.

## Overview

This project provides a streamlined workflow for training LLaMA models with the following features:

- Configurable model architecture and training parameters (the model shape is derived from a target parameter count)
- Support for both pre-training and instruction fine-tuning
- Distributed training using DeepSpeed (ZeRO stage 2)
- Automatic data preprocessing and tokenization
- Optional user-token masking for instruction fine-tuning
- Hugging Face Hub integration for model hosting
- Resumable training with a persisted global step

## Try it in Google Colab

The fastest way to see the pipeline work end to end is the demo notebook:

**[Open `train_llama_colab_demo.ipynb` in Colab](https://colab.research.google.com/github/AsukaDrv/train-llama/blob/main/train_llama_colab_demo.ipynb)**

The demo trains a small (~20M parameter) model on a capped subset of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), then generates a sample story. Select a GPU runtime (`Runtime` → `Change runtime type` → `T4 GPU`) before running it. It does not need a Hugging Face account, because it saves the model locally instead of pushing to the Hub.

## Configuration

The training pipeline is configured through environment variables. See the [config file](./config.py) for the authoritative list and defaults.

### Core training parameters

| Variable | Default | Description |
| --- | --- | --- |
| `EPOCHS` | `3` | Number of training epochs |
| `LEARNING_RATE` | `3e-4` | Peak learning rate (cosine schedule) |
| `WARMUP_STEPS` | `0` | Linear warmup steps before cosine decay |
| `WEIGHT_DECAY` | `1e-2` | AdamW weight decay |
| `BATCH_SIZE` | `4` | Per-device batch size |
| `GRADIENT_ACCUMULATION_STEPS` | `2` | Micro-batches per optimizer step |
| `MAX_LENGTH` | `2048` | Maximum sequence length |
| `PRECISION` | `auto` | `auto`, `bf16`, `fp16`, or `fp32`. `auto` uses bf16 on GPUs that support it (Ampere and newer) and falls back to fp16 otherwise. |
| `MAX_CONSECUTIVE_NAN_STEPS` | `50` | Consecutive non-finite losses tolerated before training aborts. Individual non-finite batches are skipped rather than backpropagated. |

### Model architecture

| Variable | Default | Description |
| --- | --- | --- |
| `TARGET_PARAMETERS` | `2e8` | Target total parameter count. The hidden size, layer count, and feed-forward size are chosen to get as close as possible. |
| `VOCAB_SIZE` | `52000` | Vocabulary size used when training a new tokenizer |
| `TOKENIZER_TYPE` | `bpe` | Algorithm for a new tokenizer: `bpe` (byte-level BPE) or `unigram` (SentencePiece-style) |
| `SPECIAL_TOKENS` | see `config.py` | JSON with `bos_token`, `eos_token`, `unk_token`, `pad_token`, `mask_token`, and an `additional_special_tokens` list. All of them are included in the trained vocabulary. |
| `TIE_WORD_EMBEDDINGS` | `true` | Tie input and output embeddings. This meaningfully reduces parameter count for small models, since the embedding table can be ~40% of parameters at the default settings. |
| `NUM_KEY_VALUE_HEADS` | auto | Overrides the number of key/value heads for grouped-query attention. By default it is derived from the attention head count (roughly 4:1). |

The final output repository name gets a size suffix derived from the computed parameter count, for example `OUTPUT_REPO=myorg/mymodel` becomes `myorg/mymodel-200m`.

### Data and repositories

| Variable | Default | Description |
| --- | --- | --- |
| `INPUT_DS` | `wikimedia/wikipedia` | Dataset used for pre-training. Must have a `text` column. |
| `INPUT_DS_CONFIG` | `20231101.en` for Wikipedia | Config (snapshot) name for datasets that have several, such as `wikimedia/wikipedia`. Set it to another snapshot, e.g. `YYYYMMDD.en`, to change the Wikipedia dump. |
| `INST_DS` | `nroggendorff/elephant` | Dataset used for instruction fine-tuning. Must have a `text` column. |
| `INST_DS_CONFIG` | empty | Config name for `INST_DS`, if the dataset has several |
| `SYSTEM_PROMPT` | empty | System prompt added to every instruction example and to the chat template. See below. |
| `MAX_EXAMPLES` | `0` | Caps the number of examples read from the dataset. `0` means use all of them. Useful for demos and smoke tests. |
| `OUTPUT_REPO` | `nroggendorff/smallama` | Base name of the model repository to push to |
| `INPUT_REPO` | output repo | Model repository to resume from |
| `INPUT_TOK` | input repo | Pre-trained tokenizer to use. When it differs from `INPUT_REPO`, tokenizer creation is skipped. |
| `INST` | `false` | Run instruction fine-tuning instead of pre-training |
| `INST_SUFFIX` | `it` | Suffix appended to the repo name for the instruction-tuned model |
| `RESUME` | `false` | Resume from the latest checkpoint |
| `PUSH_TO_HUB` | `false` | When running outside a Space, push the finished model (and `training_state.json`) to `OUTPUT_REPO` on the Hub. Requires a logged-in session or `HF_TOKEN`. |
| `TEMP_DATA_REPO` | auto | Dataset repo used to store training state when running as a Space. Custom repos are never auto-deleted. |
| `STARTUP_DURATION_TIMEOUT` | `350m` | Space runtime budget, in minutes (`m`) or hours (`h`) |
| `TIMEOUT_BUFFER` | `20` | Minutes reserved before the timeout for the final save and push |

### Custom tokenizer

Pre-training trains a new tokenizer on the dataset. Control it with:

- `VOCAB_SIZE`: the vocabulary size. For a small model (about 25M parameters) on English Wikipedia, `16000` works well. Larger vocabularies spend more of the model's capacity on the embedding table.
- `TOKENIZER_TYPE`: `bpe` or `unigram`.
- `SPECIAL_TOKENS`: your own special tokens. Every token listed here is part of the trained vocabulary.

To reuse a tokenizer you already have, set `INPUT_TOK` to its Hub repo or local folder. Tokenizer training is then skipped.

### Train a vocabulary on its own

`tokenizer_train.py` trains a tokenizer without training a model. It reads either local text files (`TEXT_FILES`, a glob such as `corpus/*.txt`) or the dataset in `INPUT_DS`.

```bash
TEXT_FILES="corpus/*.txt" VOCAB_SIZE=16000 TOKENIZER_TYPE=bpe \
NEW_TOKENS='["<|tool|>"]' TOKENIZER_OUT=my_tokenizer python tokenizer_train.py
```

The output folder can be passed to `prep.py` or `train.py` as `INPUT_TOK`. The script prints the vocabulary size and the compression (characters per token) as a quality check. Set `TOKENIZER_REPO` to push the tokenizer to the Hub.

### Custom system prompt

Set `SYSTEM_PROMPT` to a string. During instruction fine-tuning (`INST=true`), each example is formatted as:

```
<s><|system|>
Your system prompt<|end|>
<|user|>
question<|end|>
<|bot|>
answer</s>
```

The chat template is updated to match, so you can build inference prompts with `tokenizer.apply_chat_template(messages, add_generation_prompt=True)`, where `messages` starts with a `{"role": "system", ...}` entry. The system prompt is not used during pre-training.

### Long documents

During pre-training, each document is split on paragraph boundaries into pieces of at most `MAX_LENGTH * 3` characters. Long Wikipedia articles are used in full instead of being truncated. Instruction examples are not split.

### Custom Dataset Processing

The `CUSTOM_PROCESSOR` environment variable allows you to define custom logic for processing your dataset. This is useful when working with datasets in different formats.

The processor should contain the body of a Python function (without the `def` statement) that:
- Takes three parameters: `text`, `tok`, and `isinst`
- Processes the text according to your format
- Stores the result in a variable named `result`

The processor is compiled once per run and cached.

**Example for simple text wrapping:**
```python
result = tok.bos_token + text.strip() + tok.eos_token
```

**Example for JSON-based datasets:**
```python
import json; data = json.loads(text); result = tok.bos_token + data['content'] + tok.eos_token
```

**Example for custom chat format:**
```python
messages = []; lines = text.split('\n'); [messages.append({'role': 'user' if i % 2 == 0 else 'assistant', 'content': line}) for i, line in enumerate(lines) if line.strip()]; result = tok.apply_chat_template(messages, tokenize=False) if isinst else tok.bos_token + text + tok.eos_token
```

## Requirements

- a Hugging Face account
- a Hugging Face token with write access (`HF_TOKEN`), needed only when pushing to the Hub
- linked payment information with at least ten USD balance (for Spaces)
- a prepaid debit card; reference [this post](https://huggingface.co/posts/nroggendorff/896561565033687) to know how to use it without risk of going bankrupt. (optional)
- an NVIDIA GPU with CUDA 11.8 drivers for local or Docker runs

Dependencies are pinned in the [Dockerfile](./Dockerfile). Use the Docker image for a reproducible environment.

The pinned `datasets` version must be 5.x or newer. Some datasets on the Hub store their schema with the `Json` feature type, which older `datasets` releases reject with `ValueError: Feature type 'Json' not found`. The pin is compatible with `transformers==4.46.0`.

## Usage

### Option 1: Google Colab

Open the [demo notebook](https://colab.research.google.com/github/AsukaDrv/train-llama/blob/main/train_llama_colab_demo.ipynb) and run the cells in order.

### Option 2: Hugging Face Space

Duplicate [nroggendorff/train-llama](https://huggingface.co/spaces/nroggendorff/train-llama) and configure variables and secrets.

[Duplicate Space Hotlink](https://huggingface.co/spaces/nroggendorff/train-llama?duplicate=true)

The first run must use `RESUME=false` and `INST=false`.

### Option 3: Local Docker

```bash
docker build -t train-llama .
docker run --gpus all -e HF_TOKEN=... -e PUSH_TO_HUB=true -e OUTPUT_REPO=your-name/your-model -e INPUT_DS=roneneldan/TinyStories -e MAX_EXAMPLES=20000 train-llama
```

Without `SPACE_ID` set, the pipeline saves the model to `./output`. Set `PUSH_TO_HUB=true` to also upload it to the Hub.

### Logging in to the Hugging Face Hub

Pushing needs a token with write access. In Python:

```python
from huggingface_hub import login

login(token="hf_...")  # create a token at https://huggingface.co/settings/tokens
```

Or set the `HF_TOKEN` environment variable. Never commit a token to the repository. The pipeline checks the credentials before training starts, so a missing token fails immediately instead of after training.

## Pipeline

1. `trainer.sh` checks the environment and GPU count.
2. `prep.py` loads the dataset, creates or loads a tokenizer, formats the examples, and saves the prepared dataset, tokenizer, and model to disk.
3. `train.py` launches DeepSpeed training on the prepared data.
4. On a Space, the model and a small `training_state.json` are pushed to the Hub. On a local run, the model is saved to `./output`.

## License

This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.

## Contributing

Contributions are welcome! Please adhere to [CONTRIBUTING](./CONTRIBUTING.md).

## Notes

- The pipeline uses Git LFS for handling large files.
- Models are automatically pushed to Hugging Face Hub when running as a Space.
- When `INPUT_TOK` is set, tokenizer creation is skipped on the first run, and only the required data is loaded.
- Each run saves a small `training_state.json` alongside the model (recording the global step and whether training fully finished). On the next `RESUME=true` run, this lets the learning-rate schedule continue smoothly instead of re-warming-up from scratch every time the Space restarts.
- The Space variables `RESUME` and `INST` are managed automatically once a run pushes a checkpoint: if a run is stopped early by the timeout, `RESUME` is flipped to `true` so the next restart continues the same phase; once a phase (pretraining or instruction fine-tuning) genuinely finishes all its steps, the pipeline advances on its own (pretraining hands off to instruction fine-tuning with `RESUME` reset to `false`; instruction fine-tuning pauses the Space when done).
- Padding positions are excluded from the loss.
- Pre-training documents are chunked to fit `MAX_LENGTH`, so long articles are not truncated.
