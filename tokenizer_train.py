"""Train a vocabulary (tokenizer) on its own, without training a model.

Text source, first match wins:
  TEXT_FILES     glob of local text files, e.g. "corpus/*.txt" (paragraphs separated by blank lines)
  otherwise      INPUT_DS / INPUT_DS_CONFIG, streamed (MAX_EXAMPLES limits the count)

Settings come from config.py: VOCAB_SIZE, TOKENIZER_TYPE (bpe or unigram),
SPECIAL_TOKENS, and CHAT_TEMPLATE. Extra variables used here:
  TOKENIZER_OUT   output folder                        (default: my_tokenizer)
  NEW_TOKENS      JSON list of tokens to add afterwards, e.g. '["<|tool|>"]'
  TOKENIZER_REPO  optional Hub repo to push to (needs a login or HF_TOKEN)

The output folder can be passed to prep.py / train.py as INPUT_TOK.
"""

import glob
import json
import os

from datasets import load_dataset, DownloadConfig

from config import Config
from prep import create_tokenizer, configure_tokenizer

config = Config()

TEXT_FILES = os.environ.get("TEXT_FILES", "")
OUTPUT_DIR = os.environ.get("TOKENIZER_OUT", "my_tokenizer")
NEW_TOKENS = json.loads(os.environ.get("NEW_TOKENS", "[]"))
TOKENIZER_REPO = os.environ.get("TOKENIZER_REPO", "")


def iter_texts():
    """Yield training documents from the configured source."""
    if TEXT_FILES:
        paths = sorted(glob.glob(TEXT_FILES))
        if not paths:
            raise FileNotFoundError(f"No files match TEXT_FILES={TEXT_FILES!r}")
        print(f"Reading {len(paths)} text file(s)")
        for path in paths:
            with open(path, encoding="utf-8", errors="ignore") as f:
                for paragraph in f.read().split("\n\n"):
                    paragraph = paragraph.strip()
                    if paragraph:
                        yield paragraph
    else:
        print(f"Streaming {config.INPUT_DATASET} {config.INPUT_DS_CONFIG or ''}".rstrip())
        dataset = load_dataset(
            config.INPUT_DATASET,
            config.INPUT_DS_CONFIG or None,
            split="train",
            streaming=True,
            download_config=DownloadConfig(max_retries=config.MAX_RETRIES),
        )
        if config.MAX_EXAMPLES > 0:
            dataset = dataset.take(config.MAX_EXAMPLES)
        for example in dataset:
            text = example["text"]
            if text and text.strip():
                yield text


def batches(texts, size=1000):
    buffer = []
    for text in texts:
        buffer.append(text)
        if len(buffer) >= size:
            yield buffer
            buffer = []
    if buffer:
        yield buffer


def main():
    print(f"Training {config.TOKENIZER_TYPE} vocabulary, vocab_size={config.VOCAB_SIZE}")
    tokenizer = create_tokenizer(batches(iter_texts()))

    if NEW_TOKENS:
        added = tokenizer.add_tokens(NEW_TOKENS)
        print(f"Added {added} new token(s): {NEW_TOKENS}")

    configure_tokenizer(tokenizer)
    tokenizer.chat_template = config.CHAT_TEMPLATE

    # Quality check: characters per token on a sample of documents. Higher is better
    # for a fixed vocabulary, because each token covers more text.
    sample = []
    for text in iter_texts():
        sample.append(text)
        if len(sample) >= 300:
            break
    chars = sum(len(t) for t in sample)
    tokens = sum(len(tokenizer(t)["input_ids"]) for t in sample)
    print(f"Vocabulary size: {len(tokenizer)}")
    if len(tokenizer) < config.VOCAB_SIZE:
        print(f"Note: vocabulary is smaller than VOCAB_SIZE={config.VOCAB_SIZE}. "
              "The corpus does not contain enough distinct words; use more text.")
    print(f"Compression: {chars / max(tokens, 1):.2f} characters per token "
          f"on {len(sample)} sample documents")
    print("Example:", tokenizer.tokenize(sample[0][:80]))

    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved tokenizer to {OUTPUT_DIR}")

    if TOKENIZER_REPO:
        tokenizer.push_to_hub(TOKENIZER_REPO)
        print(f"Pushed tokenizer to https://huggingface.co/{TOKENIZER_REPO}")


if __name__ == "__main__":
    main()
