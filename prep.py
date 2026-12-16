from tqdm import tqdm
import torch
import warnings

from datasets import load_dataset, Dataset, DownloadConfig
from tokenizers import ByteLevelBPETokenizer
from tokenizers.implementations import SentencePieceUnigramTokenizer
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    LlamaConfig,
    LlamaForCausalLM,
)
import torch.distributed as dist

from config import Config
from util import *

config = Config()
download_config = DownloadConfig(max_retries=config.MAX_RETRIES)

warnings.filterwarnings(
    "ignore", category=FutureWarning, module="torch.utils.checkpoint"
)
warnings.filterwarnings("ignore", message=".*Flash Attention 2.0.*")


def load_model(tokenizer):
    if dist.is_initialized():
        dist.barrier()

    try:
        model_path = (
            config.INPUT_REPO + f"-{config.INST_SUFFIX}"
            if config.INSTRUCT_FINETUNE_BOOL and config.RESUME
            else config.INPUT_REPO
        )

        model = retry_on_failure(
            lambda: AutoModelForCausalLM.from_pretrained(model_path, use_cache=False)
        )
        model.resize_token_embeddings(len(tokenizer))
    except Exception as e:
        print(f"Failed to load model from {model_path}: {e}")
        raise

    if dist.is_initialized():
        dist.barrier()

    return model


def create_model(tokenizer):
    torch.manual_seed(config.SEED)
    torch.cuda.manual_seed_all(config.SEED)

    hidden_size = config.HIDDEN_SIZE
    num_hidden_layers = config.NUM_HIDDEN_LAYERS
    num_attention_heads = config.NUM_ATTENTION_HEADS
    num_key_value_heads = config.NUM_KEY_VALUE_HEADS
    intermediate_size = config.INTERMEDIATE_SIZE

    actual_head_dim = hidden_size // num_attention_heads

    print(
        f"Creating model targeting ~{config.TARGET_PARAMETERS} params, hidden_size={hidden_size}, "
        f"num_hidden_layers={num_hidden_layers}, num_attention_heads={num_attention_heads}, "
        f"num_key_value_heads={num_key_value_heads}, head_dim={actual_head_dim}, "
        f"intermediate_size={intermediate_size}, tie_word_embeddings={config.TIE_WORD_EMBEDDINGS}"
    )
    model_config = LlamaConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=config.MAX_LENGTH,
        rms_norm_eps=1e-5,
        initializer_range=0.02,
        use_cache=False,
        pad_token_id=getattr(tokenizer, "pad_token_id", 0),
        bos_token_id=getattr(tokenizer, "bos_token_id", 1),
        eos_token_id=getattr(tokenizer, "eos_token_id", 2),
        tie_word_embeddings=config.TIE_WORD_EMBEDDINGS,
    )

    try:
        model = LlamaForCausalLM(model_config)
    except Exception as e:
        print(f"Failed to create model with the derived topology: {e}")
        raise

    try:
        model.resize_token_embeddings(len(tokenizer))
    except Exception:
        pass

    return model


def limit_examples(dataset):
    if config.MAX_EXAMPLES > 0:
        return dataset.take(config.MAX_EXAMPLES)
    return dataset


def load_source(dataset_name, dataset_config):
    # Some datasets (e.g. wikimedia/wikipedia) need a config name such as "20231101.en".
    return limit_examples(
        load_dataset(
            dataset_name,
            dataset_config or None,
            split="train",
            streaming=True,
            download_config=download_config,
        )
    )


def load_data():
    if config.INSTRUCT_FINETUNE_BOOL:
        return load_source(config.INSTRUCT_DATASET, config.INST_DS_CONFIG)
    return load_source(config.INPUT_DATASET, config.INPUT_DS_CONFIG)


def load_full_dataset():
    return load_source(config.INPUT_DATASET, config.INPUT_DS_CONFIG)


def chunk_text(text, max_chars):
    """Split a long document on paragraph boundaries so that no example is truncated.

    Each chunk is at most max_chars characters. Paragraphs longer than the limit
    are split on the last space before the limit.
    """
    if len(text) <= max_chars:
        return [text]

    chunks, current = [], ""
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        while len(paragraph) > max_chars:
            cut = paragraph.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if current:
                chunks.append(current)
                current = ""
            chunks.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()

        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) > max_chars:
            chunks.append(current)
            current = paragraph
        else:
            current = candidate

    if current:
        chunks.append(current)
    return [c for c in chunks if c]


def format_prompts(examples, tokenizer, isinst):
    custom_processor = config.get_custom_processor()

    def process_text(text):
        if not text or len(text.strip()) == 0:
            return None
        try:
            return custom_processor(text, tokenizer, isinst)
        except Exception as e:
            print(f"Custom processor error: {e}")
            return None

    texts = [
        t for t in (process_text(text) for text in examples["text"]) if t is not None
    ]
    return {"text": texts}


def collect_special_tokens():
    """Flatten SPECIAL_TOKENS into a unique, ordered list of token strings."""
    tokens = []
    for value in config.SPECIAL_TOKENS.values():
        for token in value if isinstance(value, list) else [value]:
            if isinstance(token, str) and token and token not in tokens:
                tokens.append(token)
    return tokens


def create_tokenizer(training_corpus):
    special_tokens = collect_special_tokens()

    if config.TOKENIZER_TYPE == "unigram":
        tokenizer = SentencePieceUnigramTokenizer()
        tokenizer.train_from_iterator(
            training_corpus,
            vocab_size=config.VOCAB_SIZE,
            special_tokens=special_tokens,
            unk_token=config.SPECIAL_TOKENS.get("unk_token", "<unk>"),
        )
    else:
        tokenizer = ByteLevelBPETokenizer()
        tokenizer.train_from_iterator(
            training_corpus,
            vocab_size=config.VOCAB_SIZE,
            min_frequency=2,
            special_tokens=special_tokens,
        )

    print(
        f"Trained {config.TOKENIZER_TYPE} tokenizer: vocab_size={config.VOCAB_SIZE}, "
        f"special_tokens={len(special_tokens)}"
    )
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer._tokenizer)


def load_tokenizer():
    def do_load():
        if config.INPUT_TOKENIZER != config.INPUT_REPO and not config.RESUME:
            return AutoTokenizer.from_pretrained(config.INPUT_TOKENIZER)
        return AutoTokenizer.from_pretrained(
            config.INPUT_REPO + f"-{config.INST_SUFFIX}"
            if config.INSTRUCT_FINETUNE_BOOL and config.RESUME
            else config.INPUT_REPO
        )

    return retry_on_failure(do_load)


def get_training_corpus(dataset):
    buffer = []
    for example in dataset:
        text = example["text"]
        if text and len(text.strip()) > 0:
            buffer.append(text)
            if len(buffer) >= 1000:
                yield buffer
                buffer = []
    if buffer:
        yield buffer


def configure_tokenizer(tokenizer):
    # Stored on the tokenizer so the custom processor can read it.
    tokenizer.system_prompt = config.SYSTEM_PROMPT

    if config.INSTRUCT_FINETUNE_BOOL and check_tokenizer_has_instruct_config(tokenizer):
        print("Skipping tokenizer configuration - already configured for instructions")
        return

    special_tokens = config.SPECIAL_TOKENS.copy()

    if (
        not config.INSTRUCT_FINETUNE_BOOL
        and "additional_special_tokens" in special_tokens
    ):
        special_tokens["additional_special_tokens"] = []

    tokenizer.add_special_tokens(special_tokens)

    if config.INSTRUCT_FINETUNE_BOOL:
        additional_tokens = special_tokens.get("additional_special_tokens", [])
        if len(additional_tokens) >= 2:
            tokenizer.user_token_id = tokenizer.convert_tokens_to_ids(
                additional_tokens[0]
            )
            tokenizer.assistant_token_id = tokenizer.convert_tokens_to_ids(
                additional_tokens[1]
            )

        tokenizer.chat_template = config.CHAT_TEMPLATE


def batch_generator(dataset, batch_size):
    current_batch = []
    for example in dataset:
        current_batch.append(example)
        if len(current_batch) >= batch_size:
            yield current_batch
            current_batch = []
    if current_batch:
        yield current_batch


def main(is_inst=config.INSTRUCT_FINETUNE_BOOL):
    print("Getting Tokenizer..")
    if (
        config.INSTRUCT_FINETUNE_BOOL
        or config.RESUME
        or config.INPUT_TOKENIZER != config.INPUT_REPO
    ):
        tokenizer = load_tokenizer()
        print(f"Got Tokenizer with size {len(tokenizer)}.")

        print("Loading Data..")
        dataset = load_data()
        print("Loaded data.")
    else:
        print("Loading full dataset for tokenizer creation..")
        full_dataset = load_full_dataset()
        print("Making Corpus from full dataset..")
        training_corpus = get_training_corpus(full_dataset)
        print("Made Corpus.")
        tokenizer = create_tokenizer(training_corpus)
        print(f"Created Tokenizer with size {len(tokenizer)}.")

        print("Loading Data..")
        dataset = load_data()
        print("Loaded data.")

    print("Configuring Tokenizer..")
    configure_tokenizer(tokenizer)
    print("Tokenizer Configured.")

    # Pre-training documents are split into chunks that fit in MAX_LENGTH, so long
    # articles are used in full instead of being truncated. Instruction examples
    # are kept whole because splitting would break the user/assistant structure.
    max_chars = config.MAX_LENGTH * 3

    print("Processing and saving data in streaming mode..")

    def generate_examples():
        with tqdm(desc="Processing examples", unit=" examples") as pbar:
            for batch in batch_generator(dataset, 100):
                raw = [item["text"] or "" for item in batch]
                if not config.INSTRUCT_FINETUNE_BOOL:
                    raw = [chunk for text in raw for chunk in chunk_text(text, max_chars)]
                texts = format_prompts(
                    {"text": raw},
                    tokenizer,
                    config.INSTRUCT_FINETUNE_BOOL,
                )["text"]
                for text in texts:
                    pbar.update(1)
                    yield {"text": text}

    final_dataset = Dataset.from_generator(generate_examples)

    print("Getting Model..")
    try:
        model = (
            load_model(tokenizer)
            if is_inst or config.RESUME
            else create_model(tokenizer)
        )
        print("Got Model.")
    except Exception as e:
        print(f"Failed to initialize model: {e}")
        raise

    if config.BF16:
        model = model.to(torch.bfloat16)
    elif config.FP16:
        model = model.half()

    print("Saving Prepared Data..")
    final_dataset.save_to_disk("prepared_dataset")
    if len(final_dataset) == 0:
        raise ValueError(
            "No training examples were produced. Check INPUT_DS, INPUT_DS_CONFIG, "
            "and CUSTOM_PROCESSOR."
        )
    tokenizer.save_pretrained("prepared_tokenizer")
    model.save_pretrained("prepared_model")
    print(f"Prepared data saved ({len(final_dataset)} examples).")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Critical error in main: {e}")
        import traceback

        traceback.print_exc()
        if config.IS_SPACE:
            try:
                from util import Space

                Space().stop(e)
            except Exception:
                pass
        raise
