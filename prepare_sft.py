
import json
import random
import hashlib
from pathlib import Path
from collections import Counter

import torch
import tokenizers
from tokenizers import Tokenizer


# ============================================================
# SHLEPA 0.2.0 — SFT DATASET PREPARATION
# ============================================================

ROOT = Path(__file__).resolve().parent

TOKENIZER_FILE = ROOT / "tokenizer.json"
RAW_FILE = ROOT / "data" / "raw" / "instructions" / "all.jsonl"
OUTPUT_DIR = ROOT / "data" / "processed" / "instructions"

SEED = 42
VAL_RATIO = 0.10

BLOCK_SIZE = 128
OVERLAP_TOKENS = 32

MAX_MESSAGE_CHARS_WARNING = 8000
MIN_CONVERSATIONS = 2

DEBUG_FIRST_RECORDS = 3

SPECIAL_TOKENS = {
    "pad": "[PAD]",
    "bos": "[BOS]",
    "eos": "[EOS]",
    "user": "[USER]",
    "assistant": "[ASSISTANT]",
}


# ============================================================
# HELPERS
# ============================================================

def print_section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ============================================================
# DATA VALIDATION
# ============================================================

def normalize_conversation(item, stats):
    if not isinstance(item, dict):
        stats["not_object"] += 1
        return None

    messages = item.get("messages")

    if not isinstance(messages, list):
        stats["missing_messages"] += 1
        return None

    normalized = []

    for message in messages:
        if not isinstance(message, dict):
            stats["invalid_message"] += 1
            return None

        role = message.get("role")
        content = message.get("content")

        if role not in ("user", "assistant"):
            stats["invalid_role"] += 1
            return None

        if not isinstance(content, str):
            stats["invalid_content"] += 1
            return None

        content = content.strip()

        if not content:
            stats["empty_content"] += 1
            return None

        normalized.append({
            "role": role,
            "content": content,
        })

    if len(normalized) < 2:
        stats["too_few_messages"] += 1
        return None

    if normalized[0]["role"] != "user":
        stats["wrong_start_role"] += 1
        return None

    if normalized[-1]["role"] != "assistant":
        stats["wrong_end_role"] += 1
        return None

    for index, message in enumerate(normalized):
        expected = (
            "user" if index % 2 == 0
            else "assistant"
        )

        if message["role"] != expected:
            stats["wrong_order"] += 1
            return None

    category = item.get("category", "general")

    if not isinstance(category, str):
        category = "general"

    stats["valid"] += 1

    return {
        "category": category,
        "messages": normalized,
    }


# ============================================================
# DATA LOADING
# ============================================================

def read_conversations(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Файл датасета не найден: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Указанный путь не является файлом: {path}"
        )

    file_size = path.stat().st_size

    print(f"[INFO] Dataset path: {path}")
    print(f"[INFO] File size: {file_size} bytes")

    if file_size == 0:
        raise ValueError(
            "Файл all.jsonl пустой."
        )

    raw_text = path.read_text(
        encoding="utf-8-sig"
    )

    raw_text = raw_text.strip()

    if not raw_text:
        raise ValueError(
            "Файл содержит только пробелы или пустые строки."
        )

    stats = Counter()
    conversations = []

    # --------------------------------------------------------
    # Detect JSON array or single JSON object
    # --------------------------------------------------------

    parsed_as_document = False

    if raw_text.startswith("[") or raw_text.startswith("{"):
        try:
            document = json.loads(raw_text)

            if isinstance(document, list):
                print(
                    "[INFO] Detected JSON array format."
                )

                for index, item in enumerate(document, start=1):
                    normalized = normalize_conversation(
                        item,
                        stats,
                    )

                    if normalized is not None:
                        conversations.append(normalized)

                    if index <= DEBUG_FIRST_RECORDS:
                        print(
                            f"[DEBUG] Document record {index}: "
                            f"{type(item).__name__}"
                        )

                parsed_as_document = True

            elif isinstance(document, dict):
                if "messages" in document:
                    print(
                        "[INFO] Detected single JSON object."
                    )

                    normalized = normalize_conversation(
                        document,
                        stats,
                    )

                    if normalized is not None:
                        conversations.append(normalized)

                    parsed_as_document = True

        except json.JSONDecodeError:
            pass

    # --------------------------------------------------------
    # JSONL format
    # --------------------------------------------------------

    if not parsed_as_document:
        print("[INFO] Reading JSONL format.")

        for line_number, line in enumerate(
            raw_text.splitlines(),
            start=1,
        ):
            if not line.strip():
                stats["empty_lines"] += 1
                continue

            try:
                item = json.loads(line)

            except json.JSONDecodeError as error:
                stats["json_errors"] += 1

                if stats["json_errors"] <= 10:
                    print(
                        f"[WARNING] JSON error "
                        f"at line {line_number}: {error}"
                    )

                continue

            if line_number <= DEBUG_FIRST_RECORDS:
                print(
                    f"\n[DEBUG] Record {line_number}"
                )

                print(
                    f"[DEBUG] Object type: "
                    f"{type(item).__name__}"
                )

                if isinstance(item, dict):
                    print(
                        f"[DEBUG] Keys: "
                        f"{list(item.keys())}"
                    )

                    print(
                        f"[DEBUG] Messages type: "
                        f"{type(item.get('messages')).__name__}"
                    )

            normalized = normalize_conversation(
                item,
                stats,
            )

            if normalized is not None:
                conversations.append(normalized)

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    print_section("DATA LOADING REPORT")

    print(
        f"[INFO] Valid conversations: "
        f"{len(conversations)}"
    )

    print(
        f"[INFO] Empty lines: "
        f"{stats['empty_lines']}"
    )

    print(
        f"[INFO] JSON errors: "
        f"{stats['json_errors']}"
    )

    print("\nRejected records:")

    rejection_keys = [
        "not_object",
        "missing_messages",
        "invalid_message",
        "invalid_role",
        "invalid_content",
        "empty_content",
        "too_few_messages",
        "wrong_start_role",
        "wrong_end_role",
        "wrong_order",
    ]

    rejected_total = 0

    for key in rejection_keys:
        count = stats[key]
        rejected_total += count

        if count:
            print(f"  {key}: {count}")

    print(
        f"\n[INFO] Total rejected: {rejected_total}"
    )

    if not conversations:
        print("\n[ERROR] No valid conversations found.")

        print(
            "[HINT] Check the first DEBUG records and "
            "the rejection report above."
        )

        raise ValueError(
            "Не удалось загрузить ни одного диалога. "
            "Смотри диагностику выше."
        )

    return conversations


# ============================================================
# DEDUPLICATION
# ============================================================

def conversation_hash(conversation):
    serialized = json.dumps(
        conversation,
        ensure_ascii=False,
        sort_keys=True,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def deduplicate_conversations(conversations):
    seen = set()
    unique = []
    duplicates = 0

    for conversation in conversations:
        digest = conversation_hash(conversation)

        if digest in seen:
            duplicates += 1
            continue

        seen.add(digest)
        unique.append(conversation)

    return unique, duplicates


# ============================================================
# STATISTICS
# ============================================================

def collect_statistics(conversations):
    categories = Counter()

    total_messages = 0
    total_characters = 0
    long_messages = 0

    user_messages = 0
    assistant_messages = 0

    for conversation in conversations:
        categories[conversation["category"]] += 1

        for message in conversation["messages"]:
            total_messages += 1

            total_characters += len(
                message["content"]
            )

            if len(message["content"]) > MAX_MESSAGE_CHARS_WARNING:
                long_messages += 1

            if message["role"] == "user":
                user_messages += 1
            else:
                assistant_messages += 1

    return {
        "conversations": len(conversations),
        "messages": total_messages,
        "user_messages": user_messages,
        "assistant_messages": assistant_messages,
        "characters": total_characters,
        "long_messages": long_messages,
        "categories": dict(categories),
    }


# ============================================================
# TOKENIZER
# ============================================================

def load_tokenizer():
    if not TOKENIZER_FILE.exists():
        raise FileNotFoundError(
            f"Tokenizer не найден: {TOKENIZER_FILE}"
        )

    print(
        f"[INFO] Tokenizers version: "
        f"{getattr(tokenizers, '__version__', 'unknown')}"
    )

    tokenizer_config = Tokenizer.from_file(
        str(TOKENIZER_FILE)
    )

    # Tokenizers 1.0.0
    tokenizer = tokenizer_config.compile()

    vocab = tokenizer.get_vocab()

    special_ids = {
        name: vocab.get(token)
        for name, token in SPECIAL_TOKENS.items()
    }

    missing = [
        name
        for name, token_id in special_ids.items()
        if token_id is None
    ]

    if missing:
        raise ValueError(
            f"Отсутствуют специальные токены: {missing}"
        )

    if len(set(special_ids.values())) != len(special_ids):
        raise ValueError(
            "Некоторые специальные токены имеют одинаковые ID."
        )

    print(
        f"[OK] Vocabulary size: "
        f"{tokenizer.get_vocab_size()}"
    )

    print("[OK] Special tokens:")

    for name, token_id in special_ids.items():
        print(f"  {name}: {token_id}")

    return tokenizer, special_ids


# ============================================================
# CONVERSATION ENCODING
# ============================================================

def encode_conversation(
    conversation,
    tokenizer,
    special_ids,
):
    input_ids = []
    targets = []

    input_ids.append(special_ids["bos"])
    targets.append(-100)

    for message in conversation["messages"]:

        if message["role"] == "user":
            marker = special_ids["user"]
            supervised = False
        else:
            marker = special_ids["assistant"]
            supervised = True

        input_ids.append(marker)

        targets.append(
            marker if supervised else -100
        )

        encoded = tokenizer.encode(
            message["content"]
        ).ids

        for token_id in encoded:
            input_ids.append(token_id)

            targets.append(
                token_id if supervised else -100
            )

        eos = special_ids["eos"]

        input_ids.append(eos)

        targets.append(
            eos if supervised else -100
        )

    return input_ids, targets


# ============================================================
# WINDOWING
# ============================================================

def make_windows(
    input_ids,
    targets,
    block_size,
    overlap_tokens,
    pad_token_id,
):
    if block_size <= 0:
        raise ValueError(
            "BLOCK_SIZE должен быть больше нуля."
        )

    if not 0 <= overlap_tokens < block_size:
        raise ValueError(
            "OVERLAP_TOKENS должен быть от 0 "
            "до BLOCK_SIZE - 1."
        )

    stride = block_size - overlap_tokens

    windows = []
    seen_targets = set()

    for start in range(0, len(input_ids), stride):
        end = min(
            start + block_size,
            len(input_ids),
        )

        window_ids = input_ids[start:end]
        window_targets = targets[start:end]

        if len(window_ids) < 2:
            break

        masked_targets = []

        for local_index, target in enumerate(
            window_targets
        ):
            global_index = start + local_index

            if target == -100:
                masked_targets.append(-100)

            elif global_index in seen_targets:
                masked_targets.append(-100)

            else:
                masked_targets.append(target)
                seen_targets.add(global_index)

        if all(
            target == -100
            for target in masked_targets
        ):
            if end == len(input_ids):
                break

            continue

        padding = block_size - len(window_ids)

        window_ids = (
            window_ids
            + [pad_token_id] * padding
        )

        masked_targets = (
            masked_targets
            + [-100] * padding
        )

        windows.append({
            "input_ids": window_ids,
            "targets": masked_targets,
        })

        if end == len(input_ids):
            break

    return windows


# ============================================================
# DATASET PROCESSING
# ============================================================

def process_conversations(
    conversations,
    tokenizer,
    special_ids,
):
    all_windows = []

    for index, conversation in enumerate(
        conversations
    ):
        input_ids, targets = encode_conversation(
            conversation,
            tokenizer,
            special_ids,
        )

        windows = make_windows(
            input_ids,
            targets,
            BLOCK_SIZE,
            OVERLAP_TOKENS,
            special_ids["pad"],
        )

        all_windows.extend(windows)

        if (index + 1) % 100 == 0:
            print(
                f"[PROCESSING] "
                f"{index + 1}/{len(conversations)}"
            )

    return all_windows


# ============================================================
# TENSOR CONVERSION
# ============================================================

def windows_to_tensors(windows):
    if not windows:
        raise ValueError(
            "Не удалось создать ни одного обучающего окна."
        )

    input_ids = torch.tensor(
        [window["input_ids"] for window in windows],
        dtype=torch.long,
    )

    targets = torch.tensor(
        [window["targets"] for window in windows],
        dtype=torch.long,
    )

    if input_ids.shape != targets.shape:
        raise ValueError(
            "Размеры input_ids и targets не совпадают."
        )

    supervised_tokens = int(
        (targets != -100).sum().item()
    )

    if supervised_tokens == 0:
        raise ValueError(
            "В датасете отсутствуют supervised tokens."
        )

    return {
        "input_ids": input_ids,
        "targets": targets,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print_section(
        "SHLEPA 0.2.0 — SFT DATASET PREPARATION"
    )

    random.seed(SEED)
    torch.manual_seed(SEED)

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    print_section("TOKENIZER")

    tokenizer, special_ids = load_tokenizer()

    print("[OK] Tokenizer loaded.")

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print_section("LOADING DATASET")

    conversations = read_conversations(
        RAW_FILE
    )

    original_count = len(conversations)

    print(
        f"\n[INFO] Loaded conversations: "
        f"{original_count}"
    )

    # --------------------------------------------------------
    # Deduplication
    # --------------------------------------------------------

    print_section("DEDUPLICATION")

    conversations, duplicate_count = (
        deduplicate_conversations(
            conversations
        )
    )

    print(
        f"[INFO] Duplicates removed: "
        f"{duplicate_count}"
    )

    print(
        f"[INFO] Unique conversations: "
        f"{len(conversations)}"
    )

    if len(conversations) < MIN_CONVERSATIONS:
        raise ValueError(
            "После удаления повторов осталось слишком "
            "мало диалогов."
        )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    stats = collect_statistics(
        conversations
    )

    # --------------------------------------------------------
    # Train / validation split
    # --------------------------------------------------------

    print_section("DATASET SPLIT")

    random.Random(SEED).shuffle(
        conversations
    )

    val_count = max(
        1,
        int(round(
            len(conversations) * VAL_RATIO
        )),
    )

    if val_count >= len(conversations):
        val_count = len(conversations) - 1

    val_conversations = conversations[:val_count]
    train_conversations = conversations[val_count:]

    print(
        f"[INFO] Train conversations: "
        f"{len(train_conversations)}"
    )

    print(
        f"[INFO] Validation conversations: "
        f"{len(val_conversations)}"
    )

    # --------------------------------------------------------
    # Process train
    # --------------------------------------------------------

    print_section("TRAIN PROCESSING")

    train_windows = process_conversations(
        train_conversations,
        tokenizer,
        special_ids,
    )

    print(
        f"[INFO] Train windows: "
        f"{len(train_windows)}"
    )

    # --------------------------------------------------------
    # Process validation
    # --------------------------------------------------------

    print_section("VALIDATION PROCESSING")

    val_windows = process_conversations(
        val_conversations,
        tokenizer,
        special_ids,
    )

    print(
        f"[INFO] Validation windows: "
        f"{len(val_windows)}"
    )

    # --------------------------------------------------------
    # Tensor conversion
    # --------------------------------------------------------

    print_section("TENSOR CONVERSION")

    train_data = windows_to_tensors(
        train_windows
    )

    val_data = windows_to_tensors(
        val_windows
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    print_section("SAVING DATASET")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_path = OUTPUT_DIR / "train.pt"
    val_path = OUTPUT_DIR / "val.pt"
    metadata_path = OUTPUT_DIR / "metadata.json"

    torch.save(
        train_data,
        train_path,
    )

    torch.save(
        val_data,
        val_path,
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {
        "version": "0.2.0",
        "tokenizers_version": getattr(
            tokenizers,
            "__version__",
            "unknown",
        ),
        "seed": SEED,
        "block_size": BLOCK_SIZE,
        "overlap_tokens": OVERLAP_TOKENS,

        "original_conversations": original_count,
        "duplicates_removed": duplicate_count,

        "train_conversations": len(
            train_conversations
        ),

        "val_conversations": len(
            val_conversations
        ),

        "train_windows": len(train_windows),
        "val_windows": len(val_windows),

        "train_supervised_tokens": int(
            (train_data["targets"] != -100)
            .sum()
            .item()
        ),

        "val_supervised_tokens": int(
            (val_data["targets"] != -100)
            .sum()
            .item()
        ),

        "special_token_ids": special_ids,
        "statistics": stats,
    }

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print_section(
        "DATASET PREPARATION COMPLETE"
    )

    print(
        f"Original conversations: "
        f"{original_count}"
    )

    print(
        f"Duplicates removed: "
        f"{duplicate_count}"
    )

    print(
        f"Unique conversations: "
        f"{len(conversations)}"
    )

    print(
        f"Train conversations: "
        f"{len(train_conversations)}"
    )

    print(
        f"Validation conversations: "
        f"{len(val_conversations)}"
    )

    print(
        f"Train windows: "
        f"{len(train_windows)}"
    )

    print(
        f"Validation windows: "
        f"{len(val_windows)}"
    )

    print(
        f"Train supervised tokens: "
        f"{metadata['train_supervised_tokens']}"
    )

    print(
        f"Validation supervised tokens: "
        f"{metadata['val_supervised_tokens']}"
    )

    print(
        f"Messages: {stats['messages']}"
    )

    print(
        f"User messages: {stats['user_messages']}"
    )

    print(
        f"Assistant messages: "
        f"{stats['assistant_messages']}"
    )

    print(
        f"Characters: {stats['characters']}"
    )

    print(
        f"Long messages: {stats['long_messages']}"
    )

    print("\nCategories:")

    for category, count in sorted(
        stats["categories"].items()
    ):
        print(
            f"  {category}: {count}"
        )

    print("\nSaved files:")

    print(f"  {train_path}")
    print(f"  {val_path}")
    print(f"  {metadata_path}")

    print("\n[OK] Dataset preparation finished!")
    print("SHLEPA 0.2.0 DATASET IS READY!")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\n[FATAL ERROR]")
        print(f"{type(error).__name__}: {error}")
        raise
