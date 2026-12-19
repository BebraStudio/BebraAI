
import json
import math
import random
import hashlib
from pathlib import Path
from collections import Counter

import torch
from tokenizers import Tokenizer

from ai_v2.model import ShlepaAI, ShlepaConfig


# ============================================================
# SHLEPA 0.2.0 — DIRECT SFT TRAINING
# ============================================================

ROOT = Path(__file__).resolve().parent

TOKENIZER_FILE = ROOT / "tokenizer.json"
RAW_FILE = ROOT / "data" / "raw" / "instructions" / "all.jsonl"

CHECKPOINT_DIR = ROOT / "checkpoints"

BASE_CHECKPOINT = CHECKPOINT_DIR / "shlepa_pretrain_v2_best.pt"
BEST_CHECKPOINT = CHECKPOINT_DIR / "shlepa_sft_v1_best.pt"
LAST_CHECKPOINT = CHECKPOINT_DIR / "shlepa_sft_v1_last.pt"

# ------------------------------------------------------------
# TRAINING SETTINGS
# ------------------------------------------------------------

RESUME_FROM_LAST = False

# Старые checkpoint без tokenizer_sha256 нельзя проверить автоматически.
# Менять на True можно только после ручного подтверждения, что tokenizer.json
# побайтно совпадает с файлом, использованным при исходном обучении.
ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH = False

# Новый запуск с нуля не должен молча затирать существующие SFT-веса.
# Если нужно продолжить обучение, включи RESUME_FROM_LAST.
USE_AMP = True

BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4

MAX_STEPS = 2000

EVAL_INTERVAL = 100
SAVE_INTERVAL = 100
EVAL_ITERS = 20

LEARNING_RATE = 2e-5
MIN_LR_RATIO = 0.1
WARMUP_RATIO = 0.05

WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

SEED = 123

VAL_RATIO = 0.10

BLOCK_SIZE = 128
OVERLAP_TOKENS = 32

MIN_CONVERSATIONS = 2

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
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def model_config_dict(config):
    return {
        "vocab_size": config.vocab_size,
        "block_size": config.block_size,
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "n_embd": config.n_embd,
        "dropout": config.dropout,
    }


def tokenizer_fingerprint():
    if not TOKENIZER_FILE.is_file():
        raise FileNotFoundError(f"Tokenizer не найден: {TOKENIZER_FILE}")
    return hashlib.sha256(TOKENIZER_FILE.read_bytes()).hexdigest()


# ============================================================
# LOAD TOKENIZER
# ============================================================

def load_tokenizer():
    if not TOKENIZER_FILE.is_file():
        raise FileNotFoundError(
            f"Tokenizer не найден: {TOKENIZER_FILE}"
        )

    print("[INFO] Loading tokenizer...")

    tokenizer_config = Tokenizer.from_file(
        str(TOKENIZER_FILE)
    )

    # Tokenizers 1.0.0:
    # Tokenizer.from_file() возвращает конфигурацию.
    tokenizer = tokenizer_config.compile()

    vocab = tokenizer.get_vocab()

    special_ids = {}

    for name, token in SPECIAL_TOKENS.items():
        token_id = vocab.get(token)

        if token_id is None:
            raise ValueError(
                f"Не найден специальный токен: {token}"
            )

        special_ids[name] = token_id

    if len(set(special_ids.values())) != len(special_ids):
        raise ValueError(
            "ID специальных токенов должны быть уникальными."
        )

    print(
        f"[OK] Vocabulary: {tokenizer.get_vocab_size():,}"
    )

    for name, token_id in special_ids.items():
        print(f"  {name}: {token_id}")

    return tokenizer, special_ids


# ============================================================
# LOAD RAW JSONL
# ============================================================

def validate_conversation(item):
    if not isinstance(item, dict):
        return None

    messages = item.get("messages")

    if not isinstance(messages, list):
        return None

    if len(messages) < 2:
        return None

    normalized = []

    for message in messages:
        if not isinstance(message, dict):
            return None

        role = message.get("role")
        content = message.get("content")

        if role not in ("user", "assistant"):
            return None

        if not isinstance(content, str):
            return None

        content = content.strip()

        if not content:
            return None

        normalized.append({
            "role": role,
            "content": content,
        })

    if normalized[0]["role"] != "user":
        return None

    if normalized[-1]["role"] != "assistant":
        return None

    for index, message in enumerate(normalized):
        expected = (
            "user" if index % 2 == 0
            else "assistant"
        )

        if message["role"] != expected:
            return None

    category = item.get("category", "general")

    if not isinstance(category, str):
        category = "general"

    return {
        "category": category,
        "messages": normalized,
    }


def conversation_hash(conversation):
    serialized = json.dumps(
        conversation,
        ensure_ascii=False,
        sort_keys=True,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def load_conversations():
    if not RAW_FILE.is_file():
        raise FileNotFoundError(
            f"Датасет не найден: {RAW_FILE}"
        )

    print(f"[INFO] Dataset: {RAW_FILE}")

    raw_text = RAW_FILE.read_text(
        encoding="utf-8-sig"
    )

    if not raw_text.strip():
        raise ValueError("all.jsonl пуст.")

    conversations = []
    stats = Counter()
    seen = set()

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
                    f"[WARNING] JSON ошибка "
                    f"строка {line_number}: {error}"
                )

            continue

        conversation = validate_conversation(item)

        if conversation is None:
            stats["invalid"] += 1
            continue

        digest = conversation_hash(conversation)

        if digest in seen:
            stats["duplicates"] += 1
            continue

        seen.add(digest)

        conversations.append(conversation)
        stats["valid"] += 1

    print_section("DATASET REPORT")

    print(f"Valid conversations: {stats['valid']:,}")
    print(f"Invalid records: {stats['invalid']:,}")
    print(f"Duplicates: {stats['duplicates']:,}")
    print(f"JSON errors: {stats['json_errors']:,}")
    print(f"Empty lines: {stats['empty_lines']:,}")

    if len(conversations) < MIN_CONVERSATIONS:
        raise ValueError(
            "Слишком мало корректных диалогов. "
            "Проверь отчёт выше."
        )

    return conversations


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

def split_conversations(conversations):
    shuffled = list(conversations)

    random.Random(SEED).shuffle(shuffled)

    val_count = max(
        1,
        int(round(len(shuffled) * VAL_RATIO)),
    )

    if val_count >= len(shuffled):
        val_count = len(shuffled) - 1

    val = shuffled[:val_count]
    train = shuffled[val_count:]

    return train, val


# ============================================================
# ENCODE CONVERSATION
# ============================================================

def encode_conversation(
    conversation,
    tokenizer,
    special_ids,
):
    """
    Создаёт последовательность токенов.

    Важно:
    loss_mask относится к конкретному токену.
    User-токены не участвуют в loss.
    Assistant-токены участвуют в loss.
    """

    input_ids = [special_ids["bos"]]
    loss_mask = [False]

    for message in conversation["messages"]:

        if message["role"] == "user":
            marker = special_ids["user"]
            supervised = False

        else:
            marker = special_ids["assistant"]
            supervised = True

        # Role marker
        input_ids.append(marker)
        loss_mask.append(supervised)

        # Message content
        encoded = tokenizer.encode(
            message["content"]
        ).ids

        for token_id in encoded:
            input_ids.append(token_id)
            loss_mask.append(supervised)

        # End of message
        input_ids.append(special_ids["eos"])
        loss_mask.append(supervised)

    return input_ids, loss_mask


# ============================================================
# CREATE NEXT-TOKEN TRAINING PAIRS
# ============================================================

def create_windows(
    conversation,
    tokenizer,
    special_ids,
    block_size,
    overlap_tokens,
):
    input_ids, loss_mask = encode_conversation(
        conversation,
        tokenizer,
        special_ids,
    )

    if len(input_ids) < 2:
        return []

    # Модель получает предыдущие токены,
    # а targets содержат следующие токены.
    x_all = input_ids[:-1]
    y_all = input_ids[1:]

    # Маска должна соответствовать целевым токенам.
    y_mask = loss_mask[1:]

    stride = block_size - overlap_tokens

    windows = []
    supervised_positions = set()

    for start in range(0, len(x_all), stride):
        end = min(
            start + block_size,
            len(x_all),
        )

        x = x_all[start:end]
        y = y_all[start:end]
        mask = y_mask[start:end]

        targets = []

        for local_index, (token_id, supervised) in enumerate(
            zip(y, mask)
        ):
            global_position = start + local_index

            if not supervised:
                targets.append(-100)

            elif global_position in supervised_positions:
                targets.append(-100)

            else:
                targets.append(token_id)
                supervised_positions.add(global_position)

        # Окно без assistant-токенов не нужно.
        if all(token == -100 for token in targets):
            if end == len(x_all):
                break

            continue

        padding = block_size - len(x)

        x = x + [special_ids["pad"]] * padding
        targets = targets + [-100] * padding

        windows.append({
            "x": x,
            "y": targets,
        })

        if end == len(x_all):
            break

    return windows


# ============================================================
# BUILD DATASET
# ============================================================

def build_dataset(
    conversations,
    tokenizer,
    special_ids,
    name,
):
    all_windows = []

    print_section(f"BUILDING {name.upper()} DATASET")

    for index, conversation in enumerate(conversations):
        windows = create_windows(
            conversation,
            tokenizer,
            special_ids,
            BLOCK_SIZE,
            OVERLAP_TOKENS,
        )

        all_windows.extend(windows)

        if (index + 1) % 100 == 0:
            print(
                f"[{name.upper()}] "
                f"{index + 1:,}/{len(conversations):,}"
            )

    if not all_windows:
        raise ValueError(
            f"{name}: не удалось создать обучающие окна."
        )

    x_data = torch.tensor(
        [window["x"] for window in all_windows],
        dtype=torch.long,
    )

    y_data = torch.tensor(
        [window["y"] for window in all_windows],
        dtype=torch.long,
    )

    supervised = int(
        (y_data != -100).sum().item()
    )

    if supervised == 0:
        raise ValueError(
            f"{name}: отсутствуют assistant targets."
        )

    print(f"[OK] Windows: {len(all_windows):,}")
    print(f"[OK] Supervised tokens: {supervised:,}")

    return x_data.contiguous(), y_data.contiguous()


# ============================================================
# BATCHES
# ============================================================

def get_batch(x_data, y_data, batch_size, device):
    indices = torch.randint(
        0,
        x_data.shape[0],
        (batch_size,),
    )

    x = x_data[indices].to(device)
    y = y_data[indices].to(device)

    return x, y


# ============================================================
# SCHEDULER
# ============================================================

def make_scheduler(optimizer):
    warmup_steps = max(
        1,
        int(MAX_STEPS * WARMUP_RATIO),
    )

    decay_steps = max(
        1,
        MAX_STEPS - warmup_steps,
    )

    def lr_lambda(step):
        if step < warmup_steps:
            return max(
                0.01,
                (step + 1) / warmup_steps,
            )

        progress = min(
            1.0,
            max(
                0.0,
                (step - warmup_steps) / decay_steps,
            ),
        )

        cosine = 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

        return MIN_LR_RATIO + (
            1.0 - MIN_LR_RATIO
        ) * cosine

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )


# ============================================================
# AMP
# ============================================================

def autocast_context(device, enabled):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=enabled,
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    train_data,
    val_data,
    device,
    amp_enabled,
):
    was_training = model.training
    model.eval()

    results = {}

    try:
        for name, (x_data, y_data) in (
            ("train", train_data),
            ("val", val_data),
        ):
            losses = []

            generator = torch.Generator(
                device="cpu"
            ).manual_seed(
                SEED + (
                    1 if name == "train" else 2
                )
            )

            for _ in range(EVAL_ITERS):
                indices = torch.randint(
                    0,
                    x_data.shape[0],
                    (BATCH_SIZE,),
                    generator=generator,
                )

                x = x_data[indices].to(device)
                y = y_data[indices].to(device)

                with autocast_context(
                    device,
                    amp_enabled,
                ):
                    _, loss = model(x, y)

                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Некорректная {name} loss."
                    )

                losses.append(loss.item())

            results[name] = sum(losses) / len(losses)

    finally:
        model.train(was_training)

    return results


# ============================================================
# CHECKPOINTS
# ============================================================

def atomic_save(payload, path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        payload,
        temporary,
    )

    temporary.replace(path)


def save_checkpoint(
    path,
    step,
    model,
    optimizer,
    scheduler,
    scaler,
    config,
    best_val,
):
    payload = {
        "format_version": 2,
        "stage": "sft",
        "step": step,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "config": model_config_dict(config),

        "best_val_loss": best_val,

        "base_checkpoint": str(BASE_CHECKPOINT),

        "tokenizer": str(TOKENIZER_FILE),
        "tokenizer_sha256": tokenizer_fingerprint(),

        "torch_rng_state": torch.get_rng_state(),

        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }

    atomic_save(payload, path)


def load_resume(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    config,
    device,
):
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint не найден: {path}"
        )

    ckpt = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    if ckpt.get("stage") != "sft":
        raise ValueError(
            "Checkpoint не является SFT checkpoint."
        )

    if ckpt.get("config") != model_config_dict(config):
        raise ValueError(
            "Конфигурация checkpoint не совпадает с моделью."
        )

    saved_tokenizer_hash = ckpt.get("tokenizer_sha256")
    current_tokenizer_hash = tokenizer_fingerprint()
    if saved_tokenizer_hash and saved_tokenizer_hash != current_tokenizer_hash:
        raise ValueError(
            "Tokenizer SHA-256 не совпадает с SFT checkpoint. "
            "Нельзя продолжать обучение с другим словарём."
        )
    if not saved_tokenizer_hash:
        if not ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH:
            raise RuntimeError(
                "В SFT checkpoint для продолжения нет tokenizer_sha256. "
                "Сначала вручную проверь tokenizer.json; только после "
                "этого можно установить "
                "ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH=True."
            )
        print(
            "[WARNING] Разрешён legacy SFT checkpoint без tokenizer_sha256. "
            "Совместимость словаря подтверждена вручную."
        )

    model.load_state_dict(
        ckpt["model_state_dict"],
        strict=True,
    )

    optimizer.load_state_dict(
        ckpt["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        ckpt["scheduler_state_dict"]
    )

    if ckpt.get("scaler_state_dict"):
        scaler.load_state_dict(
            ckpt["scaler_state_dict"]
        )

    if ckpt.get("torch_rng_state") is not None:
        torch.set_rng_state(
            ckpt["torch_rng_state"].cpu()
        )

    if (
        device.type == "cuda"
        and ckpt.get("cuda_rng_state_all") is not None
    ):
        torch.cuda.set_rng_state_all([
            state.cpu()
            for state in ckpt["cuda_rng_state_all"]
        ])

    return (
        int(ckpt["step"]),
        float(ckpt["best_val_loss"]),
    )


# ============================================================
# MAIN
# ============================================================

def main():
    print_section(
        "SHLEPA 0.2.0 — DIRECT SUPERVISED FINE-TUNING"
    )

    random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    amp_enabled = (
        USE_AMP
        and device.type == "cuda"
    )

    print(f"[INFO] Device: {device}")
    print(f"[INFO] AMP: {amp_enabled}")

    # --------------------------------------------------------
    # Check required files
    # --------------------------------------------------------

    for path in (
        TOKENIZER_FILE,
        RAW_FILE,
        BASE_CHECKPOINT,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Не найден обязательный файл: {path}"
            )

    # Не начинаем новый SFT поверх существующих результатов.
    # Иначе стартовая оценка на шаге 0 перезапишет best/last.
    if not RESUME_FROM_LAST:
        existing = [
            path for path in (BEST_CHECKPOINT, LAST_CHECKPOINT)
            if path.exists()
        ]
        if existing:
            names = ", ".join(path.name for path in existing)
            raise FileExistsError(
                "Найдены существующие SFT checkpoint-файлы: "
                f"{names}. Они не будут перезаписаны. "
                "Для продолжения включи RESUME_FROM_LAST=True "
                "или сначала вручную сохрани старые файлы в другое место."
            )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    print_section("TOKENIZER")

    tokenizer, special_ids = load_tokenizer()

    vocab_size = tokenizer.get_vocab_size()

    # --------------------------------------------------------
    # Model configuration
    # --------------------------------------------------------

    config = ShlepaConfig(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
    )

    print_section("MODEL")

    print(f"Vocabulary: {config.vocab_size:,}")
    print(f"Block size: {config.block_size}")
    print(f"Layers: {config.n_layer}")
    print(f"Heads: {config.n_head}")
    print(f"Embedding: {config.n_embd}")
    print(f"Dropout: {config.dropout}")

    # --------------------------------------------------------
    # Raw dataset
    # --------------------------------------------------------

    conversations = load_conversations()

    # --------------------------------------------------------
    # Split BEFORE tokenization
    # --------------------------------------------------------

    print_section("TRAIN / VALIDATION SPLIT")

    train_conversations, val_conversations = (
        split_conversations(conversations)
    )

    print(
        f"Train conversations: "
        f"{len(train_conversations):,}"
    )

    print(
        f"Validation conversations: "
        f"{len(val_conversations):,}"
    )

    # --------------------------------------------------------
    # Build tokenized datasets
    # --------------------------------------------------------

    train_data = build_dataset(
        train_conversations,
        tokenizer,
        special_ids,
        "train",
    )

    val_data = build_dataset(
        val_conversations,
        tokenizer,
        special_ids,
        "validation",
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print_section("MODEL INITIALIZATION")

    model = ShlepaAI(config).to(device)

    parameters = model.count_parameters()

    print(
        f"[INFO] Parameters: {parameters:,}"
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = make_scheduler(optimizer)

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load pretrained or resume
    # --------------------------------------------------------

    start_step = 0
    best_val_loss = float("inf")

    if RESUME_FROM_LAST:
        start_step, best_val_loss = load_resume(
            LAST_CHECKPOINT,
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            device,
        )

        print(
            f"[OK] Resuming from step {start_step:,}"
        )

    else:
        print(
            f"[INFO] Loading pretrained checkpoint: "
            f"{BASE_CHECKPOINT.name}"
        )

        base = torch.load(
            BASE_CHECKPOINT,
            map_location="cpu",
            weights_only=True,
        )

        if "model_state_dict" not in base:
            raise ValueError(
                "В pretrained checkpoint отсутствует "
                "model_state_dict."
            )

        if base.get("config") != model_config_dict(config):
            raise ValueError(
                "Pretraining checkpoint несовместим "
                "с текущей архитектурой."
            )

        base_tokenizer_hash = base.get("tokenizer_sha256")
        current_tokenizer_hash = tokenizer_fingerprint()
        if base_tokenizer_hash and base_tokenizer_hash != current_tokenizer_hash:
            raise ValueError(
                "Tokenizer SHA-256 не совпадает с pretrained checkpoint. "
                "Обучение остановлено, чтобы не испортить модель."
            )
        if not base_tokenizer_hash:
            if not ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH:
                raise RuntimeError(
                    "В pretrained checkpoint нет tokenizer_sha256. "
                    "Автоматически подтвердить совместимость словаря нельзя. "
                    "Сначала вручную проверь tokenizer.json; только после "
                    "этого можно установить "
                    "ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH=True."
                )
            print(
                "[WARNING] Разрешён legacy checkpoint без tokenizer_sha256. "
                "Совместимость словаря подтверждена вручную."
            )

        model.load_state_dict(
            base["model_state_dict"],
            strict=True,
        )

        print("[OK] Pretrained weights loaded.")

    # --------------------------------------------------------
    # Training information
    # --------------------------------------------------------

    print_section("TRAINING CONFIGURATION")

    print(f"Device: {device}")

    print(
        f"Train windows: {train_data[0].shape[0]:,}"
    )

    print(
        f"Validation windows: {val_data[0].shape[0]:,}"
    )

    print(
        f"Batch size: {BATCH_SIZE}"
    )

    print(
        f"Gradient accumulation: {GRAD_ACCUM_STEPS}"
    )

    print(
        f"Effective batch: "
        f"{BATCH_SIZE * GRAD_ACCUM_STEPS}"
    )

    print(f"Maximum steps: {MAX_STEPS:,}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"AMP: {amp_enabled}")

    print(
        "[INFO] Loss is calculated only on "
        "assistant tokens."
    )

    # --------------------------------------------------------
    # Initial evaluation
    # --------------------------------------------------------

    if start_step == 0:
        initial = evaluate(
            model,
            train_data,
            val_data,
            device,
            amp_enabled,
        )

        best_val_loss = initial["val"]

        print_section("INITIAL EVALUATION")

        print(
            f"Train loss: {initial['train']:.4f}"
        )

        print(
            f"Validation loss: {initial['val']:.4f}"
        )

        save_checkpoint(
            LAST_CHECKPOINT,
            0,
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            best_val_loss,
        )

        save_checkpoint(
            BEST_CHECKPOINT,
            0,
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            best_val_loss,
        )

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    print_section("SFT TRAINING STARTED")

    last_step = start_step

    for step in range(
        start_step + 1,
        MAX_STEPS + 1,
    ):
        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        total_loss = 0.0

        for _ in range(GRAD_ACCUM_STEPS):
            x, y = get_batch(
                *train_data,
                BATCH_SIZE,
                device,
            )

            with autocast_context(
                device,
                amp_enabled,
            ):
                _, loss = model(x, y)

            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(
                    f"Некорректная loss на шаге {step}."
                )

            total_loss += loss.detach().item()

            scaler.scale(
                loss / GRAD_ACCUM_STEPS
            ).backward()

        scaler.unscale_(optimizer)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP,
        )

        scale_before = scaler.get_scale()

        scaler.step(optimizer)
        scaler.update()

        scale_after = scaler.get_scale()

        overflow = (
            amp_enabled
            and scale_after < scale_before
        )

        if overflow:
            print(
                f"[WARNING] FP16 overflow "
                f"at step {step}; update skipped."
            )

        else:
            if not torch.isfinite(grad_norm):
                raise RuntimeError(
                    f"Некорректные градиенты на шаге {step}."
                )

            scheduler.step()

        last_step = step

        # ----------------------------------------------------
        # Evaluation
        # ----------------------------------------------------

        if (
            step % EVAL_INTERVAL == 0
            or step == 1
        ):
            metrics = evaluate(
                model,
                train_data,
                val_data,
                device,
                amp_enabled,
            )

            print(
                f"Step {step:,}/{MAX_STEPS:,} | "
                f"batch loss: "
                f"{total_loss / GRAD_ACCUM_STEPS:.4f} | "
                f"train: {metrics['train']:.4f} | "
                f"val: {metrics['val']:.4f} | "
                f"lr: {scheduler.get_last_lr()[0]:.7f}"
            )

            if metrics["val"] < best_val_loss:
                best_val_loss = metrics["val"]

                save_checkpoint(
                    BEST_CHECKPOINT,
                    step,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    config,
                    best_val_loss,
                )

                print(
                    "  -> Best SFT checkpoint saved."
                )

        # ----------------------------------------------------
        # Periodic save
        # ----------------------------------------------------

        if step % SAVE_INTERVAL == 0:
            save_checkpoint(
                LAST_CHECKPOINT,
                step,
                model,
                optimizer,
                scheduler,
                scaler,
                config,
                best_val_loss,
            )

            print(
                "  -> Training checkpoint saved."
            )

    # --------------------------------------------------------
    # Final save
    # --------------------------------------------------------

    save_checkpoint(
        LAST_CHECKPOINT,
        last_step,
        model,
        optimizer,
        scheduler,
        scaler,
        config,
        best_val_loss,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print_section("SFT TRAINING COMPLETE")

    print(
        f"Last step: {last_step:,}/{MAX_STEPS:,}"
    )

    print(
        f"Best validation loss: {best_val_loss:.4f}"
    )

    print(
        f"Best checkpoint: {BEST_CHECKPOINT}"
    )

    print(
        f"Last checkpoint: {LAST_CHECKPOINT}"
    )

    print("\nШЛЁПА УСПЕШНО ПРОШЁЛ SFT! 😸🥟")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("\n[STOP] Training interrupted by user.")

    except Exception as error:
        print("\n[FATAL ERROR]")
        print(f"{type(error).__name__}: {error}")
        raise
