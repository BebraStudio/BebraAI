
import json
import math
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer

from ai_v2.model import ShlepaAI, ShlepaConfig


ROOT = Path(__file__).resolve().parent

TOKENIZER_FILE = ROOT / "tokenizer.json"
DATA_DIR = ROOT / "data" / "processed" / "pretrain"
TRAIN_FILE = DATA_DIR / "train.pt"
VAL_FILE = DATA_DIR / "val.pt"
METADATA_FILE = DATA_DIR / "metadata.json"

CHECKPOINT_DIR = ROOT / "checkpoints"

# Старые checkpoint-файлы не перезаписываются.
BEST_CHECKPOINT = CHECKPOINT_DIR / "shlepa_pretrain_v2_best.pt"
LAST_CHECKPOINT = CHECKPOINT_DIR / "shlepa_pretrain_v2_last.pt"

# Начальные веса для нового обучения.
# При продолжении обучения этот параметр не используется.
INIT_CHECKPOINT = CHECKPOINT_DIR / "shlepa_pretrain_best.pt"

# True — продолжить обучение из LAST_CHECKPOINT.
RESUME_FROM_LAST = True

# Разрешает использовать старые checkpoint без tokenizer_sha256
# только после ручной проверки исходного tokenizer.json.
ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH = False

# Настройки обучения
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
MAX_STEPS = 25_000

EVAL_INTERVAL = 500
SAVE_INTERVAL = 250
EVAL_ITERS = 20

LEARNING_RATE = 1e-4
MIN_LR_RATIO = 0.1
WARMUP_RATIO = 0.03

WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

SEED = 42

# FP16 для CUDA.
USE_AMP = True


def get_model_config(config):
    return {
        "vocab_size": config.vocab_size,
        "block_size": config.block_size,
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "n_embd": config.n_embd,
        "dropout": config.dropout,
    }


def get_batch(data, batch_size, block_size, device, generator=None):
    max_start = len(data) - block_size - 1

    if max_start < 0:
        raise ValueError(
            f"Недостаточно токенов: {len(data)}, "
            f"требуется минимум {block_size + 1}"
        )

    indices = torch.randint(
        0,
        max_start + 1,
        (batch_size,),
        generator=generator,
        device="cpu",
    )

    x = torch.stack([
        data[index:index + block_size]
        for index in indices.tolist()
    ])

    y = torch.stack([
        data[index + 1:index + block_size + 1]
        for index in indices.tolist()
    ])

    return (
        x.to(device, non_blocking=True),
        y.to(device, non_blocking=True),
    )


def autocast_context(device, enabled):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=enabled,
    )


@torch.no_grad()
def estimate_loss(
    model,
    train_data,
    val_data,
    config,
    device,
    amp_enabled,
):
    was_training = model.training
    model.eval()

    results = {}

    generators = {
        "train": torch.Generator(device="cpu").manual_seed(SEED + 100),
        "val": torch.Generator(device="cpu").manual_seed(SEED + 200),
    }

    try:
        for name, data in (
            ("train", train_data),
            ("val", val_data),
        ):
            losses = []

            for _ in range(EVAL_ITERS):
                x, y = get_batch(
                    data,
                    BATCH_SIZE,
                    config.block_size,
                    device,
                    generators[name],
                )

                with autocast_context(device, amp_enabled):
                    _, loss = model(x, y)

                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Некорректная {name} loss!"
                    )

                losses.append(loss.item())

            results[name] = sum(losses) / len(losses)

    finally:
        model.train(was_training)

    return results


def validate_dataset(data, name, vocab_size, block_size):
    if not isinstance(data, torch.Tensor):
        raise TypeError(f"{name} должен быть torch.Tensor!")

    if data.dtype != torch.long:
        raise TypeError(f"{name} должен иметь dtype torch.long!")

    if data.ndim != 1:
        raise ValueError(f"{name} должен быть одномерным!")

    if len(data) <= block_size:
        raise ValueError(f"Недостаточно токенов в {name}!")

    min_id = data.min().item()
    max_id = data.max().item()

    if min_id < 0 or max_id >= vocab_size:
        raise ValueError(
            f"В {name} найдены ID вне словаря: "
            f"min={min_id}, max={max_id}, vocab={vocab_size}"
        )


def make_scheduler(optimizer):
    warmup_steps = max(1, int(MAX_STEPS * WARMUP_RATIO))
    decay_steps = max(1, MAX_STEPS - warmup_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return max(0.01, (step + 1) / warmup_steps)

        progress = (step - warmup_steps) / decay_steps
        progress = min(1.0, max(0.0, progress))

        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )


def tokenizer_fingerprint():
    if not TOKENIZER_FILE.is_file():
        raise FileNotFoundError(f"Tokenizer не найден: {TOKENIZER_FILE}")
    return hashlib.sha256(TOKENIZER_FILE.read_bytes()).hexdigest()


def atomic_torch_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def save_checkpoint(
    path,
    step,
    model,
    optimizer,
    scheduler,
    scaler,
    config,
    best_val_loss,
    train_generator,
):
    checkpoint = {
        "format_version": 2,
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": get_model_config(config),
        "best_val_loss": best_val_loss,
        "tokenizer": str(TOKENIZER_FILE),
        "tokenizer_sha256": tokenizer_fingerprint(),
        "training_config": {
            "batch_size": BATCH_SIZE,
            "grad_accum_steps": GRAD_ACCUM_STEPS,
            "max_steps": MAX_STEPS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "seed": SEED,
            "use_amp": USE_AMP,
        },
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
        "train_generator_state": train_generator.get_state(),
    }

    atomic_torch_save(checkpoint, path)


def load_initial_weights(path, model, config, device):
    if not path.exists():
        raise FileNotFoundError(
            f"Начальный checkpoint не найден: {path}\n"
            "Если нужно обучать модель с нуля, установи "
            "INIT_CHECKPOINT = None."
        )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if "model_state_dict" not in checkpoint:
        raise ValueError(
            "В начальном checkpoint отсутствует model_state_dict."
        )

    saved_hash = checkpoint.get("tokenizer_sha256")
    current_hash = tokenizer_fingerprint()
    if saved_hash and saved_hash != current_hash:
        raise ValueError(
            "Tokenizer SHA-256 не совпадает с начальным checkpoint."
        )
    if not saved_hash and not ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH:
        raise RuntimeError(
            "В начальном checkpoint нет tokenizer_sha256. "
            "Проверь исходный tokenizer.json вручную или явно разреши "
            "legacy checkpoint через ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH."
        )

    saved_config = checkpoint.get("config")

    if saved_config is not None:
        expected_config = get_model_config(config)

        if saved_config != expected_config:
            raise ValueError(
                "Конфигурация начального checkpoint не совпадает "
                "с текущей моделью.\n"
                f"В checkpoint: {saved_config}\n"
                f"Сейчас: {expected_config}"
            )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    print(f"Загружены начальные веса: {path}")


def load_training_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    config,
    device,
    train_generator,
):
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint для продолжения не найден: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    required_keys = (
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "step",
        "best_val_loss",
        "config",
    )

    for key in required_keys:
        if key not in checkpoint:
            raise ValueError(
                f"В checkpoint отсутствует поле: {key}"
            )

    saved_hash = checkpoint.get("tokenizer_sha256")
    current_hash = tokenizer_fingerprint()
    if saved_hash and saved_hash != current_hash:
        raise ValueError(
            "Tokenizer SHA-256 не совпадает с checkpoint для продолжения."
        )
    if not saved_hash and not ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH:
        raise RuntimeError(
            "В checkpoint для продолжения нет tokenizer_sha256. "
            "Проверь исходный tokenizer.json вручную или явно разреши "
            "legacy checkpoint через ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH."
        )

    expected_config = get_model_config(config)

    if checkpoint["config"] != expected_config:
        raise ValueError(
            "Конфигурация checkpoint не совпадает "
            "с текущей конфигурацией модели!"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    scaler_state = checkpoint.get("scaler_state_dict")

    if scaler_state:
        scaler.load_state_dict(scaler_state)

    if checkpoint.get("torch_rng_state") is not None:
        torch.set_rng_state(
            checkpoint["torch_rng_state"].cpu()
        )

    cuda_rng_state = checkpoint.get("cuda_rng_state_all")

    if device.type == "cuda" and cuda_rng_state is not None:
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in cuda_rng_state]
        )

    generator_state = checkpoint.get("train_generator_state")

    if generator_state is not None:
        train_generator.set_state(generator_state.cpu())
    else:
        train_generator.manual_seed(
            SEED + int(checkpoint["step"])
        )

    return (
        int(checkpoint["step"]),
        float(checkpoint["best_val_loss"]),
    )


def main():
    print("=" * 68)
    print("ШЛЁПА 0.2.0 — IMPROVED PRETRAINING")
    print("=" * 68)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    amp_enabled = USE_AMP and device.type == "cuda"

    required_files = (
        TOKENIZER_FILE,
        TRAIN_FILE,
        VAL_FILE,
        METADATA_FILE,
    )

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(f"Не найден файл: {file}")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

    metadata = json.loads(
        METADATA_FILE.read_text(encoding="utf-8")
    )

    vocab_size = tokenizer.get_vocab_size()

    if metadata.get("vocab_size") != vocab_size:
        raise ValueError(
            "Размер словаря не совпадает с metadata!"
        )

    metadata_tokenizer_hash = metadata.get("tokenizer_sha256")
    current_tokenizer_hash = tokenizer_fingerprint()
    if metadata_tokenizer_hash:
        if metadata_tokenizer_hash != current_tokenizer_hash:
            raise ValueError(
                "tokenizer.json отличается от токенизатора, "
                "которым были подготовлены train.pt и val.pt."
            )
    elif not ALLOW_LEGACY_CHECKPOINT_WITHOUT_TOKENIZER_HASH:
        raise RuntimeError(
            "В metadata.json нет tokenizer_sha256. "
            "Нельзя подтвердить, что train.pt/val.pt закодированы "
            "текущим tokenizer.json. Пересобери датасет или явно "
            "разреши legacy-файлы после ручной проверки."
        )

    train_data = torch.load(
        TRAIN_FILE,
        map_location="cpu",
        weights_only=True,
    )

    val_data = torch.load(
        VAL_FILE,
        map_location="cpu",
        weights_only=True,
    )

    config = ShlepaConfig(vocab_size=vocab_size)

    validate_dataset(
        train_data,
        "train.pt",
        vocab_size,
        config.block_size,
    )

    validate_dataset(
        val_data,
        "val.pt",
        vocab_size,
        config.block_size,
    )

    eos_id = tokenizer.token_to_id("[EOS]")

    if eos_id is None:
        raise ValueError("В токенизаторе отсутствует [EOS]!")

    train_eos = (train_data == eos_id).sum().item()
    val_eos = (val_data == eos_id).sum().item()

    if train_eos == 0 or val_eos == 0:
        raise ValueError("В одной из выборок отсутствуют EOS!")

    model = ShlepaAI(config).to(device)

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

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    train_generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    start_step = 0
    best_val_loss = float("inf")

    tokens_per_step = (
        BATCH_SIZE
        * GRAD_ACCUM_STEPS
        * config.block_size
    )

    print(f"\nУстройство: {device}")

    if device.type == "cuda":
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()

    print(f"Параметров: {model.count_parameters():,}")
    print(f"Размер словаря: {vocab_size:,}")
    print(f"Обучающих токенов: {len(train_data):,}")
    print(f"Проверочных токенов: {len(val_data):,}")
    print(f"EOS train/val: {train_eos:,}/{val_eos:,}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Gradient accumulation: {GRAD_ACCUM_STEPS}")
    print(
        f"Эффективный batch size: "
        f"{BATCH_SIZE * GRAD_ACCUM_STEPS}"
    )
    print(f"Токенов на optimizer step: {tokens_per_step:,}")
    print(f"Целевое число шагов: {MAX_STEPS:,}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(
        f"AMP FP16: {'включён' if amp_enabled else 'выключен'}"
    )
    print(f"Best checkpoint: {BEST_CHECKPOINT.name}")
    print(f"Last checkpoint: {LAST_CHECKPOINT.name}")

    if RESUME_FROM_LAST:
        print("\nПродолжаем обучение из последнего checkpoint...")

        start_step, best_val_loss = load_training_checkpoint(
            LAST_CHECKPOINT,
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            device,
            train_generator,
        )

        print(f"Восстановлен шаг: {start_step:,}")
        print(f"Лучшая validation loss: {best_val_loss:.4f}")

        if start_step >= MAX_STEPS:
            print(
                "Checkpoint уже достиг MAX_STEPS. "
                "Увеличь MAX_STEPS, чтобы продолжить."
            )
            return

    else:
        if INIT_CHECKPOINT is not None:
            load_initial_weights(
                INIT_CHECKPOINT,
                model,
                config,
                device,
            )
        else:
            print("\nСоздаём новую модель с нуля.")

        print("\nОцениваем начальное состояние...")

        initial = estimate_loss(
            model,
            train_data,
            val_data,
            config,
            device,
            amp_enabled,
        )

        best_val_loss = initial["val"]

        print(
            f"Начальная train loss: {initial['train']:.4f} | "
            f"val loss: {initial['val']:.4f}"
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
            train_generator,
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
            train_generator,
        )

    print("\nНачинаем обучение...\n")

    last_completed_step = start_step

    for step in range(start_step + 1, MAX_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        accumulated_loss = 0.0

        for micro_step in range(GRAD_ACCUM_STEPS):
            x, y = get_batch(
                train_data,
                BATCH_SIZE,
                config.block_size,
                device,
                train_generator,
            )

            with autocast_context(device, amp_enabled):
                _, loss = model(x, y)

            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(
                    f"Некорректная loss на шаге {step}, "
                    f"micro-step {micro_step + 1}!"
                )

            accumulated_loss += loss.detach().item()

            scaled_loss = loss / GRAD_ACCUM_STEPS
            scaler.scale(scaled_loss).backward()

        # Снимаем масштабирование градиентов перед clipping.
        scaler.unscale_(optimizer)

        # Запоминаем scale до обновления.
        scale_before = scaler.get_scale()

        # Ограничиваем градиенты.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP,
        )

        # GradScaler сам пропускает optimizer.step(),
        # если обнаруживает inf или NaN в градиентах.
        scaler.step(optimizer)
        scaler.update()

        scale_after = scaler.get_scale()

        # При обнаружении переполнения GradScaler уменьшает scale.
        overflow_detected = (
            amp_enabled and scale_after < scale_before
        )

        if overflow_detected:
            print(
                f"  -> FP16 overflow на шаге {step}. "
                f"Обновление пропущено. "
                f"Scale: {scale_before:g} -> {scale_after:g}"
            )

        else:
            if not torch.isfinite(grad_norm):
                raise RuntimeError(
                    f"Некорректная норма градиентов на шаге "
                    f"{step} без обнаруженного FP16 overflow!"
                )

            # Scheduler двигается только после успешного обновления.
            scheduler.step()

        last_completed_step = step

        if step % EVAL_INTERVAL == 0 or step == 1:
            results = estimate_loss(
                model,
                train_data,
                val_data,
                config,
                device,
                amp_enabled,
            )

            current_lr = scheduler.get_last_lr()[0]
            tokens_seen = step * tokens_per_step

            print(
                f"Шаг {step:6,d}/{MAX_STEPS:,} | "
                f"batch loss: "
                f"{accumulated_loss / GRAD_ACCUM_STEPS:.4f} | "
                f"train: {results['train']:.4f} | "
                f"val: {results['val']:.4f} | "
                f"lr: {current_lr:.7f} | "
                f"токенов обработано: {tokens_seen:,}"
            )

            if results["val"] < best_val_loss:
                best_val_loss = results["val"]

                save_checkpoint(
                    BEST_CHECKPOINT,
                    step,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    config,
                    best_val_loss,
                    train_generator,
                )

                print("  -> Сохранена новая лучшая модель!")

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
                train_generator,
            )

            print("  -> Прогресс сохранён.")

    save_checkpoint(
        LAST_CHECKPOINT,
        last_completed_step,
        model,
        optimizer,
        scheduler,
        scaler,
        config,
        best_val_loss,
        train_generator,
    )

    print("\n" + "=" * 68)
    print("PRETRAINING ЗАВЕРШЁН!")
    print("=" * 68)
    print(f"Последний шаг: {last_completed_step:,}")
    print(
        f"Токенов обработано: "
        f"{last_completed_step * tokens_per_step:,}"
    )
    print(f"Лучшая validation loss: {best_val_loss:.4f}")

    if device.type == "cuda":
        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
        )

        print(f"Пиковая память GPU: {peak_memory:.2f} GB")

    print(f"\nCheckpoint: {CHECKPOINT_DIR}")
    print(f"Лучшая модель: {BEST_CHECKPOINT.name}")
    print(f"Последняя модель: {LAST_CHECKPOINT.name}")


if __name__ == "__main__":
    main()
