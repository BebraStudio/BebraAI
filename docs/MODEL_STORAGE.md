# Хранение весов Шлёпы

Чекпоинты PyTorch не хранятся обычными Git-объектами. Для файлов `*.pt`, `*.pth` и `*.safetensors` настроен Git LFS через корневой `.gitattributes`.

## Подключение локального чекпоинта

Из корня клонированного репозитория:

```powershell
git lfs install
git lfs pull
```

Если файл ещё не добавлен в ветку, скопируй полученный чекпоинт в:

```text
ai_v2/checkpoints/shlepa_sft_v1_best.pt
```

Затем:

```powershell
git add .gitattributes ai_v2/checkpoints/shlepa_sft_v1_best.pt
git commit -m "Add Shlepa SFT checkpoint"
git push origin diagnostics/integrate-ui-and-ai
```

Git LFS должен быть установлен до добавления файла и первого push. Не загружай чекпоинт обычным Git без LFS.

## Проверенные параметры загруженного чекпоинта

- Формат: PyTorch checkpoint, загружается через `torch.load(..., weights_only=True)`.
- Этап: SFT.
- Шаг: 2000.
- Validation loss: 3.9808874845504763.
- Конфигурация: vocab_size=8192, block_size=128, n_layer=6, n_head=6, n_embd=384, dropout=0.1.
- Размер файла: 165,863,631 байт.

Эти значения совпадают с конфигурацией модели из предоставленного архива. Это проверка структуры и совместимости конфигурации, а не гарантия качества генерации.

## Важно

На текущем этапе Git LFS только настроен. Сам бинарный чекпоинт ещё не загружен в GitHub. Не добавляй в репозиторий `data/processed/` и большие исходные pretrain-корпуса.
