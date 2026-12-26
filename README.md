# Bebra AI — Шлёпа

**Shlepa Desktop** — настольное приложение для разработки и запуска собственной нейросети Шлёпа.

> Проект находится в активной разработке. На текущем этапе создана основа desktop-приложения; обученная языковая модель ещё не подключена.

## Технологии

- **Desktop:** Electron
- **Интерфейс:** React + TypeScript + Vite
- **AI engine:** Python + PyTorch (будет подключён отдельным этапом)

## Требования

- Windows 10/11 x64
- Node.js 20 или новее
- npm

## Запуск в режиме разработки

```bash
npm install
npm run dev
```

Проверка TypeScript:

```bash
npm run typecheck
```

Сборка веб-интерфейса:

```bash
npm run build:web
```

Сборка установщика Windows:

```bash
npm run build
```

Готовый установщик появится в папке `release`.

## Структура

```text
BebraAI/
├── backend/          # Python-движок Шлёпы
├── electron/         # Electron main/preload
├── src/              # React-интерфейс
├── index.html
├── package.json
├── tsconfig.json
└── vite.config.ts
```

## Статус разработки

- [x] Создана основа Electron + React + TypeScript
- [x] Добавлен тёмный интерфейс в сине-красной палитре Bebra
- [x] Настроен безопасный IPC-мост
- [ ] Подключить Python-движок
- [ ] Подключить загрузку checkpoint и токенизатора
- [ ] Реализовать генерацию и остановку ответа
- [ ] Добавить настройки устройства и параметров генерации

## Лицензия

MIT. См. [LICENSE](LICENSE).
