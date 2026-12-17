import { useState } from "react";

type Message = {
  id: number;
  role: "user" | "assistant";
  text: string;
};

const suggestions = [
  { icon: "⌘", title: "Помоги с кодом", prompt: "Помоги мне разобраться с программированием." },
  { icon: "✦", title: "Придумай идею", prompt: "Придумай интересную идею для нового проекта." },
  { icon: "☻", title: "Расскажи о себе", prompt: "Расскажи, каким помощником ты станешь." }
];

function CatMark() {
  return <div className="cat-mark" aria-hidden="true">🐱</div>;
}

export default function App() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [notice, setNotice] = useState(false);

  function sendMessage(text = input) {
    const trimmed = text.trim();
    if (!trimmed) return;

    setMessages((current) => [
      ...current,
      { id: Date.now(), role: "user", text: trimmed },
      {
        id: Date.now() + 1,
        role: "assistant",
        text: "Мяу! Я получил твоё сообщение. Сейчас мой ИИ-мозг ещё подключается — скоро я смогу отвечать на вопросы по-настоящему. 💜"
      }
    ]);
    setInput("");
    setNotice(true);
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <CatMark />
          <div>
            <div className="brand-name">Bebra AI</div>
            <div className="brand-caption">Шлёпа Нейросеть</div>
          </div>
        </div>

        <button className="new-chat" onClick={() => { setMessages([]); setNotice(false); }}>
          <span>＋</span> Новый чат
        </button>

        <div className="sidebar-label">РАБОЧЕЕ ПРОСТРАНСТВО</div>
        <div className="sidebar-empty">Твои разговоры появятся здесь</div>

        <div className="sidebar-bottom">
          <div className="profile-avatar">Б</div>
          <div className="profile-copy">
            <strong>Пользователь</strong>
            <span>Локальный профиль</span>
          </div>
          <span className="settings-icon">⚙</span>
        </div>
      </aside>

      <section className="main-panel">
        <header className="topbar">
          <div className="model-picker">
            <span className="status-dot" />
            <span>Bebra AI</span>
            <span className="chevron">⌄</span>
          </div>
          <div className="topbar-right">
            <span className="version-tag">ALPHA 0.1.0</span>
            <button className="icon-button" title="Настройки" aria-label="Настройки">⚙</button>
          </div>
        </header>

        <div className="conversation">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-orb"><CatMark /></div>
              <div className="eyebrow"><span /> ТВОЙ НОВЫЙ ИИ-ПОМОЩНИК</div>
              <h1>Привет! Я <span>Шлёпа.</span></h1>
              <p className="welcome-description">
                Добро пожаловать в Bebra AI. Я готов стать твоим помощником —
                давай вместе разбираться, придумывать и создавать!
              </p>
              <div className="suggestion-grid">
                {suggestions.map((item) => (
                  <button className="suggestion-card" key={item.title} onClick={() => sendMessage(item.prompt)}>
                    <span className="suggestion-icon">{item.icon}</span>
                    <span>{item.title}</span>
                    <span className="suggestion-arrow">↗</span>
                  </button>
                ))}
              </div>
              <div className="connection-note">
                <span className="note-dot" />
                Первый прототип · Подключение ИИ появится в следующих обновлениях
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((message) => (
                <article className={`message message-${message.role}`} key={message.id}>
                  {message.role === "assistant" && <CatMark />}
                  <div className="message-content">
                    <div className="message-author">{message.role === "user" ? "Ты" : "Шлёпа · Bebra AI"}</div>
                    <p>{message.text}</p>
                  </div>
                </article>
              ))}
              {notice && <div className="prototype-hint">Это демонстрационный ответ интерфейса. Настоящую языковую модель подключим отдельно.</div>}
            </div>
          )}
        </div>

        <div className="composer-wrap">
          <form className="composer" onSubmit={(event) => { event.preventDefault(); sendMessage(); }}>
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  sendMessage();
                }
              }}
              placeholder="Напиши сообщение Шлёпе..."
              rows={1}
              aria-label="Сообщение для Шлёпы"
            />
            <div className="composer-footer">
              <span className="composer-hint">Bebra AI может ошибаться · Enter — отправить</span>
              <button className="send-button" type="submit" disabled={!input.trim()} aria-label="Отправить сообщение">↑</button>
            </div>
          </form>
          <div className="footer-caption">BEBRA AI <span>•</span> СОЗДАНО BebraStudio</div>
        </div>
      </section>
    </main>
  );
}
