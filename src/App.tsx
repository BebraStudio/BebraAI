import { useState } from "react";

type Message = {
  id: number;
  role: "user" | "assistant";
  text: string;
  loading?: boolean;
};

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
};

declare global {
  interface Window {
    bebraAI: {
      appName: string;
      version: string;
      chat: (messages: ChatMessage[]) => Promise<string>;
    };
  }
}

const suggestions = [
  { icon: "⌘", title: "Помоги с кодом", prompt: "Помоги мне разобраться с программированием." },
  { icon: "✦", title: "Придумай идею", prompt: "Придумай интересную идею для нового проекта." },
  { icon: "☻", title: "Расскажи о себе", prompt: "Расскажи, каким помощником ты можешь быть." }
];

function CatMark() {
  return <div className="cat-mark" aria-hidden="true">🐱</div>;
}

export default function App() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);

  async function sendMessage(text = input) {
    const trimmed = text.trim();
    if (!trimmed || isLoading) return;

    const userMessage: Message = { id: Date.now(), role: "user", text: trimmed };
    const assistantId = Date.now() + 1;
    const conversation = [...messages, userMessage];

    setMessages([...conversation, { id: assistantId, role: "assistant", text: "", loading: true }]);
    setInput("");
    setIsLoading(true);

    try {
      const reply = await window.bebraAI.chat(
        conversation.map(({ role, text: content }) => ({ role, content }))
      );
      setMessages((current) =>
        current.map((message) =>
          message.id === assistantId ? { ...message, text: reply, loading: false } : message
        )
      );
    } catch (error) {
      const reason = error instanceof Error ? error.message : "Неизвестная ошибка";
      setMessages((current) =>
        current.map((message) =>
          message.id === assistantId
            ? {
                ...message,
                text: `Не получилось получить ответ от Шлёпы. ${reason}`,
                loading: false
              }
            : message
        )
      );
    } finally {
      setIsLoading(false);
    }
  }

  function startNewChat() {
    if (isLoading) return;
    setMessages([]);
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

        <button className="new-chat" onClick={startNewChat}>
          <span>＋</span> Новый чат
        </button>

        <div className="sidebar-label">РАБОЧЕЕ ПРОСТРАНСТВО</div>
        <div className="sidebar-empty">История разговоров появится здесь</div>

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
            <span>ShlepaAI · 0.1</span>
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
              <div className="eyebrow"><span /> ТВОЙ ЛОКАЛЬНЫЙ ИИ-ПОМОЩНИК</div>
              <h1>Привет! Я <span>Шлёпа.</span></h1>
              <p className="welcome-description">
                Я работаю на собственной языковой модели BebraStudio. Напиши мне что-нибудь —
                и давай вместе разбираться, придумывать и создавать!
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
                Собственная модель ShlepaAI · PyTorch
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((message) => (
                <article className={`message message-${message.role}`} key={message.id}>
                  {message.role === "assistant" && <CatMark />}
                  <div className="message-content">
                    <div className="message-author">{message.role === "user" ? "Ты" : "Шлёпа · Bebra AI"}</div>
                    <p>{message.loading ? "Шлёпа думает..." : message.text}</p>
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>

        <div className="composer-wrap">
          <form className="composer" onSubmit={(event) => { event.preventDefault(); void sendMessage(); }}>
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  void sendMessage();
                }
              }}
              placeholder="Напиши сообщение Шлёпе..."
              rows={1}
              aria-label="Сообщение для Шлёпы"
            />
            <div className="composer-footer">
              <span className="composer-hint">{isLoading ? "Шлёпа формулирует ответ..." : "Enter — отправить"}</span>
              <button className="send-button" type="submit" disabled={!input.trim() || isLoading} aria-label="Отправить сообщение">↑</button>
            </div>
          </form>
          <div className="footer-caption">BEBRA AI <span>•</span> СОЗДАНО BebraStudio</div>
        </div>
      </section>
    </main>
  );
}
