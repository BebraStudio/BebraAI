import { useEffect, useState } from "react";
import { Bot, Cpu, Menu, MessageSquarePlus, Moon, Send, Settings2, Sparkles, SquarePen, Sun, ArrowLeft } from "lucide-react";

type ChatMessage = { id: number; role: "user" | "assistant"; text: string };
type Theme = "dark" | "light";
type Page = "chat" | "settings";

export default function App() {
  const [status, setStatus] = useState<"loading" | "offline">("loading");
  const [statusMessage, setStatusMessage] = useState("Проверяем подключение…");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sending, setSending] = useState(false);
  const [page, setPage] = useState<Page>("chat");
  const [theme, setTheme] = useState<Theme>(() => localStorage.getItem("shlepa-theme") === "light" ? "light" : "dark");

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("shlepa-theme", theme);
  }, [theme]);

  useEffect(() => {
    window.shlepa.getStatus().then((result) => {
      setStatus(result.connected ? "loading" : "offline");
      setStatusMessage(result.message);
    }).catch(() => {
      setStatus("offline");
      setStatusMessage("Не удалось проверить состояние движка.");
    });
  }, []);

  async function handleSend() {
    const text = input.trim();
    if (!text || sending) return;
    setMessages((current) => [...current, { id: Date.now(), role: "user", text }]);
    setInput("");
    setSending(true);
    try {
      const result = await window.shlepa.sendMessage(text);
      if (!result.ok) {
        setMessages((current) => [...current, { id: Date.now() + 1, role: "assistant", text: result.error ?? "Не удалось отправить сообщение." }]);
      } else if (result.text) {
        setMessages((current) => [...current, { id: Date.now() + 1, role: "assistant", text: result.text! }]);
      }
    } catch {
      setMessages((current) => [...current, { id: Date.now() + 1, role: "assistant", text: "Не удалось связаться с локальным движком." }]);
    } finally {
      setSending(false);
    }
  }

  return (
    <div className={"app-shell theme-" + theme}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><Bot size={23} /></div>
          <div><div className="brand-name">BEBRA AI</div><div className="brand-caption">SHLEPA DESKTOP</div></div>
          <button className="icon-button sidebar-toggle" aria-label="Меню"><Menu size={18} /></button>
        </div>
        <button className="new-chat" onClick={() => { setMessages([]); setPage("chat"); }}>
          <MessageSquarePlus size={17} /><span>Новый чат</span><SquarePen size={15} className="new-chat-end" />
        </button>
        <div className="sidebar-label">РАБОЧЕЕ ПРОСТРАНСТВО</div>
        <button className={"nav-item nav-button " + (page === "chat" ? "active" : "")} onClick={() => setPage("chat")}>
          <Bot size={17} /><span>Чат со Шлёпой</span>
        </button>
        <button className={"nav-item nav-button " + (page === "settings" ? "active" : "")} onClick={() => setPage("settings")}>
          <Settings2 size={17} /><span>Настройки</span>
        </button>
        <div className="nav-item disabled-nav"><Cpu size={17} /><span>Модель</span><span className="soon">СКОРО</span></div>
        <div className="sidebar-bottom">
          <div className="sidebar-status"><span className="status-dot offline" /><span>Движок не подключён</span></div>
          <div className="user-card"><div className="avatar">Б</div><div><div className="user-title">Bebra Studio</div><div className="user-subtitle">Локальное приложение</div></div></div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="breadcrumb"><span>Рабочее пространство</span><span className="crumb-divider">/</span><strong>{page === "chat" ? "Чат" : "Настройки"}</strong></div>
          <div className="topbar-right">
            <span className="version-pill">ALPHA 0.1.0</span>
            <div className="connection"><span className="status-dot offline" />{status === "loading" ? "Проверка" : "Не подключено"}</div>
          </div>
        </header>

        {page === "chat" ? (
          <>
            <section className="chat-area">
              {messages.length === 0 ? (
                <div className="welcome">
                  <div className="welcome-icon"><Sparkles size={25} /></div>
                  <div className="eyebrow">BEBRA AI · ЛАБОРАТОРИЯ ШЛЁПЫ</div>
                  <h1>Привет! Я <span>Шлёпа.</span></h1>
                  <p className="welcome-copy">Здесь будет жить твоя собственная нейросеть.<br />Мы только начинаем собирать её desktop-приложение.</p>
                  <div className="notice-card">
                    <div className="notice-icon"><Cpu size={18} /></div>
                    <div><strong>Модель пока не подключена</strong><p>{statusMessage}</p></div>
                    <span className="notice-indicator" />
                  </div>
                </div>
              ) : (
                <div className="messages">
                  {messages.map((message) => (
                    <article className={"message " + message.role} key={message.id}>
                      <div className="message-avatar">{message.role === "user" ? "Т" : <Bot size={18} />}</div>
                      <div className="message-content">
                        <div className="message-author">{message.role === "user" ? "Ты" : "Шлёпа"}</div>
                        <p>{message.text}</p>
                      </div>
                    </article>
                  ))}
                  {sending && <div className="sending-label">Шлёпа проверяет подключение…</div>}
                </div>
              )}
            </section>
            <footer className="composer-wrap">
              <div className="composer">
                <textarea value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void handleSend(); }
                }} placeholder="Напиши сообщение Шлёпе…" rows={1} />
                <button className="send-button" onClick={() => void handleSend()} disabled={!input.trim() || sending} aria-label="Отправить сообщение"><Send size={17} /></button>
              </div>
              <div className="composer-hint">Enter — отправить · Shift + Enter — новая строка</div>
            </footer>
          </>
        ) : (
          <section className="settings-area">
            <div className="settings-heading">
              <button className="back-button" onClick={() => setPage("chat")}><ArrowLeft size={16} /> Назад к чату</button>
              <div className="eyebrow">SHLEPA DESKTOP</div>
              <h1>Настройки</h1>
              <p>Настрой приложение под себя.</p>
            </div>
            <div className="settings-card">
              <div className="settings-card-title">
                <div className="settings-icon"><Sun size={18} /></div>
                <div><strong>Внешний вид</strong><span>Выбери тему оформления приложения</span></div>
              </div>
              <div className="theme-options">
                <button className={"theme-option " + (theme === "dark" ? "selected" : "")} onClick={() => setTheme("dark")}>
                  <span className="theme-preview dark-preview"><span /><span /><span /></span>
                  <span className="theme-option-label"><Moon size={15} /> Тёмная</span>
                  {theme === "dark" && <span className="theme-check">Выбрана</span>}
                </button>
                <button className={"theme-option " + (theme === "light" ? "selected" : "")} onClick={() => setTheme("light")}>
                  <span className="theme-preview light-preview"><span /><span /><span /></span>
                  <span className="theme-option-label"><Sun size={15} /> Светлая</span>
                  {theme === "light" && <span className="theme-check">Выбрана</span>}
                </button>
              </div>
              <div className="settings-footnote">Выбор темы сохраняется автоматически и останется после перезапуска приложения.</div>
            </div>
            <div className="settings-card">
              <div className="settings-card-title">
                <div className="settings-icon"><Cpu size={18} /></div>
                <div><strong>Нейросеть Шлёпа</strong><span>Локальный движок и модель</span></div>
              </div>
              <div className="engine-status"><span className="status-dot offline" /> Движок пока не подключён</div>
              <p className="settings-description">Подключение модели добавим на следующем этапе разработки Bebra AI.</p>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
