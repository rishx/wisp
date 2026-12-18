// Wisp Shadow DOM Chat Widget v1.2 (SSE Streaming, Starter Chips, Tool Pills, XSS-safe)

interface WidgetConfig {
  tenant_id: string;
  name: string;
  bot_preset: string;
  branding_json: {
    primary_color?: string;
    greeting?: string;
    starter_prompts?: string[];
  };
  appointment_booking_enabled: boolean;
}

interface ChatResponse {
  conversation_id: string;
  answer: string;
  citations: string[];
  needs_human: boolean;
  tool_calls?: { tool_name: string; status: string }[];
}

(function mountWispWidget() {
  const scriptEl = document.currentScript as HTMLScriptElement | null;
  const apiBase = (scriptEl?.dataset.apiBase || "http://127.0.0.1:8000").replace(/\/+$/, "");
  const widgetToken = scriptEl?.dataset.widgetToken || "";
  if (!widgetToken) {
    console.warn("[Wisp Widget] Missing data-widget-token attribute.");
    return;
  }

  const visitorKey = "aabe_visitor_id";
  const convKey = `aabe_conv_${widgetToken.slice(-8)}`;
  let visitorId = sessionStorage.getItem(visitorKey);
  if (!visitorId) {
    visitorId = "web-" + Math.random().toString(36).slice(2, 12);
    sessionStorage.setItem(visitorKey, visitorId);
  }
  let conversationId = sessionStorage.getItem(convKey);

  const host = document.createElement("div");
  host.id = "aabe-widget-root";
  document.body.appendChild(host);
  const shadow = host.attachShadow({ mode: "open" });

  const style = document.createElement("style");
  style.textContent = `
    :host { all: initial; font-family: system-ui, -apple-system, sans-serif; }
    .launcher {
      position: fixed; bottom: 20px; right: 20px; z-index: 2147483000;
      width: 56px; height: 56px; border-radius: 50%; border: none; cursor: pointer;
      background: var(--aabe-primary, #ea580c); color: #fff; font-size: 22px;
      box-shadow: 0 8px 24px rgba(0,0,0,0.28);
    }
    .panel {
      position: fixed; bottom: 88px; right: 20px; z-index: 2147483000;
      width: 370px; max-width: calc(100vw - 32px); height: 520px; max-height: 78vh;
      background: #0c0806; color: #f8fafc; border-radius: 16px; display: none;
      flex-direction: column; overflow: hidden; box-shadow: 0 16px 40px rgba(0,0,0,0.38);
      border: 1px solid #1a130f;
    }
    .panel.open { display: flex; }
    .header {
      padding: 14px 16px; background: var(--aabe-primary, #ea580c); color: #fff;
      font-weight: 600; font-size: 15px; display: flex; justify-content: space-between;
    }
    .close-btn { background: none; border: none; color: #fff; font-size: 18px; cursor: pointer; }
    .messages {
      flex: 1; padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px;
    }
    .msg {
      max-width: 86%; padding: 10px 12px; border-radius: 12px; font-size: 13.5px; line-height: 1.45;
      white-space: pre-wrap; word-break: break-word;
    }
    .msg.user { align-self: flex-end; background: var(--aabe-primary, #ea580c); color: #fff; }
    .msg.bot { align-self: flex-start; background: #1a130f; color: #e2e8f0; }
    .cite, .tool-pill { margin-top: 6px; font-size: 11px; color: #94a3b8; }
    .tool-pill {
      display: inline-block; padding: 2px 7px; border-radius: 999px;
      background: #0c0806; border: 1px solid rgba(249, 115, 22, 0.25); color: #fdba74; margin-right: 4px;
    }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; padding: 0 14px 10px; }
    .chip {
      background: #1a130f; color: #cbd5e1; border: 1px solid rgba(249, 115, 22, 0.25); border-radius: 999px;
      padding: 5px 10px; font-size: 12px; cursor: pointer;
    }
    .chip:hover { border-color: var(--aabe-primary, #ea580c); color: #fff; }
    .typing { font-size: 12px; color: #94a3b8; font-style: italic; }
    .composer {
      display: flex; gap: 8px; padding: 10px; border-top: 1px solid #1a130f; background: #070504;
    }
    .input {
      flex: 1; padding: 9px 12px; border-radius: 10px; border: 1px solid rgba(249, 115, 22, 0.25);
      background: #1a130f; color: #f8fafc; font-size: 16px; outline: none; min-height: 44px;
    }
    .send {
      padding: 9px 14px; border-radius: 10px; border: none; cursor: pointer;
      background: var(--aabe-primary, #ea580c); color: #fff; font-weight: 600; min-height: 44px;
    }
    .send:disabled { opacity: 0.5; cursor: not-allowed; }
    @media (max-width: 480px) {
      .panel { right: 12px; left: 12px; bottom: 76px; width: auto; max-height: 76vh; }
    }
  `;

  const launcher = document.createElement("button");
  launcher.className = "launcher";
  launcher.textContent = "💬";
  launcher.setAttribute("aria-label", "Open chat");

  const panel = document.createElement("div");
  panel.className = "panel";

  const header = document.createElement("div");
  header.className = "header";
  const titleSpan = document.createElement("span");
  titleSpan.textContent = "Wisp Assistant";
  const closeBtn = document.createElement("button");
  closeBtn.className = "close-btn";
  closeBtn.textContent = "✕";
  header.append(titleSpan, closeBtn);

  const messagesEl = document.createElement("div");
  messagesEl.className = "messages";
  const chipsEl = document.createElement("div");
  chipsEl.className = "chips";

  const form = document.createElement("form");
  form.className = "composer";
  const input = document.createElement("input");
  input.className = "input";
  input.placeholder = "Ask a question...";
  input.maxLength = 2000;
  const sendBtn = document.createElement("button");
  sendBtn.className = "send";
  sendBtn.type = "submit";
  sendBtn.textContent = "Send";
  form.append(input, sendBtn);

  panel.append(header, messagesEl, chipsEl, form);
  shadow.append(style, launcher, panel);

  function renderFormattedText(container: HTMLElement, text: string) {
    container.textContent = "";
    const cleanText = text.replace(/\s*\[Source:[^\]]+\]/g, "").trim();
    for (const part of cleanText.split(/(\*\*[^*]+\*\*)/g)) {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        const strong = document.createElement("strong");
        strong.textContent = part.slice(2, -2);
        container.appendChild(strong);
      } else if (part) {
        container.appendChild(document.createTextNode(part));
      }
    }
  }

  function addMessage(
    role: "user" | "bot",
    text: string,
    citations: string[] = [],
    toolCalls: { tool_name: string; status: string }[] = []
  ) {
    const bubble = document.createElement("div");
    bubble.className = `msg ${role}`;
    const body = document.createElement("div");
    body.style.whiteSpace = "pre-wrap";
    body.style.lineHeight = "1.5";
    renderFormattedText(body, text);
    bubble.appendChild(body);

    if (toolCalls.length > 0) {
      const wrap = document.createElement("div");
      for (const tc of toolCalls) {
        const pill = document.createElement("span");
        pill.className = "tool-pill";
        pill.textContent = `${tc.tool_name}: ${tc.status}`;
        wrap.appendChild(pill);
      }
      bubble.appendChild(wrap);
    }

    if (citations.length > 0) {
      const cite = document.createElement("div");
      cite.className = "cite";
      cite.textContent = "Sources: " + citations.join(", ");
      bubble.appendChild(cite);
    }
    messagesEl.appendChild(bubble);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  async function tryStreamChat(
    payload: Record<string, unknown>,
    statusEl: HTMLElement
  ): Promise<ChatResponse | "fallback" | "rate_limited" | "error"> {
    const res = await fetch(`${apiBase}/api/v1/widget/chat/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        Authorization: `Bearer ${widgetToken}`,
      },
      body: JSON.stringify(payload),
    });

    if (res.status === 429) return "rate_limited";
    if (res.status === 404 || res.status === 405 || !res.body) return "fallback";
    if (!res.ok) return "error";

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let streamedText = "";
    let finalData: ChatResponse | null = null;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() ?? "";

      for (const frame of frames) {
        let eventName = "message";
        let dataLine = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLine += line.slice(5).trim();
          }
        }
        if (!dataLine) continue;
        try {
          const parsed = JSON.parse(dataLine);
          if (eventName === "step" && !streamedText) {
            statusEl.textContent =
              parsed?.step === "retrieve" ? "Searching knowledge base..." : "Working...";
          } else if (eventName === "token") {
            streamedText += String(parsed?.delta ?? "");
            statusEl.classList.remove("typing");
            renderFormattedText(statusEl, streamedText);
            messagesEl.scrollTop = messagesEl.scrollHeight;
          } else if (eventName === "done") {
            finalData = parsed as ChatResponse;
          }
        } catch {
          // ignore malformed SSE frame
        }
      }
    }

    return finalData || "fallback";
  }

  async function sendText(text: string) {
    chipsEl.innerHTML = "";
    sendBtn.disabled = true;
    addMessage("user", text);

    const typingEl = document.createElement("div");
    typingEl.className = "msg bot typing";
    typingEl.textContent = "Thinking...";
    messagesEl.appendChild(typingEl);
    messagesEl.scrollTop = messagesEl.scrollHeight;

    const payload = {
      text,
      external_user_id: visitorId,
      conversation_id: conversationId,
      source_tag: window.location.pathname,
    };

    try {
      const streamed = await tryStreamChat(payload, typingEl);
      if (streamed === "rate_limited") {
        typingEl.remove();
        addMessage("bot", "You are sending messages too quickly. Please wait a moment.");
        return;
      }
      if (streamed === "error") {
        typingEl.remove();
        addMessage("bot", "Sorry, I could not process that right now. Please try again.");
        return;
      }

      let data: ChatResponse;
      if (streamed === "fallback") {
        const res = await fetch(`${apiBase}/api/v1/widget/chat`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${widgetToken}`,
          },
          body: JSON.stringify(payload),
        });
        typingEl.remove();
        if (res.status === 429) {
          addMessage("bot", "You are sending messages too quickly. Please wait a moment.");
          return;
        }
        if (!res.ok) {
          addMessage("bot", "Sorry, I could not process that right now. Please try again.");
          return;
        }
        data = (await res.json()) as ChatResponse;
      } else {
        typingEl.remove();
        data = streamed;
      }

      conversationId = data.conversation_id;
      sessionStorage.setItem(convKey, conversationId);
      addMessage("bot", data.answer, data.citations || [], data.tool_calls || []);
    } catch {
      typingEl.remove();
      addMessage("bot", "Connection error. Please check your internet and try again.");
    } finally {
      sendBtn.disabled = false;
      input.focus();
    }
  }

  launcher.addEventListener("click", () => panel.classList.toggle("open"));
  closeBtn.addEventListener("click", () => panel.classList.remove("open"));

  fetch(`${apiBase}/api/v1/widget/config`, {
    headers: { Authorization: `Bearer ${widgetToken}` },
  })
    .then((r) => (r.ok ? r.json() : null))
    .then((cfg: WidgetConfig | null) => {
      if (!cfg) return;
      titleSpan.textContent = cfg.name;
      if (cfg.branding_json?.primary_color) {
        host.style.setProperty("--aabe-primary", cfg.branding_json.primary_color);
      }
      addMessage(
        "bot",
        cfg.branding_json?.greeting || `Hi! Welcome to ${cfg.name}. How can I help?`
      );

      const prompts = cfg.branding_json?.starter_prompts || [
        "Pricing & Services",
        "Timings & Location",
        "Book an Appointment",
      ];
      for (const label of prompts.slice(0, 4)) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "chip";
        chip.textContent = label;
        chip.addEventListener("click", () => void sendText(label));
        chipsEl.appendChild(chip);
      }
    })
    .catch(() => addMessage("bot", "Hi! How can I help you today?"));

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    await sendText(text);
  });
})();
