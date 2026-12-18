// Lightweight typed fetch wrapper for Wisp FastAPI backend

const TOKEN_STORAGE_KEY = "aabe_operator_jwt";

export function getStoredToken(): string | null {
  return sessionStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) {
    sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
  } else {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  onUnauthorized?: () => void
): Promise<T> {
  const token = getStoredToken();
  const headers = new Headers(options.headers || {});
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(options.body instanceof FormData) && options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(path, { ...options, headers });
  if (res.status === 401 && onUnauthorized) {
    setStoredToken(null);
    onUnauthorized();
  }
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (typeof errBody?.detail === "string") {
        msg = errBody.detail;
      } else if (Array.isArray(errBody?.detail)) {
        msg = errBody.detail.map((d: { msg?: string }) => d.msg || "Validation error").join("; ");
      }
    } catch {
      // ignore non-JSON error bodies
    }
    throw new ApiError(res.status, msg);
  }

  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

export async function streamSsePost<TDone>(
  path: string,
  body: unknown,
  handlers: {
    onStep?: (step: Record<string, unknown>) => void;
    onToken?: (delta: string) => void;
    onDone?: (payload: TDone) => void;
  },
  onUnauthorized?: () => void
): Promise<TDone | null> {
  const token = getStoredToken();
  const headers = new Headers({
    "Content-Type": "application/json",
    Accept: "text/event-stream",
  });
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  const res = await fetch(path, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
  });
  if (res.status === 401 && onUnauthorized) {
    setStoredToken(null);
    onUnauthorized();
  }
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (typeof errBody?.detail === "string") {
        msg = errBody.detail;
      }
    } catch {
      // ignore non-JSON error bodies
    }
    throw new ApiError(res.status, msg);
  }
  if (!res.body) {
    return null;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalPayload: TDone | null = null;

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
      const parsed = JSON.parse(dataLine);
      if (eventName === "step" && handlers.onStep) {
        handlers.onStep(parsed as Record<string, unknown>);
      } else if (eventName === "token" && handlers.onToken) {
        handlers.onToken(String(parsed?.delta ?? ""));
      } else if (eventName === "done") {
        finalPayload = parsed as TDone;
        handlers.onDone?.(finalPayload);
      }
    }
  }
  return finalPayload;
}
