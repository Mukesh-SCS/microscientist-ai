import { useEffect, useRef, useState } from "react";
import { DEMO_MODE } from "./config";
import { clearJudgeAccessToken, getJudgeAccessToken, setJudgeAccessToken } from "./judgeAuth";
import { studioFetch } from "./studioFetch";
import type { ChatMsg, ToolEvent } from "../App";

const labels = {
  offline: "Offline assistant",
  disabled: "Claude disabled by administrator",
  locked: "Claude available — unlock required",
  connected: "Claude connected",
  busy: "Investigation in progress",
  budget: "Budget exhausted",
  database: "Database unavailable",
  expired: "Authentication expired",
  provider: "Provider unavailable",
};

type Status = {
  provider?: string;
  ai_offline_forced: boolean;
  public_claude_enabled: boolean;
  judge_token_configured: boolean;
  judge_authenticated: boolean;
  claude_ready: boolean;
  claude_configured: boolean;
  postgres_ready_for_claude: boolean;
  budget_exhausted: boolean;
  default_model?: string;
  approved_models?: string[];
};

function availability(s: Status | null): keyof typeof labels {
  if (DEMO_MODE || !s) return "offline";
  if (!s.public_claude_enabled || s.ai_offline_forced || !s.judge_token_configured) return "disabled";
  if (!s.postgres_ready_for_claude) return "database";
  if (s.budget_exhausted) return "budget";
  if (!s.claude_ready || !s.claude_configured) return "provider";
  return s.judge_authenticated && getJudgeAccessToken() ? "connected" : "locked";
}

type Investigation = { id: string; sid: string; ctrl: AbortController };

export function useAiSession(context: string) {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [notice, setNotice] = useState<keyof typeof labels | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [changing, setChanging] = useState(false);
  const [forceOffline, setForceOffline] = useState(false);
  const [msgs, setMsgs] = useState<ChatMsg[]>([]);
  const [tools, setTools] = useState<ToolEvent[]>([]);
  const [streamText, setStreamText] = useState("");
  const active = useRef<Investigation | null>(null);
  const generation = useRef(0);
  const state = availability(status);
  const unlocked = state === "connected";
  const label = labels[busy ? "busy" : notice ?? (unlocked && forceOffline ? "offline" : state)];

  function clearChat() {
    setMsgs([]);
    setTools([]);
    setStreamText("");
  }

  function cancel() {
    const job = active.current;
    if (!job) return;
    active.current = null;
    job.ctrl.abort();
    setBusy(false);
    setStreamText("");
    if (!DEMO_MODE) void studioFetch("/api/agent/cancel", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ request_id: job.id, session_id: job.sid }),
    }).catch(() => undefined);
  }

  async function check(sid: string): Promise<Status> {
    const r = await studioFetch("/api/agent/status", {
      cache: "no-store", headers: { "X-Studio-Session": sid },
    });
    if (!r.ok) throw r.status;
    return r.json();
  }

  // Rotate only through the server. Never repeat an investigation during recovery.
  async function rotate(code?: string, message: string | null = null, expired = false) {
    const version = ++generation.current;
    cancel();
    clearChat();
    setChanging(true);
    setStatus(null);
    setSessionId(null);
    setNotice(expired ? "expired" : null);
    setErr(message);
    setForceOffline(false);
    if (sessionId && getJudgeAccessToken()) {
      void studioFetch("/api/auth/lock-claude", {
        method: "POST", headers: { "X-Studio-Session": sessionId },
      }).catch(() => undefined);
    }
    clearJudgeAccessToken();
    try {
      if (DEMO_MODE) {
        setSessionId(crypto.randomUUID());
        return;
      }
      if (code) {
        const r = await studioFetch("/api/auth/unlock-claude", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ access_code: code }),
        });
        if (!r.ok || !(await r.json()).unlocked) throw r.status;
        if (version !== generation.current) return;
        setJudgeAccessToken(code);
      }
      const r = await studioFetch("/api/agent/session", { method: "POST" });
      if (!r.ok) throw r.status;
      const sid = (await r.json()).session_id;
      if (version !== generation.current) return;
      if (!sid) throw 410;
      if (!code) setSessionId(sid);
      const fresh = await check(sid);
      if (version !== generation.current) return;
      if (code && availability(fresh) !== "connected") throw 403;
      setSessionId(sid);
      setStatus(fresh);
      if (availability(fresh) !== "locked") setNotice(null);
    } catch (reason) {
      if (version !== generation.current) return;
      if (code) {
        clearJudgeAccessToken();
        return void rotate(undefined, reason === 401 ? "Access code rejected. Check your judge credential."
          : reason === 429 ? "Too many attempts. Wait before unlocking again."
          : "Claude could not be verified. Continue with the offline assistant.");
      }
      setErr("Studio could not verify your session. Reconnect before asking another question.");
    } finally {
      if (version === generation.current) setChanging(false);
    }
  }

  function failure(reason: unknown) {
    if (reason === 401 || reason === 403 || reason === 410) {
      const expired = Boolean(getJudgeAccessToken()) && reason !== 410;
      void rotate(undefined, expired
        ? "Authentication expired. Unlock again or continue offline. Your question was not repeated."
        : "Session expired. A new offline session has been requested. Submit your question again when ready.", expired);
      return;
    }
    setStreamText("");
    if (reason === 429 || reason === "concurrent_limit") {
      setErr("Claude is busy or rate limited. Wait before starting another investigation.");
      return;
    }
    const budget = reason === 402 || /budget|spend|usage_limit/.test(String(reason));
    const database = reason === 503 || /ledger|postgres/.test(String(reason));
    setNotice(budget ? "budget" : database ? "database" : "provider");
    setForceOffline(true);
    setErr("Investigation interrupted. No automatic retry was made. Continue offline or reconnect.");
  }

  useEffect(() => {
    void rotate();
    return () => { generation.current++; clearJudgeAccessToken(); };
  }, []);

  useEffect(() => {
    cancel();
    clearChat();
  }, [context]);

  useEffect(() => {
    if (DEMO_MODE || !sessionId || changing) return;
    let disposed = false;
    const version = generation.current;
    async function refresh() {
      if (active.current || !sessionId || document.hidden) return;
      const fresh = await check(sessionId).catch((reason: unknown) => reason instanceof Error ? 503 : Number(reason));
      if (disposed || version !== generation.current || active.current) return;
      if (typeof fresh === "number") {
        if ([401, 403, 410].includes(fresh)) failure(fresh);
        else void rotate(undefined, "Connection lost. Reconnect to verify your session.");
      } else if (getJudgeAccessToken() && availability(fresh) !== "connected") {
        void rotate(undefined, "Claude is locked. Continue offline.", !fresh.judge_authenticated);
      } else {
        setStatus(fresh);
      }
    }
    const timer = window.setInterval(refresh, 60000);
    window.addEventListener("focus", refresh);
    return () => {
      disposed = true;
      window.clearInterval(timer);
      window.removeEventListener("focus", refresh);
    };
  }, [sessionId, changing]);

  function begin() {
    if (active.current || !sessionId || changing) return;
    const job = { id: crypto.randomUUID(), sid: sessionId, ctrl: new AbortController() };
    active.current = job;
    setBusy(true);
    setErr(null);
    return job;
  }

  async function verify(job: Investigation) {
    if (!unlocked || forceOffline || notice) return false;
    const fresh = await check(job.sid);
    if (active.current !== job) throw 410;
    setStatus(fresh);
    if (fresh.budget_exhausted) throw 402;
    if (!fresh.postgres_ready_for_claude) throw 503;
    if (availability(fresh) !== "connected") throw 403;
    return true;
  }

  function finish(job: Investigation) {
    if (active.current !== job) return;
    active.current = null;
    setBusy(false);
  }

  return { sessionId, status, label, unlocked, busy, changing, forceOffline, setForceOffline,
    canUnlock: state === "locked", rotate, begin, verify, finish, cancel, failure,
    err, setErr, msgs, setMsgs, tools, setTools, streamText, setStreamText };
}
