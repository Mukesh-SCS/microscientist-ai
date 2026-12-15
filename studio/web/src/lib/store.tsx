import { DEMO_MODE } from "./config";
import { studioFetch } from "./studioFetch";
import { shortApiError } from "./utils";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

export type ReplayMode = "survey" | "locked" | "revealed";

export type WorkspaceState = {
  runId: string;
  setRunId: (id: string) => void;
  fieldId: string;
  setFieldId: (f: string) => void;
  policyId: string;
  setPolicyId: (p: string) => void;
  regionId: string | null;
  setRegionId: (id: string | null) => void;
  channelId: string;
  setChannelId: (c: string) => void;
  replayMode: ReplayMode;
  setReplayMode: (m: ReplayMode) => void;
  targetLockVerified: boolean;
  setTargetLockVerified: (v: boolean) => void;
  scientistOpen: boolean;
  setScientistOpen: (v: boolean) => void;
  /** Isolated server-owned conversation id (never the shared "studio" string). */
  agentSessionId: string | null;
  setAgentSessionId: (id: string | null) => void;
  /** @deprecated prefer regionId */
  rank: number | null;
  selectRegion: (regionId: string, rank?: number | null) => void;
  clearRegion: () => void;
  requestEpoch: number;
};

const Ctx = createContext<WorkspaceState | null>(null);

/** Legacy key that overrode the scientific default with stale historical runs. */
const LS_KEY_V1 = "msa_workspace_v1";
const LS_KEY = "msa_workspace_v2";
const CURRENT_DEFAULT_RUN = "v3_completion";
const HISTORY_RUNS = new Set(["v1_historical", "v2_correction", "v1_legacy_eval_dir"]);

type Prefs = {
  version: 2;
  channelId?: string;
  /** Only persisted when the user explicitly pins a historical study. */
  pinnedRunId?: string;
  scientistOpen?: boolean;
};

function loadPrefs(): Prefs {
  try {
    const raw = localStorage.getItem(LS_KEY);
    if (raw) {
      const p = JSON.parse(raw) as Prefs;
      if (p && p.version === 2) return p;
    }
  } catch {
    /* ignore */
  }
  // Migrate v1 → v2: drop sticky historical runId so users land on the comprehensive study.
  try {
    const legacy = JSON.parse(localStorage.getItem(LS_KEY_V1) || "{}") as {
      runId?: string;
      channelId?: string;
    };
    const migrated: Prefs = { version: 2, channelId: legacy.channelId };
    if (legacy.runId && !HISTORY_RUNS.has(legacy.runId) && legacy.runId !== "default") {
      // Non-history explicit choice — keep only if it is the current default family
      if (legacy.runId === CURRENT_DEFAULT_RUN) {
        migrated.pinnedRunId = undefined;
      }
    }
    localStorage.setItem(LS_KEY, JSON.stringify(migrated));
    localStorage.removeItem(LS_KEY_V1);
    return migrated;
  } catch {
    return { version: 2 };
  }
}

function savePrefs(patch: Partial<Prefs>) {
  const next = { ...loadPrefs(), version: 2 as const, ...patch };
  localStorage.setItem(LS_KEY, JSON.stringify(next));
}

export function WorkspaceProvider({
  children,
  defaultRunId = CURRENT_DEFAULT_RUN,
}: {
  children: ReactNode;
  defaultRunId?: string;
}) {
  const prefs = loadPrefs();
  const initialRun =
    !DEMO_MODE && prefs.pinnedRunId && HISTORY_RUNS.has(prefs.pinnedRunId)
      ? prefs.pinnedRunId
      : defaultRunId && defaultRunId !== "default"
        ? defaultRunId
        : CURRENT_DEFAULT_RUN;

  const [runId, setRunIdState] = useState(initialRun);

  useEffect(() => {
    // When server announces the current comprehensive default and user has not pinned history, follow it.
    if ((DEMO_MODE || !prefs.pinnedRunId) && defaultRunId && defaultRunId !== "default") {
      setRunIdState(defaultRunId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [defaultRunId]);

  // Connected Render defaults to synthetic until /api/health announces availability.
  // Never assume brass/polymer/wire imagery is mounted on public deployments.
  const [fieldId, setFieldIdState] = useState("synthetic_demo");
  const [policyId, setPolicyIdState] = useState("M2_reliability_fusion");
  const [regionId, setRegionId] = useState<string | null>(null);
  const [rank, setRank] = useState<number | null>(null);
  const [channelId, setChannelIdState] = useState(prefs.channelId || "se");
  const [replayMode, setReplayMode] = useState<ReplayMode>("survey");
  const [targetLockVerified, setTargetLockVerified] = useState(false);
  const [scientistOpen, setScientistOpenState] = useState(Boolean(prefs.scientistOpen));
  const [agentSessionId, setAgentSessionId] = useState<string | null>(null);
  const [requestEpoch, setEpoch] = useState(0);
  const bump = () => setEpoch((e) => e + 1);

  useEffect(() => {
    let cancelled = false;
    studioFetch("/api/agent/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ owner: "studio-ui" }),
    })
      .then(async (r) => {
        if (!r.ok) return null;
        return r.json() as Promise<{ session_id?: string }>;
      })
      .then((d) => {
        if (!cancelled && d?.session_id) setAgentSessionId(d.session_id);
      })
      .catch(() => {
        // Demo mode may return unavailable — mint a local id for request correlation only
        if (!cancelled) setAgentSessionId(crypto.randomUUID());
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const setRunId = useCallback((id: string) => {
    setRunIdState(id);
    setRegionId(null);
    setRank(null);
    setReplayMode("survey");
    setTargetLockVerified(false);
    bump();
    if (HISTORY_RUNS.has(id)) {
      savePrefs({ pinnedRunId: id });
    } else {
      savePrefs({ pinnedRunId: undefined });
    }
  }, []);

  const setFieldId = useCallback((f: string) => {
    setFieldIdState(f);
    setRegionId(null);
    setRank(null);
    setReplayMode("survey");
    setTargetLockVerified(false);
    bump();
  }, []);

  const setPolicyId = useCallback((p: string) => {
    setPolicyIdState(p);
    setRegionId(null);
    setRank(null);
    setReplayMode("survey");
    setTargetLockVerified(false);
    bump();
  }, []);

  const setChannelId = useCallback((c: string) => {
    setChannelIdState(c);
    savePrefs({ channelId: c });
  }, []);

  const setScientistOpen = useCallback((v: boolean) => {
    setScientistOpenState(v);
    savePrefs({ scientistOpen: v });
  }, []);

  const selectRegion = useCallback((id: string, r: number | null = null) => {
    setRegionId(id);
    if (r != null) setRank(r);
    else {
      const m = /:r(\d+)$/.exec(id);
      setRank(m ? Number(m[1]) : null);
    }
  }, []);

  const clearRegion = useCallback(() => {
    setRegionId(null);
    setRank(null);
  }, []);

  const value = useMemo(
    () => ({
      runId,
      setRunId,
      fieldId,
      setFieldId,
      policyId,
      setPolicyId,
      regionId,
      setRegionId,
      channelId,
      setChannelId,
      replayMode,
      setReplayMode,
      targetLockVerified,
      setTargetLockVerified,
      scientistOpen,
      setScientistOpen,
      agentSessionId,
      setAgentSessionId,
      rank,
      selectRegion,
      clearRegion,
      requestEpoch,
    }),
    [
      runId,
      setRunId,
      fieldId,
      setFieldId,
      policyId,
      setPolicyId,
      regionId,
      channelId,
      setChannelId,
      replayMode,
      targetLockVerified,
      scientistOpen,
      setScientistOpen,
      agentSessionId,
      rank,
      selectRegion,
      clearRegion,
      requestEpoch,
    ],
  );

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useWorkspace() {
  const v = useContext(Ctx);
  if (!v) throw new Error("WorkspaceProvider required");
  return v;
}

/** Fetch JSON with AbortController; ignores stale responses via epoch. */
export function useWorkspaceFetch<T>(
  pathBuilder: (ws: WorkspaceState) => string | null,
  depsExtra: unknown[] = [],
): { data: T | null; error: string | null; loading: boolean } {
  const ws = useWorkspace();
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const epochRef = useRef(ws.requestEpoch);

  useEffect(() => {
    const path = pathBuilder(ws);
    if (!path) {
      setData(null);
      setLoading(false);
      return;
    }
    const epoch = ws.requestEpoch;
    epochRef.current = epoch;
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    studioFetch(path, { signal: ctrl.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error(shortApiError(await r.text(), `HTTP ${r.status}`));
        return r.json() as Promise<T>;
      })
      .then((j) => {
        if (ctrl.signal.aborted || epochRef.current !== epoch) return;
        setData(j);
      })
      .catch((e: Error) => {
        if (e.name === "AbortError" || ctrl.signal.aborted) return;
        if (epochRef.current !== epoch) return;
        setError(e.message);
      })
      .finally(() => {
        if (epochRef.current === epoch) setLoading(false);
      });
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ws.runId, ws.fieldId, ws.policyId, ws.regionId, ws.requestEpoch, ...depsExtra]);

  return { data, error, loading };
}
