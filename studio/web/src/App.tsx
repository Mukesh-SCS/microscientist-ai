import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { NavLink, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import {
  Beaker,
  Binary,
  ClipboardList,
  FlaskConical,
  LayoutDashboard,
  MessageSquareText,
  Play,
  Settings,
  Sparkles,
  Target,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, cn, shortApiError } from "./lib/utils";
import { studioFetch, mediaUrl } from "./lib/studioFetch";
import { DEMO_MODE } from "./lib/config";
import { DEMO_BANNER, DEMO_K_CURVES } from "./demo/artifacts";
import { WorkspaceProvider, useWorkspace } from "./lib/store";
import { experimentLabel, fieldLabel, friendlyToolName, channelLabel, policyLabel } from "./lib/naming";
import { Badge, Button, Card, ErrorBanner, Stat } from "./components/ui";
import { MicroscopeViewer, type RoiBox } from "./components/MicroscopeViewer";
import {
  clearJudgeAccessToken,
  getJudgeAccessToken,
  setJudgeAccessToken,
} from "./lib/judgeAuth";

type Field = {
  id: string;
  label: string;
  has_bsd: boolean;
  registration: string;
  note: string;
  window_side_px: number;
  pitch_nm_approx: number;
  sync_navigation: boolean;
  synthetic?: boolean;
  available?: boolean;
  imagery_available?: boolean;
  measurements_enabled?: boolean;
  section?: string;
  unavailable_reason?: string | null;
  seed?: number;
  scenario?: string;
};

type Policy = {
  id: string;
  label: string;
  needs_bsd: boolean;
  method_note?: string;
  equivalent_to?: string;
  equivalent_ids?: string[];
};
type Experiment = {
  run_id: string;
  label: string;
  display_name?: string;
  status: string;
  scientific_status: string;
  default: boolean;
  history?: boolean;
  defect_warning?: boolean;
  known_limitations: string[];
  complete: boolean;
};

type Rec = {
  region_id: string;
  field: string;
  policy: string;
  rank: number;
  recommended_measurement: string;
  reliability_state: string;
  reason: string;
  potential_scientific_explanation: string;
  evidence_values: Record<string, number>;
  provenance?: string;
  limitations?: string;
  stage_coordinates_um: { stage_x_um: number; stage_y_um: number };
  window: { r0: number; c0: number; r1: number; c1: number; side_px: number; center_yx: number[] };
};

type Target = {
  rank: string;
  r0: string;
  c0: string;
  r1: string;
  c1: string;
  score: string;
  y: string;
  x: string;
  region_id?: string;
  r0_local?: string;
  c0_local?: string;
  r1_local?: string;
  c1_local?: string;
};

const NAV = [
  { to: "/", label: "Microscopy Workspace", icon: LayoutDashboard },
  { to: "/datasets", label: "Specimen Library", icon: Binary },
  { to: "/discovery", label: "Feature Discovery", icon: Sparkles },
  { to: "/planner", label: "Measurement Planning", icon: Target },
  { to: "/evaluation", label: "Scientific Evaluation", icon: FlaskConical },
  { to: "/replay", label: "Experiment Replay", icon: Play },
  { to: "/scientist", label: "AI Scientist", icon: MessageSquareText },
  { to: "/reports", label: "Scientific Reports", icon: ClipboardList },
  { to: "/settings", label: "Settings", icon: Settings },
];

function runQ(runId: string) {
  return runId && runId !== "default" ? `&run_id=${encodeURIComponent(runId)}` : "";
}

function Shell({
  children,
  fields,
  policies,
  experiments,
}: {
  children: ReactNode;
  fields: Field[];
  policies: Policy[];
  experiments: Experiment[];
}) {
  const ws = useWorkspace();
  const location = useLocation();
  const [aiOk, setAiOk] = useState(false);
  useEffect(() => {
    studioFetch("/api/agent/status")
      .then((r) => r.json())
      .then((s) => setAiOk(Boolean(s.claude_configured)))
      .catch(() => setAiOk(false));
  }, []);
  // Auto-close the side panel when opening the dedicated AI Scientist page
  useEffect(() => {
    if (location.pathname === "/scientist" && ws.scientistOpen) {
      ws.setScientistOpen(false);
    }
  }, [location.pathname]);

  const activeField = fields.find(f => f.id === ws.fieldId);
  // Prefer an available workspace specimen when the current selection lacks imagery
  useEffect(() => {
    if (!fields.length) return;
    const current = fields.find((f) => f.id === ws.fieldId);
    if (current && current.available !== false && current.imagery_available !== false) return;
    const fallback =
      fields.find((f) => f.id === "synthetic_demo" && f.available !== false) ||
      fields.find((f) => f.synthetic && f.available !== false) ||
      fields.find((f) => f.available !== false);
    if (fallback && fallback.id !== ws.fieldId) ws.setFieldId(fallback.id);
  }, [fields, ws.fieldId]);
  const visiblePolicies = DEMO_MODE && activeField
    ? policies.filter(p => p.id === (activeField.has_bsd ? "M2_reliability_fusion" : "B4_se_contrast"))
    : policies.filter(p => !p.needs_bsd || activeField?.has_bsd !== false);
  useEffect(() => {
    if (visiblePolicies.length && !visiblePolicies.some(p => p.id === ws.policyId)) ws.setPolicyId(visiblePolicies[0].id);
  }, [ws.fieldId, ws.policyId, policies, fields]);
  const current = experiments.filter((e) => !e.history);
  const history = experiments.filter((e) => e.history);
  const activeExp = experiments.find((e) => e.run_id === ws.runId);
  const activeReg = fields.find((f) => f.id === ws.fieldId)?.registration || (activeField?.synthetic ? "SYNTHETIC_KNOWN" : "LIMITED");
  const regTone = activeReg === "LIMITED" ? "warn" : "ok";
  const isSyntheticActive = Boolean(activeField?.synthetic || (ws.fieldId || "").startsWith("synth") || ws.fieldId === "synthetic_demo");

  return (
    <div className="flex h-full min-h-0">
      <aside className="flex w-14 xl:w-56 shrink-0 flex-col border-r border-line bg-panel">
        <div className="border-b border-line px-3 py-3">
          <div className="flex items-center gap-2">
            <Beaker className="h-4 w-4 text-accent" />
            <div>
              <div className="hidden xl:block text-sm font-semibold tracking-tight">MicroScientist</div>
              <div className="hidden xl:block text-[10px] leading-snug text-muted">Correlative Microscopy Studio</div>
            </div>
          </div>
        </div>
        <nav className="flex flex-1 flex-col gap-0.5 overflow-auto p-2">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              title={label}
              className={({ isActive }) =>
                cn(
                  "flex items-center gap-2 rounded-md px-2.5 py-1.5 text-[13px] text-muted hover:bg-panel-2 hover:text-ink",
                  isActive && "border border-line bg-panel-2 text-ink",
                )
              }
            >
              <Icon className="h-3.5 w-3.5 shrink-0" />
              <span className="hidden xl:inline leading-tight">{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="border-t border-line p-2">
          <Button
            variant={ws.scientistOpen ? "accent" : "ghost"}
            className="w-full justify-start text-xs"
            onClick={() => ws.setScientistOpen(!ws.scientistOpen)}
          >
            <MessageSquareText className="mr-1.5 h-3.5 w-3.5" />
            <span className="hidden xl:inline">{ws.scientistOpen ? "Hide AI panel" : "Show AI panel"}</span>
          </Button>
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex flex-wrap items-center gap-3 border-b border-line bg-panel px-4 py-2.5">
          <div className="flex min-w-0 flex-1 flex-wrap items-end gap-3">
            <label className="block text-[10px] uppercase tracking-wide text-muted">
              Specimen
              <select
                className="mt-0.5 block min-w-[10rem] rounded border border-line bg-canvas px-2 py-1.5 text-xs text-ink"
                value={fields.some((f) => f.id === ws.fieldId) ? ws.fieldId : fields.find((f) => f.available !== false)?.id || fields[0]?.id || ""}
                disabled={!fields.length}
                onChange={(e) => ws.setFieldId(e.target.value)}
              >
                {fields.filter((f) => f.section !== "research_results").map((f) => (
                  <option key={f.id} value={f.id}>{f.label}</option>
                ))}
                {fields.some((f) => f.section === "research_results") && (
                  <optgroup label="Research Results (frozen)">
                    {fields.filter((f) => f.section === "research_results").map((f) => (
                      <option key={f.id} value={f.id} disabled={f.available === false}>
                        {f.label}{f.available === false ? " — imagery unavailable" : ""}
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
            </label>
            <label className="block text-[10px] uppercase tracking-wide text-muted">
              Selection method
              <select
                className="mt-0.5 block min-w-[14rem] rounded border border-line bg-canvas px-2 py-1.5 text-xs text-ink"
                value={visiblePolicies.some((p) => p.id === ws.policyId) ? ws.policyId : ""}
                disabled={!visiblePolicies.length}
                onChange={(e) => ws.setPolicyId(e.target.value)}
              >
                {visiblePolicies.map((p) => (
                  <option key={p.id} value={p.id}>{p.label}</option>
                ))}
              </select>
            </label>
            <label className="block text-[10px] uppercase tracking-wide text-muted">
              Experiment
              <select
                className="mt-0.5 block min-w-[14rem] rounded border border-line bg-canvas px-2 py-1.5 text-xs text-ink"
                value={isSyntheticActive ? "synthetic_demo" : (experiments.some((e) => e.run_id === ws.runId) ? ws.runId : experiments.find((e) => e.default)?.run_id || "")}
                disabled={!experiments.length && !isSyntheticActive}
                onChange={(e) => {
                  if (e.target.value === "synthetic_demo") return;
                  ws.setRunId(e.target.value);
                }}
              >
                {isSyntheticActive && (
                  <optgroup label="Interactive demonstration">
                    <option value="synthetic_demo">Synthetic World Demonstration</option>
                  </optgroup>
                )}
                <optgroup label="Current">
                  {current.map((e) => (
                    <option key={e.run_id} value={e.run_id}>{e.display_name || e.label}</option>
                  ))}
                </optgroup>
                <optgroup label="Experiment History">
                  {history.map((e) => (
                    <option key={e.run_id} value={e.run_id}>
                      {(e.display_name || e.label) + (e.defect_warning ? " — defect flagged" : "")}
                    </option>
                  ))}
                </optgroup>
              </select>
            </label>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {aiOk && <span className="text-[11px] text-accent">Claude connected</span>}
            <Badge tone={regTone}>
              Registration {activeReg}
              {activeReg === "SYNTHETIC_KNOWN" ? " · not instrument-validated" : ""}
            </Badge>
          </div>
        </header>
        {DEMO_MODE && (
          <div className="border-b border-accent/30 bg-accent/10 px-4 py-1.5 text-[11px] text-ink">
            {DEMO_BANNER}
          </div>
        )}
        {(activeExp?.defect_warning || activeExp?.history) && (
          <div className="border-b border-warn/40 bg-warn/10 px-4 py-1.5 text-[11px] text-warn">
            Viewing historical experiment{activeExp.defect_warning ? " with a flagged implementation defect" : ""}.
            Prefer Comprehensive Measurement Study for current scientific conclusions.
          </div>
        )}
        <div className="flex min-h-0 flex-1">
          <main className="min-h-0 min-w-0 flex-1 overflow-auto p-3">{children}</main>
          {/* Hide the side AI panel on the dedicated /scientist page to avoid a duplicate conversation UI */}
          {ws.scientistOpen && location.pathname !== "/scientist" && (
            <aside className="hidden w-[clamp(17rem,22vw,24rem)] shrink-0 overflow-auto border-l border-line bg-panel lg:block">
              <ScientistPanel compact />
            </aside>
          )}
        </div>
      </div>
    </div>
  );
}

function useFieldMeta(fields: Field[]) {
  const { fieldId } = useWorkspace();
  return fields.find((f) => f.id === fieldId);
}

function usePlannerData() {
  const ws = useWorkspace();
  const [recs, setRecs] = useState<Rec[]>([]);
  const [targets, setTargets] = useState<Target[]>([]);
  const [plannerMeta, setPlannerMeta] = useState<{
    requested_K?: number;
    selected_targets?: number;
    available_targets?: number;
    registration?: string;
    run_id?: string;
  }>({});
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const ctrl = new AbortController();
    const epoch = ws.requestEpoch;
    setLoading(true);
    setError(null);
    setRecs([]);
    setTargets([]);
    setPlannerMeta({});
    const q = `field=${ws.fieldId}&policy=${ws.policyId}${runQ(ws.runId)}`;
    Promise.all([
      studioFetch(`/api/planner/recommendations?${q}&limit=20`, { signal: ctrl.signal }).then(async (r) => {
        if (!r.ok) throw new Error(shortApiError(await r.text(), "Recommendations unavailable"));
        return r.json() as Promise<Rec[]>;
      }),
      studioFetch(`/api/planner/targets?${q}`, { signal: ctrl.signal }).then(async (r) => {
        if (!r.ok) throw new Error(shortApiError(await r.text(), "Targets unavailable"));
        return r.json() as Promise<{
          status: string;
          targets: Target[];
          reason?: string;
          run_id?: string;
          K?: number;
          requested_measurements?: number;
          selected_targets?: number;
          available_targets?: number;
        }>;
      }),
    ])
      .then(([r, tpack]) => {
        if (ctrl.signal.aborted || epoch !== ws.requestEpoch) return;
        const rows = tpack.targets || [];
        setRecs(Array.isArray(r) ? r : []);
        setTargets(rows);
        setPlannerMeta({
          requested_K: Number(tpack.requested_measurements ?? tpack.K ?? 5),
          selected_targets: Number(tpack.selected_targets ?? rows.length),
          available_targets: Number(tpack.available_targets ?? rows.length),
          run_id: tpack.run_id,
        });
        if (tpack.status === "unavailable" || (!r.length && !rows.length)) {
          setError(tpack.reason || "No locked targets for this field/policy.");
        }
      })
      .catch((e: Error) => {
        if (e.name === "AbortError" || ctrl.signal.aborted) return;
        if (epoch !== ws.requestEpoch) return;
        setError(shortApiError(e.message));
      })
      .finally(() => {
        if (!ctrl.signal.aborted && epoch === ws.requestEpoch) setLoading(false);
      });
    return () => ctrl.abort();
  }, [ws.fieldId, ws.policyId, ws.runId, ws.requestEpoch]);

  const rois: RoiBox[] = useMemo(
    () =>
      targets.map((t) => ({
        rank: Number(t.rank),
        r0: Number(t.r0),
        c0: Number(t.c0),
        r1: Number(t.r1),
        c1: Number(t.c1),
        region_id: t.region_id || `${ws.fieldId}:${ws.policyId}:r${t.rank}`,
      })),
    [targets, ws.fieldId, ws.policyId],
  );

  const selectRank = (rank: number) => {
    const rec = recs.find((r) => r.rank === rank);
    const t = targets.find((x) => Number(x.rank) === rank);
    const id = rec?.region_id || t?.region_id || `${ws.fieldId}:${ws.policyId}:r${rank}`;
    ws.selectRegion(id, rank);
  };

  const active =
    recs.find((r) => r.region_id === ws.regionId) ||
    recs.find((r) => r.rank === ws.rank) ||
    recs[0];

  return { recs, targets, rois, error, loading, selectRank, active, plannerMeta };
}

function useSurveyGeometry(fieldId: string) {
  const [value, setValue] = useState<{field: string; height: number; width: number; pitch: number; rowOffset: number; colOffset: number} | null>(null);
  useEffect(() => {
    const ctrl = new AbortController();
    setValue(null);
    api<{displayed_shape_yx: number[]; pitch_x_um: number; native_row_offset?: number; native_col_offset?: number}>(`/api/preview/${fieldId}/se/meta`, {signal: ctrl.signal}).then(meta => {
      if (!ctrl.signal.aborted && meta.displayed_shape_yx?.length === 2) setValue({field: fieldId, height: meta.displayed_shape_yx[0], width: meta.displayed_shape_yx[1], pitch: meta.pitch_x_um, rowOffset: meta.native_row_offset || 0, colOffset: meta.native_col_offset || 0});
    }).catch(() => undefined);
    return () => ctrl.abort();
  }, [fieldId]);
  return value?.field === fieldId ? value : null;
}

function WorkspacePage({ fields }: { fields: Field[] }) {
  const ws = useWorkspace();
  const meta = useFieldMeta(fields);
  const { recs, targets, rois, error, loading, selectRank, active, plannerMeta } = usePlannerData();
  const [summary, setSummary] = useState<{ materials: number; measurement_budget_K: number; registration: string; run_id?: string } | null>(null);
  const [evidenceOpen, setEvidenceOpen] = useState(true);

  useEffect(() => {
    const ctrl = new AbortController();
    studioFetch(`/api/results/summary?run_id=${encodeURIComponent(ws.runId)}`, { signal: ctrl.signal })
      .then((r) => r.json())
      .then(setSummary)
      .catch(() => undefined);
    return () => ctrl.abort();
  }, [ws.runId]);

  useEffect(() => {
    if ((ws.channelId === "gmag" || ws.channelId === "qsum") && !meta?.has_bsd) {
      ws.setChannelId("se");
    }
  }, [meta, ws]);

  const hideRef = ws.replayMode === "survey" || ws.replayMode === "locked";
  const modality = hideRef && ws.channelId === "afm" ? "se" : ws.channelId;
  const isSyntheticField = ws.fieldId === "synthetic_demo" || ws.fieldId.startsWith("synth_");
  const selectedK = plannerMeta.selected_targets ?? targets.length;
  const requestedK = plannerMeta.requested_K ?? summary?.measurement_budget_K ?? 5;
  const kBadge = selectedK < requestedK ? `K=${selectedK}/${requestedK}` : `K=${selectedK || requestedK}`;
  const registrationLabel = meta?.registration ?? (isSyntheticField ? "SYNTHETIC_KNOWN" : "LIMITED");
  const geometry = useSurveyGeometry(ws.fieldId);
  const arrayHint = geometry ?? undefined;
  const showRois = modality === "se" || (isSyntheticField && modality !== "afm");
  const overlayRois = showRois
    ? rois.map((r, i) => {
        const t = targets[i];
        const local = t?.r0_local != null;
        const rowOff = geometry?.rowOffset ?? 0;
        return local
          ? {
              rank: r.rank,
              region_id: r.region_id,
              r0: Number(t!.r0_local),
              c0: Number(t!.c0_local),
              r1: Number(t!.r1_local),
              c1: Number(t!.c1_local),
            }
          : { ...r, r0: r.r0 - rowOff, r1: r.r1 - rowOff, c0: r.c0 - (geometry?.colOffset ?? 0), c1: r.c1 - (geometry?.colOffset ?? 0) };
      })
    : [];

  const imageryUnavailable = meta && meta.available === false;

  return (
    <div className="space-y-3">
      <ErrorBanner message={error} />
      {imageryUnavailable && (
        <div className="rounded border border-line bg-panel-2 p-3 text-sm text-muted">
          <p className="font-medium text-ink">Imagery unavailable on this deployment</p>
          <p className="mt-1">{meta?.unavailable_reason || "Private sponsor imagery is not mounted. Frozen evaluation tables remain under Research Results / Scientific Evaluation."}</p>
          <p className="mt-2 text-xs">Select a synthetic specimen in the workspace to run live survey previews and adaptive measurement. Synthetic imagery is never substituted for sponsor data.</p>
        </div>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="text-lg font-semibold">{meta?.label}</h2>
        <Badge>{meta?.note}</Badge>
        {meta?.seed != null && <Badge tone="ok">seed {meta.seed}</Badge>}
        <div className="ml-auto flex gap-1">
          {(["se", "gmag", "qsum", "afm"] as const).map((m) => {
            const noBsd = (m === "gmag" || m === "qsum") && !meta?.has_bsd;
            const afmHeld = m === "afm" && hideRef;
            const disabled = imageryUnavailable || noBsd || afmHeld || meta?.measurements_enabled === false;
            const title = imageryUnavailable
              ? "Imagery unavailable"
              : noBsd
              ? "BSD unavailable for this specimen"
              : afmHeld
                ? "AFM held out until measurement lock → reveal (survey isolation)"
                : m.toUpperCase();
            return (
              <Button
                key={m}
                variant={modality === m ? "accent" : "ghost"}
                disabled={disabled}
                title={title}
                onClick={() => ws.setChannelId(m)}
              >
                {m.toUpperCase()}
              </Button>
            );
          })}
          <Button variant="ghost" disabled title="EDS quantitative proxy NA">
            EDS NA
          </Button>
        </div>
      </div>

      <div className={cn("grid gap-3", evidenceOpen ? "xl:grid-cols-[minmax(0,2fr)_minmax(18rem,0.9fr)]" : "grid-cols-1")}>
        {imageryUnavailable ? (
          <div className="flex min-h-[20rem] items-center justify-center rounded border border-dashed border-line bg-canvas p-6 text-center text-sm text-muted">
            No microscopy panel for unavailable real imagery. Choose an approved synthetic specimen to continue.
          </div>
        ) : (
        <MicroscopeViewer
          title={`${channelLabel(modality)} · select region`}
          src={mediaUrl(`/api/preview/${ws.fieldId}/${modality}${modality === "afm" && ws.agentSessionId ? `?session_id=${encodeURIComponent(ws.agentSessionId)}` : ""}`)}
          badge={modality === "afm" ? "Scoring channel" : "Survey"}
          caption={
            modality === "afm"
              ? "AFM after target lock. Overlay omitted (different native grid)."
              : modality !== "se" && !isSyntheticField
                ? "Survey overlay omitted: cross-channel placement is not certified."
                : isSyntheticField
                  ? "Synthetic survey coordinates · known generator geometry (not instrument-validated registration)."
                  : "Survey pixel coordinates. Sync navigation disabled while registration is LIMITED."
          }
          rois={overlayRois}
          activeRank={ws.rank}
          onSelectRoi={selectRank}
          arrayHint={modality === "afm" ? undefined : arrayHint}
          pitchUm={modality === "se" || isSyntheticField && modality !== "afm" ? geometry?.pitch : undefined}
          syncDisabled
        />
        )}

        <Card
          title="Evidence inspector"
          action={
            <div className="flex items-center gap-2">
              <Badge tone="ok">{kBadge}</Badge>
              <Button type="button" variant="ghost" onClick={() => setEvidenceOpen((v) => !v)}>
                {evidenceOpen ? "Collapse" : "Expand"}
              </Button>
            </div>
          }
        >
          {!evidenceOpen && <p className="p-3 text-xs text-muted">Collapsed — expand to inspect ROI evidence.</p>}
          {evidenceOpen && loading && <p className="p-3 text-sm text-muted">Loading locked recommendations…</p>}
          {evidenceOpen && !loading && active && (
            <div className="space-y-2 p-3 text-xs">
              <div className="flex flex-wrap gap-1">
                {recs.map((r) => (
                  <Button
                    key={r.region_id}
                    variant={ws.regionId === r.region_id || (!ws.regionId && r.rank === active.rank) ? "accent" : "ghost"}
                    onClick={() => selectRank(r.rank)}
                  >
                    ROI {r.rank}
                  </Button>
                ))}
              </div>
              <p className="font-medium text-sm">Region {active.rank} · {policyLabel(active.policy || ws.policyId)}</p>
              <p>
                <span className="text-muted">Stage µm</span>{" "}
                {active.stage_coordinates_um
                  ? `${active.stage_coordinates_um.stage_x_um.toFixed(3)}, ${active.stage_coordinates_um.stage_y_um.toFixed(3)}`
                  : "—"}
              </p>
              <p>
                <span className="text-muted">Window</span>{" "}
                {active.window
                  ? `[${active.window.r0}:${active.window.r1}, ${active.window.c0}:${active.window.c1}]`
                  : "—"}
              </p>
              <p>
                <span className="text-muted">Follow-up</span>{" "}
                <span className="text-accent">{active.recommended_measurement}</span> · {active.reliability_state}
              </p>
              <p className="text-muted">Hypothesis: {active.potential_scientific_explanation}</p>
              <p>{active.reason}</p>
              <div className="grid grid-cols-2 gap-1 rounded border border-line p-2">
                {Object.entries(active.evidence_values || {}).map(([k, v]) => (
                  <div key={k}>{k}: {Number(v).toFixed(3)}</div>
                ))}
              </div>
              <details className="text-[11px] text-muted"><summary className="cursor-pointer">Scientific provenance and limitations</summary><p className="break-all mt-1">{active.region_id}</p><p>{active.provenance} · {active.limitations}</p></details>
            </div>
          )}
        </Card>
      </div>

      <div className="grid gap-2 sm:grid-cols-3">
        <Stat label="Experiment" value={isSyntheticField ? "Synthetic World Demonstration" : experimentLabel(summary?.run_id ?? ws.runId)} />
        <Stat label="Measurement budget" value={`${selectedK || 0} selected · ${requestedK} requested`} />
        <Stat
          label="Registration"
          value={registrationLabel}
          hint={
            registrationLabel === "SYNTHETIC_KNOWN"
              ? "Known generator geometry — not validated instrument registration"
              : DEMO_MODE
                ? "Synthetic demonstration"
                : "Not certified"
          }
        />
      </div>
    </div>
  );
}

async function downloadPlanner(path: string, name: string) {
  const response = await studioFetch(path);
  if (!response.ok) throw new Error(shortApiError(await response.text()));
  const url = URL.createObjectURL(await response.blob());
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function PlannerPage() {
  const ws = useWorkspace();
  const { recs, targets, error, loading, selectRank, active } = usePlannerData();
  const [compare, setCompare] = useState<Record<string, string>[]>([]);

  useEffect(() => {
    const ctrl = new AbortController();
    studioFetch(`/api/results/baseline?field=${ws.fieldId}${runQ(ws.runId)}`, { signal: ctrl.signal })
      .then((r) => r.json())
      .then(setCompare)
      .catch(() => setCompare([]));
    return () => ctrl.abort();
  }, [ws.fieldId, ws.runId]);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold">Measurement planner</h2>
          <p className="text-xs text-muted">Locked windows · selection separate from modality hypotheses</p>
        </div>
        <div className="flex gap-2">
          <Button onClick={() => void downloadPlanner(`/api/planner/export?field=${ws.fieldId}&policy=${ws.policyId}&fmt=json${runQ(ws.runId)}`, `${ws.fieldId}-targets.json`).catch(e => window.alert(e.message))}>Export JSON</Button>
          <Button onClick={() => void downloadPlanner(`/api/planner/export?field=${ws.fieldId}&policy=${ws.policyId}&fmt=csv${runQ(ws.runId)}`, `${ws.fieldId}-targets.csv`).catch(e => window.alert(e.message))}>Export CSV</Button>
        </div>
      </div>
      <ErrorBanner message={error} />
      <div className="grid gap-3 lg:grid-cols-2">
        <Card title={`Locked windows · ${policyLabel(ws.policyId)}`}>
          {loading ? <p className="p-3 text-sm text-muted">Loading…</p> : (
            <div className="max-h-[420px] overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-panel text-muted">
                  <tr>
                    <th className="px-2 py-1">ROI</th>
                    <th className="px-2 py-1">Window</th>
                    <th className="px-2 py-1">Score</th>
                    <th className="px-2 py-1">Modality*</th>
                  </tr>
                </thead>
                <tbody>
                  {targets.map((t) => {
                    const rec = recs.find((r) => r.rank === Number(t.rank));
                    const rid = t.region_id || `${ws.fieldId}:${ws.policyId}:r${t.rank}`;
                    return (
                      <tr
                        key={rid}
                        className={cn("cursor-pointer border-t border-line hover:bg-panel-2", ws.regionId === rid && "bg-panel-2")}
                        onClick={() => selectRank(Number(t.rank))}
                      >
                        <td className="px-2 py-1.5 font-medium">{t.rank}</td>
                        <td className="px-2 py-1.5 text-muted">[{t.r0}:{t.r1},{t.c0}:{t.c1}]</td>
                        <td className="px-2 py-1.5">{t.score === "nan" ? "—" : Number(t.score).toFixed(4)}</td>
                        <td className="px-2 py-1.5 text-accent">{rec?.recommended_measurement ?? "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <p className="px-2 py-2 text-[10px] text-muted">* Post-selection hypothesis — not used for ranking.</p>
            </div>
          )}
        </Card>
        <Card title="Selected ROI detail">
          {active ? (
            <div className="space-y-2 p-3 text-xs">
              <p className="font-medium">{active.region_id}</p>
              <p>
                Stage:{" "}
                {active.stage_coordinates_um
                  ? `${active.stage_coordinates_um.stage_x_um.toFixed(3)} , ${active.stage_coordinates_um.stage_y_um.toFixed(3)} µm`
                  : "—"}
              </p>
              <p>Reliability: {active.reliability_state}</p>
              <p>{active.reason}</p>
            </div>
          ) : (
            <p className="p-3 text-sm text-muted">Select an ROI</p>
          )}
        </Card>
      </div>
      <Card title="Policy comparison (nominal placement)">
        <div className="h-64 p-2">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={compare.map((r) => ({
              policy: r.policy === "M1_quadrant_evidence" ? "M1≡B5" : r.policy.replace(/_/g, " "),
              coverage: r.coverage === "nan" || r.coverage === "" ? null : Number(r.coverage) * 100,
            }))}>
              <CartesianGrid strokeDasharray="3 3" stroke="#243040" />
              <XAxis dataKey="policy" tick={{ fill: "#8b9aab", fontSize: 10 }} interval={0} angle={-25} textAnchor="end" height={70} />
              <YAxis tick={{ fill: "#8b9aab", fontSize: 10 }} unit="%" />
              <Tooltip formatter={(v) => (v == null ? "NA" : `${Number(v).toFixed(2)}%`)} />
              <Bar dataKey="coverage" fill="#2dd4bf" name="Coverage %" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}

function ReconstructionImage({values}: {values: number[]}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx || values.length !== 4096 || !values.every(Number.isFinite)) return;
    const lo = Math.min(...values), hi = Math.max(...values);
    const image = ctx.createImageData(64,64);
    values.forEach((v,i) => {const z = Math.round(255*(v-lo)/Math.max(hi-lo,1e-8)); image.data.set([z,z,z,255],i*4);});
    ctx.putImageData(image,0,0);
  },[values]);
  return <div className="space-y-1"><canvas ref={ref} width={64} height={64} className="w-48 h-48 border border-line [image-rendering:pixelated]" aria-label="Browser-computed SE reconstruction"/><p className="text-xs text-muted">Actual browser reconstruction · per-patch display normalization</p></div>;
}

function DiscoveryPage() {
  const ws = useWorkspace();
  const { rois, targets, selectRank, error, loading } = usePlannerData();
  const [maps, setMaps] = useState<{ maps: { id: string; label: string; available: boolean }[]; note?: string; missing?: string[] } | null>(null);
  const [onnxBusy, setOnnxBusy] = useState(false);
  const [onnxOut, setOnnxOut] = useState<Record<string, unknown> | null>(null);
  const [onnxErr, setOnnxErr] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setMaps(null);
    studioFetch(`/api/discovery/maps?field=${ws.fieldId}${runQ(ws.runId)}`, { signal: ctrl.signal })
      .then((r) => r.json())
      .then(setMaps)
      .catch(() => setMaps(null));
    return () => ctrl.abort();
  }, [ws.fieldId, ws.runId]);

  const channel = maps?.maps.find((m) => m.id === ws.channelId && m.available)?.id || "se";
  const isSynth = ws.fieldId.startsWith("synth") || ws.fieldId === "synthetic_demo";
  const geometry = useSurveyGeometry(ws.fieldId);
  const arrayHint = geometry ?? undefined;
  const overlay = rois.map((r, i) => {
    const t = targets[i];
    if (t?.r0_local != null) {
      return { rank: r.rank, r0: Number(t.r0_local), c0: Number(t.c0_local), r1: Number(t.r1_local), c1: Number(t.c1_local) };
    }
    const rowOff = geometry?.rowOffset ?? 0;
    return { ...r, r0: r.r0 - rowOff, r1: r.r1 - rowOff, c0: r.c0 - (geometry?.colOffset ?? 0), c1: r.c1 - (geometry?.colOffset ?? 0) };
  });

  useEffect(() => { setOnnxOut(null); setOnnxErr(null); }, [ws.fieldId]);

  const runOnnx = async (mode: "encode" | "reconstruct") => {
    setOnnxBusy(true);
    setOnnxErr(null);
    try {
      const r = await studioFetch("/api/demo/onnx/infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ field: ws.fieldId, mode }),
      });
      const d = await r.json();
      if (!r.ok || d.status !== "ok") throw new Error(d.message || r.statusText);
      setOnnxOut(d);
    } catch (e) {
      setOnnxErr((e as Error).message);
      setOnnxOut(null);
    } finally {
      setOnnxBusy(false);
    }
  };

  return (
    <div className="space-y-3">
      <h2 className="text-lg font-semibold">Survey discovery</h2>
      <p className="text-xs text-muted">Inspect survey score maps and locked ROIs only — does not mint new frozen targets.</p>
      <ErrorBanner message={error} />
      <div className="flex flex-wrap gap-1">
        {(maps?.maps || []).map((m) => (
          <Button
            key={m.id}
            variant={channel === m.id ? "accent" : "ghost"}
            disabled={!m.available}
            onClick={() => ws.setChannelId(m.id)}
            title={m.available ? m.label : "Unavailable"}
          >
            {m.label}{!m.available ? " (NA)" : ""}
          </Button>
        ))}
      </div>
      {maps?.missing?.length ? <p className="text-xs text-warn">{maps.missing.join("; ")}</p> : null}
      <div className="grid gap-3 lg:grid-cols-[1.3fr_1fr]">
        <MicroscopeViewer
          title={`Discovery · ${channel}`}
          src={mediaUrl(`/api/preview/${ws.fieldId}/${channel === "texture" ? "se" : channel}`)}
          badge="Survey"
          caption={maps?.note}
          rois={channel === "se" || isSynth ? overlay : []}
          activeRank={ws.rank}
          onSelectRoi={selectRank}
          arrayHint={arrayHint}
          pitchUm={channel === "se" || isSynth ? geometry?.pitch : undefined}
        />
        <Card title="Locked measurement regions">
          {loading ? <p className="p-3 text-sm text-muted">Loading…</p> : (
            <ul className="max-h-96 space-y-1 overflow-auto p-3 text-xs">
              {targets.map((t) => {
                const rid = t.region_id || `${ws.fieldId}:${ws.policyId}:r${t.rank}`;
                return (
                  <li key={rid}>
                    <button
                      type="button"
                      className={cn("w-full rounded border border-line px-2 py-1 text-left hover:bg-panel-2", ws.regionId === rid && "border-accent")}
                      onClick={() => selectRank(Number(t.rank))}
                    >
                      {rid} · [{t.r0}:{t.r1},{t.c0}:{t.c1}]
                    </button>
                  </li>
                );
              })}
              {!targets.length && <li className="text-muted">No locked targets for this policy.</li>}
            </ul>
          )}
        </Card>
      </div>
      {DEMO_MODE ? (
        <Card title="Experimental MicroEncoder (browser ONNX)">
          <div className="space-y-2 p-3 text-xs">
            <p className="text-muted">
              Research model only — classical descriptors remain defaults. Embeddings do <span className="text-ink">not</span> outperform classical methods on the factorial benchmark.
            </p>
            <div className="flex flex-wrap gap-2">
              <Button variant="accent" disabled={onnxBusy} onClick={() => void runOnnx("encode")}>
                {onnxBusy ? "Running…" : "Encode patch (ONNX)"}
              </Button>
              <Button disabled={onnxBusy} onClick={() => void runOnnx("reconstruct")}>
                Reconstruct patch (ONNX)
              </Button>
            </div>
            <ErrorBanner message={onnxErr} />
            {Array.isArray(onnxOut?.recon_se) && <ReconstructionImage values={onnxOut.recon_se as number[]} />}
            {onnxOut ? (
              <pre className="max-h-48 overflow-auto rounded bg-canvas p-2 text-[10px]">
                {JSON.stringify(
                  {
                    mode: onnxOut.mode,
                    backend: onnxOut.backend,
                    scientific_status: onnxOut.scientific_status,
                    vs_recorded_embedding_max_abs: onnxOut.vs_recorded_embedding_max_abs,
                    embedding_dim: Array.isArray(onnxOut.embedding) ? (onnxOut.embedding as number[]).length : undefined,
                    recon_se_len: Array.isArray(onnxOut.recon_se) ? (onnxOut.recon_se as number[]).length : undefined,
                    recon_se_preview_stats: onnxOut.recon_se_preview_stats,
                    recorded: onnxOut.recorded,
                    note: onnxOut.note,
                  },
                  null,
                  2,
                )}
              </pre>
            ) : null}
          </div>
        </Card>
      ) : null}
    </div>
  );
}

function SyntheticEvaluationPage() {
  const [audit, setAudit] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api<Record<string, unknown>>("/api/scientific/audit").then(setAudit).catch(e => setError(e.message)); }, []);
  const rows = (audit?.factorial_n100 || []) as {method: string; mean: number; n: number}[];
  const residual = (audit?.residual_independent || []) as {method: string; mean: number; n: number}[];
  const keys = ["random", "bsd_magnitude", "A_classical_static", "B_classical_adaptive", "D_learned_adaptive"];
  const curves = [1,2,3,4,5].map(K => ({K, ...Object.fromEntries(keys.map(key => [key, (DEMO_K_CURVES[key]?.find(x => x.K === K)?.mean ?? 0)*100]))}));
  return <div className="space-y-4">
    <h2 className="text-xl font-semibold">Scientific evaluation</h2>
    <p className="text-sm text-muted">Frozen synthetic benchmarks, not scores for the selected demonstration specimen. Different eligibility counts are shown explicitly.</p>
    <ErrorBanner message={error} />
    <Card title="Factorial study · 100 synthetic specimens">
      <div className="space-y-2 p-4">{rows.map(x => <div key={x.method} className="space-y-1"><div className="flex justify-between gap-2 text-xs"><span>{x.method.replaceAll("_", " ")} (n={x.n})</span><b>{(x.mean*100).toFixed(2)}%</b></div><div className="h-2 bg-panel-2 rounded"><div className="h-2 bg-accent rounded" style={{width: `${x.mean*100}%`}}/></div></div>)}</div>
    </Card>
    <Card title="Actual coverage versus acquisition budget"><div className="h-80 p-3"><ResponsiveContainer width="100%" height="100%"><LineChart data={curves}><CartesianGrid stroke="#243040"/><XAxis dataKey="K"/><YAxis unit="%"/><Tooltip/><Legend/>{keys.map((key,i)=><Line key={key} dataKey={key} name={key.replaceAll("_", " ")} stroke={["#94a3b8","#38bdf8","#eab308","#2dd4bf","#c084fc"][i]} dot={true}/>)}</LineChart></ResponsiveContainer></div></Card>
    <Card title="Independent residual GP study · up to 40 specimens"><div className="space-y-2 p-4">{residual.map(x => <div key={x.method} className="flex justify-between gap-2 text-sm"><span>{x.method.replaceAll("_", " ")} (n={x.n})</span><b>{(x.mean*100).toFixed(2)}%</b></div>)}<p className="text-xs text-muted">See paired common-specimen confidence intervals in Scientific Reports. The static physical prior explains most of the residual GP improvement. Learned representations did not improve the original factorial.</p></div></Card>
    <Card title="Scientific limitations"><p className="p-4 text-sm text-muted">No real-instrument validation. Individual demo-specimen random distributions and registration sensitivity are not available. Negative results are retained.</p></Card>
  </div>;
}

function EvaluationPage() {
  const ws = useWorkspace();
  const [baseline, setBaseline] = useState<Record<string, string>[]>([]);
  const [budget, setBudget] = useState<Record<string, string>[]>([]);
  const [random, setRandom] = useState<Record<string, string>[]>([]);
  const [reg, setReg] = useState<Record<string, string>[]>([]);
  const [fail, setFail] = useState<Record<string, string>[]>([]);
  const [windows, setWindows] = useState<Record<string, string>[]>([]);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setErr(null);
    const q = runQ(ws.runId);
    Promise.all([
      studioFetch(`/api/results/baseline?field=${ws.fieldId}${q}`, { signal: ctrl.signal }).then((r) => { if (!r.ok) throw new Error("baseline unavailable"); return r.json(); }),
      studioFetch(`/api/results/budget?field=${ws.fieldId}${q}`, { signal: ctrl.signal }).then((r) => r.ok ? r.json() : []),
      studioFetch(`/api/results/random?run_id=${encodeURIComponent(ws.runId)}`, { signal: ctrl.signal }).then((r) => r.ok ? r.json() : []),
      studioFetch(`/api/results/registration-sensitivity?field=${ws.fieldId}${q}`, { signal: ctrl.signal }).then((r) => r.ok ? r.json() : []),
      studioFetch(`/api/results/failures?run_id=${encodeURIComponent(ws.runId)}`, { signal: ctrl.signal }).then((r) => r.ok ? r.json() : []),
      studioFetch(
        `/api/results/window-metrics?field=${ws.fieldId}&policy=${ws.policyId}${q}${ws.agentSessionId ? `&session_id=${encodeURIComponent(ws.agentSessionId)}` : ""}`,
        { signal: ctrl.signal },
      ).then(async (r) => {
        if (!r.ok) return [];
        const j = await r.json();
        return Array.isArray(j) ? j : Array.isArray(j?.rows) ? j.rows : [];
      }),
    ])
      .then(([b, bu, r, rs, f, w]) => {
        setBaseline(b); setBudget(bu); setRandom(r); setReg(rs);
        setFail(f.filter((x: Record<string, string>) => x.field === ws.fieldId || x.field === "all" || x.field === "brass"));
        setWindows(w);
      })
      .catch((e: Error) => setErr(e.message));
    return () => ctrl.abort();
  }, [ws.fieldId, ws.policyId, ws.runId, ws.requestEpoch]);

  const rand = random.find((r) => r.field === ws.fieldId);
  const barData = baseline
    .filter((r) => r.policy !== "M1_quadrant_evidence") // group: show B5; M1≡B5
    .map((r) => ({
      name: r.policy === "B5_bsd_diffmag" ? "B5/M1≡" : r.policy,
      coverage: r.coverage && r.coverage !== "nan" ? Number(r.coverage) * 100 : null,
      n_proxy: r.n_proxy ? Number(r.n_proxy) : null,
      overlap: r.n_ref_overlap ? Number(r.n_ref_overlap) : null,
    }));
  const budgetFocus = ["B0_random", "B1_se_contrast", "M1_quadrant_evidence", "M2_reliability_fusion"];
  const budgetSeries = [1, 2, 3, 4, 5].map((k) => {
    const row: Record<string, number | string | null> = { K: k };
    for (const p of budgetFocus) {
      const hit = budget.find((b) => Number(b.K) === k && b.policy === p);
      row[p] = hit && hit.coverage !== "nan" ? Number(hit.coverage) * 100 : null;
    }
    return row;
  });
  const regData = reg
    .filter((r) => (r.policy === "M2_reliability_fusion" || r.policy === "B1_se_contrast") && r.analysis !== "extended_symmetric_signed")
    .map((r) => ({
      label: `${r.axis}@${r.displacement_um}µm`,
      coverage: r.coverage && r.coverage !== "nan" ? Number(r.coverage) * 100 : null,
    }));

  return (
    <div className="space-y-3">
      <h2 className="text-lg font-semibold">Interactive evaluation</h2>
      <p className="text-xs text-muted">
        Run <span className="text-ink">{ws.runId}</span> · nominal placement · M1≡B5 grouped · M2 = equal-weight fusion
      </p>
      <ErrorBanner message={err} />
      <div className="grid gap-3 lg:grid-cols-2">
        <Card title="Baseline coverage by policy">
          <div className="h-72 p-2">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#243040" />
                <XAxis dataKey="name" tick={{ fill: "#8b9aab", fontSize: 9 }} interval={0} angle={-20} textAnchor="end" height={70} />
                <YAxis unit="%" tick={{ fill: "#8b9aab", fontSize: 10 }} />
                <Tooltip formatter={(v) => (v == null ? "NA" : `${Number(v).toFixed(2)}%`)} />
                <Bar dataKey="coverage" fill="#2dd4bf" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Random policy distribution">
          {rand ? (
            <div className="space-y-2 p-3 text-sm">
              <p>Median {(Number(rand.median_coverage) * 100).toFixed(2)}%</p>
              <p>p05–p95 {(Number(rand.p05_coverage) * 100).toFixed(2)}% – {(Number(rand.p95_coverage) * 100).toFixed(2)}%</p>
              {rand.rep0_coverage && <p className="text-xs text-muted">Primary seed rep0 {(Number(rand.rep0_coverage) * 100).toFixed(2)}% ≠ median</p>}
              <img className="w-full rounded border border-line" src={mediaUrl(`/api/figures/random_dist_${ws.fieldId}?run_id=${ws.runId}`)} alt="random dist" />
            </div>
          ) : (
            <p className="p-3 text-sm text-muted">Random artifacts unavailable for this run (e.g. v2 skipped 1000-rep).</p>
          )}
        </Card>
        <Card title="Coverage vs budget K">
          <div className="h-72 p-2">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={budgetSeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#243040" />
                <XAxis dataKey="K" tick={{ fill: "#8b9aab" }} />
                <YAxis unit="%" tick={{ fill: "#8b9aab", fontSize: 10 }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="B0_random" stroke="#94a3b8" dot={false} />
                <Line type="monotone" dataKey="B1_se_contrast" stroke="#38bdf8" dot={false} />
                <Line type="monotone" dataKey="M1_quadrant_evidence" stroke="#f0a202" dot={false} name="M1≡B5" />
                <Line type="monotone" dataKey="M2_reliability_fusion" stroke="#2dd4bf" dot={false} name="M2 equal-weight" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Registration sensitivity (prespecified)">
          <div className="h-72 p-2">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={regData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#243040" />
                <XAxis dataKey="label" tick={{ fill: "#8b9aab", fontSize: 9 }} interval={0} angle={-30} textAnchor="end" height={80} />
                <YAxis unit="%" tick={{ fill: "#8b9aab", fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="coverage" fill="#f0a202" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="border-t border-line px-3 py-2 text-[10px] text-muted">Shifts not optimized for coverage · placement LIMITED</p>
        </Card>
      </div>
      <Card title="Per-window observability">
        <div className="max-h-48 overflow-auto p-2">
          <table className="w-full text-left text-xs">
            <thead className="text-muted">
              <tr>
                <th className="px-2 py-1">ROI</th>
                <th className="px-2 py-1">AFM n</th>
                <th className="px-2 py-1">Support</th>
                <th className="px-2 py-1">Proxy</th>
                <th className="px-2 py-1">Obs</th>
              </tr>
            </thead>
            <tbody>
              {windows.map((w) => (
                <tr key={w.region_id || w.rank} className="border-t border-line">
                  <td className="px-2 py-1">{w.rank}</td>
                  <td className="px-2 py-1">{w.n_native_afm_samples ?? "—"}</td>
                  <td className="px-2 py-1">{w.frac_physical_afm_support ? `${(Number(w.frac_physical_afm_support) * 100).toFixed(1)}%` : "—"}</td>
                  <td className="px-2 py-1">{w.n_high_relief_proxy_samples ?? "—"}</td>
                  <td className="px-2 py-1">{w.observability ?? "—"}</td>
                </tr>
              ))}
              {!windows.length && (
                <tr><td className="px-2 py-2 text-muted" colSpan={5}>No per-window metrics (older runs repeated policy coverage).</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </Card>
      <Card title="Failure / limitation cases">
        <ul className="max-h-40 space-y-1 overflow-auto p-3 text-xs">
          {fail.map((f, i) => (
            <li key={i} className="border-b border-line py-1">
              <span className="text-ink">{f.policy}</span>: {f.issue} — {f.detail}
            </li>
          ))}
        </ul>
      </Card>
    </div>
  );
}

type AgentReply = {
  answer: string;
  citations?: string[];
  limitations?: string[];
  calculated_evidence?: unknown;
  scientific_explanation?: string;
  recommended_follow_up?: string;
  reliability_status?: string;
  engine?: string;
  run_id?: string;
  tools_used?: string[];
  ui_actions?: Record<string, unknown>[];
  token_usage?: {
    input_tokens?: number;
    output_tokens?: number;
    estimated_cost_usd?: number;
    model?: string;
  };
  claude_enabled?: boolean;
  model?: string;
  request_id?: string;
};

type ChatMsg = {
  role: "user" | "assistant" | "system";
  text: string;
  meta?: AgentReply | null;
};

type ToolEvent = { name: string; phase: string; detail?: string };

type UiAction = {
  page?: string;
  field?: string;
  policy?: string;
  region_id?: string;
  channel?: string;
  replay_mode?: string;
  show_chart?: string;
  clear_region?: boolean;
};

const AI_MODEL_KEY = "msa_ai_model_v1";

function ScientistPanel({ compact = false }: { compact?: boolean }) {
  const ws = useWorkspace();
  const navigate = useNavigate();
  const [q, setQ] = useState(
    "",
  );
  const [msgs, setMsgs] = useState<ChatMsg[]>([]);
  const [streamText, setStreamText] = useState("");
  const [tools, setTools] = useState<ToolEvent[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [requestId, setRequestId] = useState<string | null>(null);
  const [aiStatus, setAiStatus] = useState<{
    claude_configured?: boolean;
    approved_models?: string[];
    default_model?: string | null;
    public_claude_enabled?: boolean;
    judge_token_configured?: boolean;
    ai_offline_forced?: boolean;
  } | null>(null);
  const [model, setModel] = useState(() => (DEMO_MODE ? "" : localStorage.getItem(AI_MODEL_KEY) || ""));
  const [forceOffline, setForceOffline] = useState(false);
  const [reviewMode, setReviewMode] = useState(false);
  const [judgeUnlocked, setJudgeUnlocked] = useState(() => Boolean(getJudgeAccessToken()));
  const [accessCode, setAccessCode] = useState("");
  const [unlockBusy, setUnlockBusy] = useState(false);
  const [claudeUiState, setClaudeUiState] = useState<string>("offline");
  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (DEMO_MODE) {
      clearJudgeAccessToken();
      setJudgeUnlocked(false);
      setClaudeUiState("offline");
      setAiStatus({ claude_configured: false, public_claude_enabled: false });
      return;
    }
    studioFetch("/api/agent/status")
      .then((r) => r.json())
      .then((s) => {
        setAiStatus(s);
        const configured = Boolean(s.claude_configured);
        const pub = Boolean(s.public_claude_enabled);
        const tokenOk = Boolean(s.judge_token_configured);
        if (!configured || s.ai_offline_forced) setClaudeUiState("offline");
        else if (!pub || !tokenOk) setClaudeUiState("offline");
        else if (!getJudgeAccessToken()) setClaudeUiState("auth_required");
        else setClaudeUiState("connected");
      })
      .catch(() => setClaudeUiState("unavailable"));
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [msgs, streamText, tools]);

  const applyUiActions = (actions: UiAction[]) => {
    for (const a of actions) {
      if (a.field) ws.setFieldId(a.field);
      if (a.policy) ws.setPolicyId(a.policy);
      if (a.clear_region) ws.clearRegion();
      else if (a.region_id) ws.selectRegion(a.region_id);
      if (a.channel) ws.setChannelId(a.channel);
      if (a.replay_mode === "survey" || a.replay_mode === "locked" || a.replay_mode === "revealed") {
        ws.setReplayMode(a.replay_mode);
      }
      if (a.page) navigate(a.page);
    }
  };

  const cancel = () => {
    if (requestId) {
      studioFetch("/api/agent/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: requestId }),
      }).catch(() => undefined);
    }
    abortRef.current?.abort();
    setBusy(false);
  };

  const ask = async (question: string) => {
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const rid = crypto.randomUUID();
    setRequestId(rid);
    setErr(null);
    setBusy(true);
    setStreamText("");
    setTools([]);
    setMsgs((m) => [...m, { role: "user", text: question }]);

    const body = {
      question,
      field: ws.fieldId,
      policy: ws.policyId,
      region_id: ws.regionId,
      run_id: ws.runId,
      session_id: ws.agentSessionId,
      model: model || undefined,
      force_offline: forceOffline,
      replay_state: ws.replayMode,
      target_lock_verified: ws.targetLockVerified,
      planning_mode: !reviewMode,
      request_id: rid,
    };

    try {
      const useClaudeStream =
        !DEMO_MODE &&
        !forceOffline &&
        aiStatus?.claude_configured === true &&
        aiStatus?.public_claude_enabled === true &&
        Boolean(getJudgeAccessToken());

      if (!useClaudeStream) {
        const r = await studioFetch("/api/agent/ask", {
          method: "POST",
          signal: ctrl.signal,
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...body, force_offline: forceOffline || !getJudgeAccessToken() }),
        });
        if (!r.ok) throw new Error(await r.text());
        const data = (await r.json()) as AgentReply & {session?: {session_id?: string}};
        if (data.session?.session_id) ws.setAgentSessionId(data.session.session_id);
        setMsgs((m) => [...m, { role: "assistant", text: data.answer, meta: data }]);
        if (data.ui_actions?.length) applyUiActions(data.ui_actions as UiAction[]);
        if (data.reliability_status === "USAGE_LIMIT" || data.engine === "spend_limit_guard") {
          setClaudeUiState("usage_limit");
        }
        return;
      }

      const r = await studioFetch("/api/agent/stream", {
        method: "POST",
        signal: ctrl.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (r.status === 401 || r.status === 403) {
        clearJudgeAccessToken();
        setJudgeUnlocked(false);
        setClaudeUiState("auth_required");
        throw new Error("Claude authorization expired or revoked. Unlock again.");
      }
      if (!r.ok || !r.body) throw new Error(await r.text());

      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      let assembled = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";
        for (const chunk of parts) {
          const lines = chunk.split("\n");
          let event = "message";
          let dataLine = "";
          for (const line of lines) {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            if (line.startsWith("data:")) dataLine += line.slice(5).trim();
          }
          if (!dataLine) continue;
          let data: Record<string, unknown> = {};
          try {
            data = JSON.parse(dataLine) as Record<string, unknown>;
          } catch {
            continue;
          }
          if (event === "session" && typeof data.session_id === "string") ws.setAgentSessionId(data.session_id);
          else if (event === "error") {
            setErr(String(data.message || "Agent error"));
            if (data.code === "usage_limit") setClaudeUiState("usage_limit");
          } else if (event === "text_delta" && typeof data.text === "string") {
            assembled += data.text;
            setStreamText(assembled);
          } else if (event === "tool_start" || event === "tool_executing") {
            setTools((t) => [...t, { name: String(data.name || "?"), phase: event, detail: JSON.stringify(data.input || {}) }]);
          } else if (event === "tool_result") {
            setTools((t) => [...t, { name: String(data.name || "?"), phase: "result", detail: JSON.stringify(data.summary || {}) }]);
          } else if (event === "ui_action") {
            applyUiActions([data as UiAction]);
          } else if (event === "status" && data.request_id) {
            setRequestId(String(data.request_id));
          } else if (event === "final") {
            const final = data as AgentReply;
            const text = final.answer || assembled;
            setMsgs((m) => [...m, { role: "assistant", text, meta: final }]);
            setStreamText("");
            if (final.ui_actions?.length) applyUiActions(final.ui_actions as UiAction[]);
          } else if (event === "fallback") {
            setTools((t) => [...t, { name: "fallback", phase: "offline", detail: String(data.reason || "") }]);
          }
        }
      }
    } catch (e) {
      const errObj = e as Error;
      if (errObj.name !== "AbortError") setErr(errObj.message);
    } finally {
      setBusy(false);
      abortRef.current = null;
    }
  };

  const unlockClaude = async () => {
    if (DEMO_MODE) return;
    setUnlockBusy(true);
    setErr(null);
    try {
      const r = await studioFetch("/api/auth/unlock-claude", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ access_code: accessCode }),
      });
      if (!r.ok) throw new Error(await r.text());
      setJudgeAccessToken(accessCode);
      setJudgeUnlocked(true);
      setAccessCode("");
      setClaudeUiState("connected");
    } catch (e) {
      setErr((e as Error).message || "Unlock failed");
      clearJudgeAccessToken();
      setJudgeUnlocked(false);
      setClaudeUiState("auth_required");
    } finally {
      setUnlockBusy(false);
    }
  };

  const lockClaude = () => {
    clearJudgeAccessToken();
    setJudgeUnlocked(false);
    setClaudeUiState(aiStatus?.claude_configured && aiStatus?.public_claude_enabled ? "auth_required" : "offline");
    void studioFetch("/api/auth/lock-claude", { method: "POST" }).catch(() => undefined);
  };

  const stateLabel =
    busy ? "Investigating"
      : claudeUiState === "connected" && judgeUnlocked ? "Claude connected"
      : claudeUiState === "auth_required" ? "Claude available — authorization required"
      : claudeUiState === "usage_limit" ? "Usage limit reached"
      : claudeUiState === "unavailable" ? "Service temporarily unavailable"
      : "Offline assistant";

  const suggested = [
    "Which survey channels are available on this specimen?",
    "Compare classical adaptive vs static GP coverage on the synthetic factorial.",
    "What are the known limitations of registration for this field?",
  ];

  return (
    <div className={cn("flex h-full min-h-0 flex-col", !compact && "mx-auto max-w-3xl space-y-3")}>
      {!compact && <h2 className="text-lg font-semibold">AI Scientist</h2>}
      <div className={cn("flex min-h-0 flex-1 flex-col", compact ? "h-full" : "")}>
        <div className="flex items-center justify-between border-b border-line px-3 py-2">
          <div>
            <p className="text-sm font-medium text-ink">AI Scientist</p>
            <p className="text-[10px] text-muted">
              {experimentLabel(ws.runId)} · {fieldLabel(ws.fieldId)}
            </p>
          </div>
          <span className="text-[11px] text-accent">{stateLabel}</span>
        </div>
        {!DEMO_MODE && claudeUiState === "auth_required" && (
          <div className="space-y-2 border-b border-line px-3 py-2">
            <p className="text-[11px] text-muted">Enter a judge access code to unlock Claude. The code stays in memory only.</p>
            <div className="flex gap-2">
              <input
                type="password"
                className="min-w-0 flex-1 rounded border border-line bg-canvas px-2 py-1 text-sm"
                value={accessCode}
                onChange={(e) => setAccessCode(e.target.value)}
                placeholder="Access code"
                autoComplete="off"
              />
              <Button type="button" variant="accent" disabled={unlockBusy || accessCode.trim().length < 16} onClick={() => void unlockClaude()}>
                Unlock
              </Button>
            </div>
          </div>
        )}
        {!DEMO_MODE && judgeUnlocked && (
          <div className="flex items-center justify-between border-b border-line px-3 py-1.5">
            <p className="text-[10px] text-muted">Claude unlocked for this browser session</p>
            <Button type="button" variant="ghost" onClick={lockClaude}>Lock Claude</Button>
          </div>
        )}
        <p className="px-3 py-2 text-[11px] text-muted">
          Investigate this specimen, compare selection methods, or recommend the next scientific measurement.
        </p>
        <ErrorBanner message={err} />
        <div className={cn("min-h-0 flex-1 space-y-3 overflow-auto px-3", compact ? "max-h-[50vh]" : "max-h-[28rem]")}>
          {msgs.map((m, i) => (
            <div key={i} className={cn("rounded border border-line p-2 text-sm", m.role === "user" ? "bg-panel-2 text-muted" : "bg-canvas text-ink")}>
              <p className="mb-1 text-[10px] uppercase tracking-wide text-muted">
                {m.role === "user" ? "You" : m.meta?.claude_enabled ? `Claude${m.meta.model ? ` · ${m.meta.model}` : ""}` : "Offline assistant"}
                {m.meta?.engine ? ` · ${m.meta.engine}` : ""}
              </p>
              <p className="whitespace-pre-wrap leading-relaxed">{m.text}</p>
              {m.meta?.tools_used && m.meta.tools_used.length > 0 && (
                <div className="mt-2 rounded border border-line/80 bg-panel p-2 text-[10px]">
                  <p className="mb-1 font-medium text-ink">Evidence tools</p>
                  <ul className="space-y-0.5 text-muted">
                    {m.meta.tools_used.map((t, j) => (
                      <li key={`${t}-${j}`}>{friendlyToolName(t)}</li>
                    ))}
                  </ul>
                </div>
              )}
              {m.meta?.citations && (
                <p className="mt-2 text-[10px] text-muted">
                  Citations:{" "}
                  {m.meta.citations.map((c, j) => (
                    <button
                      key={`${c}-${j}`}
                      type="button"
                      className="mr-1 text-accent underline"
                      onClick={() => {
                        if (c.includes("evaluation")) navigate("/evaluation");
                        else if (c.includes("tool:")) return;
                        else navigate("/reports");
                      }}
                    >
                      {c.replace(/^tool:/, "")}
                    </button>
                  ))}
                </p>
              )}
              {m.meta?.token_usage && (
                <p className="mt-1 text-[10px] text-muted">
                  Tokens {m.meta.token_usage.input_tokens}/{m.meta.token_usage.output_tokens}
                  {" · ~$"}
                  {m.meta.token_usage.estimated_cost_usd?.toFixed(4)}
                </p>
              )}
            </div>
          ))}
          {(tools.length > 0 || streamText) && (
            <div className="rounded border border-line p-2 text-xs">
              {tools.length > 0 && (
                <ul className="mb-2 max-h-28 space-y-1 overflow-auto text-muted">
                  {tools.map((t, i) => (
                    <li key={`${t.name}-${i}`}>
                      <span className="text-accent">{friendlyToolName(t.name)}</span> · {t.phase}
                    </li>
                  ))}
                </ul>
              )}
              {streamText && <p className="whitespace-pre-wrap text-sm text-ink">{streamText}</p>}
            </div>
          )}
          <div ref={endRef} />
        </div>
        <form
          className="space-y-2 border-t border-line p-3"
          onSubmit={(e) => {
            e.preventDefault();
            if (!busy && q.trim()) void ask(q.trim());
          }}
        >
          {!compact && judgeUnlocked && aiStatus?.claude_configured && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                className="rounded border border-line bg-canvas px-2 py-1"
                value={model || aiStatus?.default_model || ""}
                onChange={(e) => {
                  setModel(e.target.value);
                  if (!DEMO_MODE) localStorage.setItem(AI_MODEL_KEY, e.target.value);
                }}
              >
                {(aiStatus?.approved_models || []).map((m) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>
              <label className="flex items-center gap-1 text-muted">
                <input type="checkbox" checked={forceOffline} onChange={(e) => setForceOffline(e.target.checked)} />
                Force offline assistant
              </label>
            </div>
          )}
          {!DEMO_MODE && <label className="flex items-center gap-2 text-xs text-muted"><input type="checkbox" checked={reviewMode} onChange={e => setReviewMode(e.target.checked)} /> Retrospective review (not prospective planning)</label>}
          {msgs.length === 0 && !streamText && (
            <div className="flex flex-wrap gap-1.5">
              {suggested.map((s) => (
                <button
                  key={s}
                  type="button"
                  className="rounded border border-line px-2 py-1 text-left text-[11px] text-muted hover:bg-panel-2 hover:text-ink"
                  onClick={() => setQ(s)}
                >
                  {s}
                </button>
              ))}
            </div>
          )}
          <textarea
            className="min-h-[4.5rem] w-full resize-y rounded border border-line bg-canvas px-2 py-2 text-sm leading-relaxed text-ink"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Ask a scientific question…"
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                if (!busy && q.trim()) void ask(q.trim());
              }
            }}
          />
          <div className="flex flex-wrap gap-2">
            <Button type="submit" variant="accent" disabled={busy || !q.trim()}>{busy ? "Investigating…" : "Ask"}</Button>
            {busy && <Button type="button" variant="ghost" onClick={cancel}>Cancel</Button>}
            {!busy && msgs.length > 0 && (
              <Button type="button" variant="ghost" onClick={() => { setMsgs([]); setTools([]); setStreamText(""); setErr(null); }}>
                Clear conversation
              </Button>
            )}
            {!busy && err && q.trim() && (
              <Button type="button" variant="ghost" onClick={() => void ask(q.trim())}>Retry</Button>
            )}
          </div>
        </form>
      </div>
    </div>
  );
}

function ScientistPage() {
  return (
    <div className="h-[calc(100vh-6rem)] min-h-[32rem]">
      <ScientistPanel />
    </div>
  );
}

function AdaptiveInvestigationPanel() {
  const ws = useWorkspace();
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [proposal, setProposal] = useState<Record<string, unknown> | null>(null);
  const [uncertainty, setUncertainty] = useState<Record<string, unknown> | null>(null);
  const [prediction, setPrediction] = useState<Record<string, unknown> | null>(null);
  const [evidence, setEvidence] = useState<Record<string, unknown> | null>(null);
  const [log, setLog] = useState<Record<string, unknown>[]>([]);
  const [summary, setSummary] = useState<Record<string, unknown> | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [playing, setPlaying] = useState(false);
  const playRef = useRef(false);
  useEffect(() => () => { playRef.current = false; }, []);
  const budgetK = 5;
  const used = Array.isArray(summary?.steps) ? (summary?.steps as unknown[]).length : log.filter((e) => e.event === "reveal_recorded_observation" && e.status === "ok").length;

  const call = async (tool: string, body?: Record<string, unknown>, sid?: string | null) => {
    const activeSid = sid ?? sessionId;
    if (!activeSid && tool !== "start") throw new Error("No session");
    setBusy(true);
    setErr(null);
    try {
      if (tool === "start") {
        const r = await studioFetch("/api/adaptive/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            field_id: ws.fieldId === "synthetic_demo" ? "synthetic_demo" : ws.fieldId,
            budget_k: 5,
            seed: 101,
          }),
        });
        if (!r.ok) throw new Error(await r.text());
        const d = await r.json();
        setSessionId(d.session_id);
        setLog([{ event: "start", ...d }]);
        setPrediction(null); setUncertainty(null); setEvidence(null);
        setProposal(null);
        setSummary(null);
        return d;
      }
      const r = await studioFetch("/api/adaptive/tool", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: activeSid, tool, args: body || {} }),
      });
      if (!r.ok) throw new Error(await r.text());
      const d = await r.json();
      setLog((L) => [...L, { event: tool, ...d }]);
      if (tool === "propose_next_measurement" && d.proposal) setProposal(d.proposal as Record<string, unknown>);
      if (tool === "inspect_uncertainty") setUncertainty(d);
      if (tool === "inspect_prediction") setPrediction(d);
      if (tool === "inspect_available_evidence") setEvidence(d);
      if (tool === "summarize_investigation") setSummary(d);
      // Adaptive observations never authorize the full-field retrospective reference view.
      return d;
    } catch (e) {
      setErr((e as Error).message);
      return null;
    } finally {
      setBusy(false);
    }
  };

  const playStep = async (sid: string) => {
    const prop = await call("propose_next_measurement", undefined, sid);
    if (!prop || prop.status !== "ok" || !playRef.current) return false;
    await call("inspect_uncertainty", undefined, sid);
    if (!playRef.current) return false;
    const locked = await call("lock_measurement", undefined, sid);
    if (!locked || locked.status !== "ok" || !playRef.current) return false;
    const rev = await call("reveal_recorded_observation", undefined, sid);
    if (!rev || rev.status !== "ok") return false;
    await call("update_scientific_model", undefined, sid);
    return true;
  };

  const runPlay = async () => {
    playRef.current = true;
    setPlaying(true);
    let sid = sessionId;
    if (!sid) {
      const started = await call("start");
      sid = started?.session_id as string | undefined ?? null;
      if (!sid) {
        playRef.current = false;
        setPlaying(false);
        return;
      }
    }
    for (let i = 0; i < 5 && playRef.current; i++) {
      const ok = await playStep(sid);
      if (!ok) break;
    }
    if (playRef.current) await call("summarize_investigation", undefined, sid);
    playRef.current = false;
    setPlaying(false);
  };

  return (
    <div className="space-y-3">
      <p className="text-xs text-muted">
        Adaptive Investigation · offline acquisition replay · not live microscope control.
        {summary?.label ? <> · {String(summary.label)}</> : null}
        {" · "}budget {used}/{budgetK}
        {evidence?.n_candidates != null ? <> · {String(evidence.n_candidates)} candidates</> : null}
      </p>
      <p className="text-[11px] text-muted">
        Default planner remains classical survey methods / classical GP — learned embeddings are not the default.
        Full-reference coverage belongs in retrospective evaluation only.
      </p>
      <ErrorBanner message={err} />
      <div className="flex flex-wrap gap-2">
        <Button variant="accent" disabled={busy || playing} onClick={() => void call("start")}>Start investigation</Button>
        <Button disabled={busy || playing} onClick={() => void runPlay()}>{playing ? "Playing…" : "Play budget"}</Button>
        <Button disabled={!playing} onClick={() => { playRef.current = false; }}>Pause</Button>
        <Button disabled={busy || !sessionId || playing} onClick={() => void call("propose_next_measurement")}>Propose next</Button>
        <Button disabled={busy || !sessionId || playing} onClick={() => void call("inspect_available_evidence")}>Inspect evidence</Button>
        <Button disabled={busy || !sessionId || playing} onClick={() => void call("inspect_prediction")}>Inspect prediction</Button>
        <Button disabled={busy || !sessionId || playing} onClick={() => void call("inspect_uncertainty")}>Inspect uncertainty</Button>
        <Button disabled={busy || !sessionId || !proposal || playing} onClick={() => void call("lock_measurement")}>Lock measurement</Button>
        <Button disabled={busy || !sessionId || playing} onClick={() => void call("reveal_recorded_observation")}>Reveal observation</Button>
        <Button disabled={busy || !sessionId || playing} onClick={() => void call("update_scientific_model")}>Update model</Button>
        <Button disabled={busy || !sessionId || playing} onClick={() => void call("summarize_investigation")}>Summarize</Button>
      </div>
      <div className="grid gap-3 lg:grid-cols-2">
        <Card title="Selected region / prediction">
          <div className="space-y-2 p-3 text-xs">
            {proposal ? (
              <pre className="overflow-auto whitespace-pre-wrap text-[11px]">{JSON.stringify(proposal, null, 2)}</pre>
            ) : (
              <p className="text-muted">No proposal yet.</p>
            )}
            {ws.fieldId === "synthetic_demo" || ws.fieldId.startsWith("synth") ? (
              <MicroscopeViewer
                title="Survey (synthetic)"
                src={mediaUrl(`/api/preview/${ws.fieldId}/se`)}
                badge="SYNTHETIC_KNOWN"
                caption="Simulated acquisition replay · known generator geometry"
              />
            ) : (
              <MicroscopeViewer
                title="Survey SE"
                src={mediaUrl(`/api/preview/${ws.fieldId}/se`)}
                badge="LIMITED"
                caption="Adaptive planner uses downsampled survey features · registration LIMITED"
              />
            )}
          </div>
        </Card>
        <Card title="Uncertainty / prediction / history">
          <div className="space-y-2 p-3 text-xs">
            {uncertainty ? (
              <p>
                Predictive σ mean {String(uncertainty.mean_std)} · max {String(uncertainty.max_std)}
                <span className="text-muted"> · not calibrated physical uncertainty</span>
              </p>
            ) : (
              <p className="text-muted">Inspect uncertainty to refresh the GP posterior view.</p>
            )}
            {prediction?.sample ? (
              <div>
                <p className="font-medium">Top predictive utility samples</p>
                <ul className="max-h-28 overflow-auto text-[10px]">
                  {(prediction.sample as { cand_id: string; mean: number; std: number; ucb: number }[])
                    .slice()
                    .sort((a, b) => (b.ucb ?? 0) - (a.ucb ?? 0))
                    .slice(0, 5)
                    .map((r) => (
                      <li key={r.cand_id}>{r.cand_id}: μ={r.mean?.toFixed?.(3)} σ={r.std?.toFixed?.(3)} UCB={r.ucb?.toFixed?.(3)}</li>
                    ))}
                </ul>
              </div>
            ) : null}
            {summary?.steps ? (
              <ul className="max-h-64 space-y-1 overflow-auto">
                {(summary.steps as { step: number; observable: boolean; relief: number | null; notes?: string; cand_id?: string }[]).map((s) => (
                  <li key={s.step} className="border-b border-line py-1">
                    Step {s.step}{s.cand_id ? ` · ${s.cand_id}` : ""}: {s.observable ? `local relief=${s.relief}` : "unobservable (budget consumed)"}
                    {s.notes ? ` — ${s.notes}` : ""}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-muted">Summarize after sequential reveals.</p>
            )}
            <p className="text-[10px] text-muted">Top-decile AFM threshold remains scoring-only and is not used inside the adaptive loop.</p>
          </div>
        </Card>
      </div>
      <Card title="Tool activity">
        <pre className="max-h-40 overflow-auto p-3 text-[10px]">{JSON.stringify(log.slice(-8), null, 2)}</pre>
      </Card>
    </div>
  );
}

function ReplayPage() {
  const ws = useWorkspace();
  const [mode, setMode] = useState<"static" | "adaptive">("static");
  const [step, setStep] = useState(0);
  const [data, setData] = useState<{
    steps: { id: string; title: string; detail: string; result?: Record<string, string>; reveal_reference?: boolean; targets?: Target[]; recommendations?: Rec[] }[];
    not_live_microscope: boolean;
    run_id?: string;
  } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [lockOk, setLockOk] = useState(false);
  const [revealOk, setRevealOk] = useState(false);
  const [lockBody, setLockBody] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    if (mode !== "static") return;
    setData(null); setRevealOk(false); setLockBody(null); setLockOk(false); setErr(null);
    const ctrl = new AbortController();
    studioFetch(`/api/replay/steps?field=${ws.fieldId}&policy=${ws.policyId}${runQ(ws.runId)}`, { signal: ctrl.signal })
      .then(async (r) => {
        if (!r.ok) throw new Error(await r.text());
        return r.json();
      })
      .then((d) => { setData(d); setStep(0); setLockOk(false); ws.setReplayMode("survey"); })
      .catch((e: Error) => { if (e.name !== "AbortError") setErr(e.message); });
    return () => ctrl.abort();
  }, [ws.fieldId, ws.policyId, ws.runId, mode]);

  const cur = data?.steps[step];
  const verifyLock = async () => {
    try {
      const target = cur?.targets?.[0];
      if (!target) throw new Error("No locked target available");
      const body = {session_id: ws.agentSessionId, field: ws.fieldId, policy: ws.policyId, run_id: ws.runId, region_id: target.region_id || `${ws.fieldId}:${ws.policyId}:r${target.rank}`};
      if (!DEMO_MODE) {
        if (!ws.agentSessionId) throw new Error("Session not ready. Reload Studio.");
        const result = await api<{verified: boolean; reason?: string}>("/api/agent/verify-lock", {method:"POST", body:JSON.stringify(body)});
        if (!result.verified) throw new Error(result.reason || "Target lock rejected");
      }
      setLockBody(body); setLockOk(true); ws.setTargetLockVerified(true); ws.setReplayMode("locked");
    } catch(e) { setErr((e as Error).message); }
  };
  const revealReference = async () => {
    try {
      if (!lockOk || !lockBody) throw new Error("Verify the recorded target first");
      if (!DEMO_MODE) {
        await api("/api/agent/reveal", {method:"POST", body:JSON.stringify(lockBody)});
        const updated = await api<NonNullable<typeof data>>(`/api/replay/steps?field=${ws.fieldId}&policy=${ws.policyId}${runQ(ws.runId)}&session_id=${encodeURIComponent(ws.agentSessionId || "")}`);
        setData(updated);
      }
      setRevealOk(true); ws.setReplayMode("revealed");
    } catch(e) {setErr((e as Error).message);}
  };
  useEffect(() => {
    if (!cur || mode !== "static") return;
    if (cur.id === "survey" || cur.id === "discover") ws.setReplayMode("survey");
    else if (cur.id === "lock" || cur.id === "recommend") ws.setReplayMode("locked");
    else if (cur.reveal_reference && revealOk) ws.setReplayMode("revealed");
  }, [cur, revealOk, ws, mode]);

  return (
    <div className="space-y-3">
      <h2 className="text-lg font-semibold">Experiment Replay</h2>
      <div className="flex flex-wrap gap-2">
        <Button variant={mode === "static" ? "accent" : "ghost"} onClick={() => setMode("static")}>Static frozen plan</Button>
        <Button variant={mode === "adaptive" ? "accent" : "ghost"} onClick={() => setMode("adaptive")}>Adaptive Investigation</Button>
      </div>
      {mode === "adaptive" ? (
        <AdaptiveInvestigationPanel key={`${ws.fieldId}:${ws.policyId}:${ws.runId}`} />
      ) : (
        <>
          <p className="text-xs text-muted">
            Run {experimentLabel(data?.run_id ?? ws.runId)} · frozen targets — not live acquisition; no sequential adaptation.
          </p>
          <ErrorBanner message={err} />
          {data && (
            <>
              <div className="flex flex-wrap gap-1">
                {data.steps.map((s, i) => (
                  <Button key={s.id} variant={i === step ? "accent" : "ghost"} disabled={Boolean(s.reveal_reference && !lockOk)} onClick={() => setStep(i)}>
                    {i + 1}. {s.title}
                  </Button>
                ))}
              </div>
              <Card title={cur?.title}>
                <div className="space-y-2 p-3 text-sm">
                  <p>{cur?.detail}</p>
                  {cur?.id === "lock" && cur.targets && (
                    <div className="space-y-2">
                      <p className="text-xs text-muted">{cur.targets.length} locked windows</p>
                      <Button
                        variant="accent"
                        onClick={() => void verifyLock()}
                      >
                        Verify target lock
                      </Button>
                      {lockOk && <Badge tone="ok">Lock verified</Badge>}
                    </div>
                  )}
                  {cur?.id === "reveal" && !lockOk && (
                    <p className="text-warn text-xs">Verify target lock before revealing reference AFM.</p>
                  )}
                  {cur?.reveal_reference && lockOk && !revealOk && <Button variant="accent" onClick={() => void revealReference()}>Open retrospective reference</Button>}
                  {cur?.id === "reveal" && revealOk && (
                    <MicroscopeViewer
                      title="AFM reference reveal"
                      src={mediaUrl(`/api/preview/${ws.fieldId}/afm${ws.agentSessionId ? `?session_id=${encodeURIComponent(ws.agentSessionId)}` : ""}`)}
                      badge="Held-out"
                      caption="Retrospective full reference view, not a local adaptive observation. Registration LIMITED."
                    />
                  )}
                  {cur?.recommendations && (
                    <ul className="text-xs">
                      {cur.recommendations.map((r) => (
                        <li key={r.region_id}>{r.region_id}: {r.recommended_measurement}</li>
                      ))}
                    </ul>
                  )}
                  {cur?.result && cur.id === "evaluate" && revealOk && (
                    <div className="rounded border border-line p-2 text-xs">
                      <p>Coverage: {cur.result.coverage && cur.result.coverage !== "nan" ? `${(Number(cur.result.coverage) * 100).toFixed(2)}%` : "NA"}</p>
                      <p>Status: {cur.result.status}</p>
                      <p>Placement: {cur.result.placement_label || "LIMITED"}</p>
                    </div>
                  )}
                  <div className="flex gap-2">
                    <Button disabled={step === 0} onClick={() => setStep((s) => s - 1)}>Back</Button>
                    <Button
                      variant="accent"
                      disabled={!data || step >= data.steps.length - 1 || (data.steps[step + 1]?.id === "reveal" && !lockOk)}
                      onClick={() => setStep((s) => s + 1)}
                    >
                      Next
                    </Button>
                  </div>
                </div>
              </Card>
            </>
          )}
        </>
      )}
    </div>
  );
}

function DatasetsPage({ fields }: { fields: Field[] }) {
  const [status, setStatus] = useState<{ packages: { id: string; private: boolean; available: boolean }[]; public_demo: string } | null>(null);
  useEffect(() => {
    api<NonNullable<typeof status>>("/api/datasets/status").then(setStatus).catch(() => undefined);
  }, []);
  return (
    <div className="space-y-3">
      <h2 className="text-lg font-semibold">Datasets</h2>
      <Card>
        <div className="space-y-2 p-3 text-sm">
          <p className="text-muted">Local packages (private sponsor data never published). Public demo: {status?.public_demo}</p>
          <ul className="list-disc pl-5">
            {fields.map((f) => (
              <li key={f.id}>
                <span className="text-ink">{f.label}</span> — {f.note}
                {f.synthetic ? " · SYNTHETIC" : ""}
              </li>
            ))}
          </ul>
          <ul className="mt-2 space-y-1 text-xs">
            {(status?.packages || []).map((p) => (
              <li key={p.id}>{p.id} · {p.private ? "private" : "public"} · {p.available ? "available" : "missing"}</li>
            ))}
          </ul>
        </div>
      </Card>
    </div>
  );
}

function ReportsPage() {
  const ws = useWorkspace();
  const [audit, setAudit] = useState<Record<string, unknown> | null>(null);
  useEffect(() => {
    studioFetch(`/api/scientific/audit?run_id=${encodeURIComponent(ws.runId)}`)
      .then((r) => r.json())
      .then(setAudit)
      .catch(() => undefined);
  }, [ws.runId]);
  const figs = (audit?.figures || {}) as Record<string, string>;
  const exportReport = () => {
    const blob = new Blob(
      [
        JSON.stringify(
          {
            title: "MicroScientist AI — browser scientific report",
            generated: new Date().toISOString(),
            demo: DEMO_MODE,
            not_live_microscope: true,
            field: ws.fieldId,
            run_id: ws.runId,
            audit,
          },
          null,
          2,
        ),
      ],
      { type: "application/json" },
    );
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `microscientist-report-${ws.runId}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  return (
    <div className="space-y-3">
      <h2 className="text-lg font-semibold">Reports</h2>
      <Card title="Scientific report">
        <div className="space-y-3 p-3 text-sm">
          <p className="text-xs text-muted">
            {DEMO_MODE
              ? "Browser export from recorded synthetic artifacts. Not live computation."
              : "Export uses the connected scientific backend when available."}
          </p>
          <div className="flex flex-wrap gap-2">
            <Button variant="accent" onClick={exportReport}>Export browser report (JSON)</Button>
            <Button onClick={() => void downloadPlanner(`/api/planner/export?field=${ws.fieldId}&policy=${ws.policyId}&fmt=json${runQ(ws.runId)}`, `${ws.fieldId}-targets.json`).catch(e => window.alert(e.message))}>Export measurement plan JSON</Button>
          </div>
          {figs.factorial || figs.residual || figs.mae_recon ? (
            <div className="grid gap-3 sm:grid-cols-2">
              {figs.residual ? <img className="w-full rounded border border-line" src={figs.residual} alt="Residual GP validation K=5" /> : null}
              {figs.residual_budget ? <img className="w-full rounded border border-line" src={figs.residual_budget} alt="Residual coverage vs budget" /> : null}
              {figs.factorial ? <img className="w-full rounded border border-line" src={figs.factorial} alt="Factorial K=5" /> : null}
              {figs.coverage ? <img className="w-full rounded border border-line" src={figs.coverage} alt="Coverage vs budget" /> : null}
              {figs.kernel_diagnostic ? <img className="w-full rounded border border-line" src={figs.kernel_diagnostic} alt="Learned kernel diagnostic" /> : null}
              {figs.mae_curve ? <img className="w-full rounded border border-line" src={figs.mae_curve} alt="MAE training curve" /> : null}
              {figs.mae_recon ? <img className="w-full rounded border border-line" src={figs.mae_recon} alt="MAE reconstruction example" /> : null}
            </div>
          ) : null}
          <pre className="max-h-80 overflow-auto rounded bg-canvas p-2 text-[10px] text-ink">{JSON.stringify(audit, null, 2)}</pre>
        </div>
      </Card>
    </div>
  );
}

function SettingsPage({ experiments }: { experiments: Experiment[] }) {
  const ws = useWorkspace();
  const [health, setHealth] = useState<Record<string, unknown> | null>(null);
  const [ai, setAi] = useState<Record<string, unknown> | null>(null);
  const [model, setModel] = useState(() => localStorage.getItem(AI_MODEL_KEY) || "");
  useEffect(() => {
    api<Record<string, unknown>>("/api/health").then(setHealth).catch(() => undefined);
    api<Record<string, unknown>>("/api/agent/status").then((s) => {
      setAi(s);
      if (!localStorage.getItem(AI_MODEL_KEY) && typeof s.default_model === "string") {
        setModel(s.default_model);
      }
    }).catch(() => undefined);
  }, []);
  const approved = (ai?.approved_models as string[] | undefined) || ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"];
  return (
    <div className="space-y-3">
      <h2 className="text-lg font-semibold">Settings</h2>
      <Card>
        <div className="space-y-2 p-3 text-sm">
          {DEMO_MODE ? (
            <p className="text-xs text-accent">
              GitHub Pages / public demo: Claude is <span className="text-ink">disabled</span> (offline deterministic assistant only). No FastAPI, no API keys in the browser. An authenticated backend with restricted usage may be added later.
            </p>
          ) : null}
          <p>Backend: {health ? String(health.status) : "…"} · default run {String(health?.default_run_id)}{health?.demo ? " · demo" : ""}</p>
          <p>
            AI provider: {String(ai?.provider ?? (DEMO_MODE ? "demo_offline" : "…"))}
            {DEMO_MODE ? " · Claude disabled on Pages" : ai?.claude_configured ? " · Claude configured on server" : " · offline / demo (no browser keys)"}
          </p>
          <p className="text-xs text-muted">API keys stay on the server — never sent to the browser, GitHub Pages build, or logs. Public Claude endpoints require auth, rate limits, and restricted CORS before exposure.</p>
          {!DEMO_MODE ? (
            <>
          <label className="block text-xs text-muted">Approved scientific model</label>
          <select
            className="w-full max-w-sm rounded border border-line bg-canvas px-2 py-1 text-xs"
            value={model || String(ai?.default_model || "claude-sonnet-5-5")}
            onChange={(e) => {
              setModel(e.target.value);
              localStorage.setItem(AI_MODEL_KEY, e.target.value);
            }}
          >
            {approved.map((m) => (
              <option key={m} value={m}>{m}</option>
            ))}
          </select>
            </>
          ) : (
            <p className="text-xs text-muted">Connected Claude model selection is unavailable in public demo mode.</p>
          )}
          {!DEMO_MODE ? (
          <p className="text-[10px] text-muted">
            Sonnet = primary · Opus = advanced review · Haiku = lightweight · spend limits enforced server-side
          </p>
          ) : null}
          <p>Active experiment: {ws.runId}</p>
          <ul className="text-xs text-muted">
            {experiments.map((e) => (
              <li key={e.run_id}>{e.run_id}: {e.scientific_status}</li>
            ))}
          </ul>
          <Button
            onClick={() => {
              localStorage.removeItem("msa_workspace_v1");
              localStorage.removeItem("msa_workspace_v2");
              localStorage.removeItem(AI_MODEL_KEY);
              ws.setChannelId("se");
              ws.setRunId("v3_completion");
            }}
          >
            Reset display preferences
          </Button>
        </div>
      </Card>
    </div>
  );
}

function AppRoutes({ fields, experiments }: { fields: Field[]; experiments: Experiment[] }) {
  return (
    <Routes>
      <Route path="/" element={<WorkspacePage fields={fields} />} />
      <Route path="/planner" element={<PlannerPage />} />
      <Route path="/evaluation" element={DEMO_MODE ? <SyntheticEvaluationPage /> : <EvaluationPage />} />
      <Route path="/discovery" element={<DiscoveryPage />} />
      <Route path="/scientist" element={<ScientistPage />} />
      <Route path="/replay" element={<ReplayPage />} />
      <Route path="/datasets" element={<DatasetsPage fields={fields} />} />
      <Route path="/reports" element={<ReportsPage />} />
      <Route path="/settings" element={<SettingsPage experiments={experiments} />} />
    </Routes>
  );
}

export default function App() {
  const [fields, setFields] = useState<Field[]>([]);
  const [policies, setPolicies] = useState<Policy[]>([]);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [bootErr, setBootErr] = useState<string | null>(null);
  const [defaultRun, setDefaultRun] = useState("default");

  useEffect(() => {
    Promise.all([
      api<Field[]>("/api/fields"),
      api<Policy[]>("/api/policies"),
      api<Experiment[]>("/api/experiments"),
      api<{ default_run_id?: string; default_field_id?: string; default_policy_id?: string }>("/api/health"),
    ])
      .then(([f, p, e, h]) => {
        setFields(f);
        setPolicies(p);
        setExperiments(e);
        const d = h.default_run_id || e.find((x) => x.default)?.run_id || e[0]?.run_id || "default";
        setDefaultRun(d);
      })
      .catch((e: Error) => setBootErr(e.message));
  }, []);

  return (
    <WorkspaceProvider defaultRunId={defaultRun}>
      <Shell fields={fields} policies={policies} experiments={experiments}>
        <ErrorBanner message={bootErr} />
        <AppRoutes fields={fields} experiments={experiments} />
      </Shell>
    </WorkspaceProvider>
  );
}
