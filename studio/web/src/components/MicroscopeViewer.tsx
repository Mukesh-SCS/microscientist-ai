import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Maximize2, RotateCcw, Scan, Square, ZoomIn, ZoomOut } from "lucide-react";
import { Badge, Button, Card } from "./ui";

export type RoiBox = {
  rank: number;
  r0: number;
  c0: number;
  r1: number;
  c1: number;
  region_id?: string;
};

type Props = {
  title: string;
  src: string;
  badge?: string;
  caption?: string;
  rois?: RoiBox[];
  activeRank?: number | null;
  onSelectRoi?: (rank: number) => void;
  arrayHint?: { height: number; width: number };
  pitchUm?: number;
  syncDisabled?: boolean;
  registration?: string;
};

const CMAPS: Record<string, string> = {
  gray: "grayscale(1)",
  "high contrast": "grayscale(1) contrast(1.25)",
};

/** Zoom relative to natural image pixels (1 = actual size). */
export function MicroscopeViewer({
  title,
  src,
  badge,
  caption,
  rois = [],
  activeRank,
  onSelectRoi,
  arrayHint,
  pitchUm,
  syncDisabled = true,
  registration,
}: Props) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [cmap, setCmap] = useState<keyof typeof CMAPS>("gray");
  const [fullscreen, setFullscreen] = useState(false);
  const [hover, setHover] = useState<{ x: number; y: number; px?: number; py?: number } | null>(null);
  const [err, setErr] = useState(false);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const drag = useRef<{ x: number; y: number; px: number; py: number } | null>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const [viewportSize, setViewportSize] = useState({ w: 0, h: 0 });

  const measureViewport = useCallback(() => {
    const el = viewportRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    setViewportSize({ w: r.width, h: r.height });
  }, []);

  useLayoutEffect(() => {
    measureViewport();
    const el = viewportRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => measureViewport());
    ro.observe(el);
    return () => ro.disconnect();
  }, [measureViewport, fullscreen]);

  const fitZoom = useMemo(() => {
    if (!natural || viewportSize.w < 8 || viewportSize.h < 8) return 1;
    const pad = 8;
    return Math.min((viewportSize.w - pad) / natural.w, (viewportSize.h - pad) / natural.h);
  }, [natural, viewportSize]);

  const fitToView = useCallback(() => {
    setPan({ x: 0, y: 0 });
    setZoom(Number.isFinite(fitZoom) && fitZoom > 0 ? fitZoom : 1);
  }, [fitZoom]);

  const actualSize = useCallback(() => {
    setPan({ x: 0, y: 0 });
    setZoom(1);
  }, []);

  useEffect(() => {
    setErr(false);
    setNatural(null);
    setHover(null);
    setPan({ x: 0, y: 0 });
  }, [src]);

  // Fit once when a new image’s natural size is known (keeps ROI % overlays aligned).
  useEffect(() => {
    if (!natural || viewportSize.w < 8) return;
    setPan({ x: 0, y: 0 });
    setZoom(Number.isFinite(fitZoom) && fitZoom > 0 ? fitZoom : 1);
    // Intentionally omit viewportSize from deps so manual zoom survives window resize;
    // users can press Fit. Re-run when the image identity/size changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src, natural?.w, natural?.h]);

  const filter = useMemo(
    () => `${CMAPS[cmap]} brightness(${brightness}%) contrast(${contrast}%)`,
    [cmap, brightness, contrast],
  );

  const reset = () => {
    setBrightness(100);
    setContrast(100);
    setCmap("gray");
    fitToView();
  };

  const overlay = arrayHint
    ? rois.map((r) => {
        const left = (r.c0 / arrayHint.width) * 100;
        const top = (r.r0 / arrayHint.height) * 100;
        const width = ((r.c1 - r.c0) / arrayHint.width) * 100;
        const height = ((r.r1 - r.r0) / arrayHint.height) * 100;
        return { ...r, left, top, width, height };
      })
    : [];

  const zoomLabel = natural
    ? `${Math.round((zoom / (fitZoom || 1)) * 100)}% of fit · ${Math.round(zoom * 100)}% actual`
    : `${Math.round(zoom * 100)}%`;

  return (
    <Card
      className={fullscreen ? "fixed inset-3 z-50 flex flex-col" : "flex flex-col"}
      title={title}
      action={
        <div className="flex items-center gap-2">
          {badge ? <Badge tone="warn">{badge}</Badge> : null}
          {syncDisabled ? <Badge>Sync off{registration && " · " + registration}</Badge> : <Badge tone="ok">Synced</Badge>}
        </div>
      }
    >
      <div className="flex flex-wrap items-center gap-1 border-b border-line px-2 py-1.5">
        <Button type="button" variant="ghost" onClick={() => setZoom((z) => Math.min(16, z * 1.25))} title="Zoom in">
          <ZoomIn className="h-3.5 w-3.5" />
        </Button>
        <Button type="button" variant="ghost" onClick={() => setZoom((z) => Math.max(0.05, z / 1.25))} title="Zoom out">
          <ZoomOut className="h-3.5 w-3.5" />
        </Button>
        <Button type="button" variant="ghost" onClick={fitToView} title="Fit to view">
          <Scan className="h-3.5 w-3.5" />
          <span className="ml-1 hidden sm:inline text-[11px]">Fit</span>
        </Button>
        <Button type="button" variant="ghost" onClick={actualSize} title="Actual size (1 image px ≈ 1 CSS px)">
          <Square className="h-3.5 w-3.5" />
          <span className="ml-1 hidden sm:inline text-[11px]">1:1</span>
        </Button>
        <Button type="button" variant="ghost" onClick={reset} title="Reset view and display">
          <RotateCcw className="h-3.5 w-3.5" />
        </Button>
        <Button type="button" variant="ghost" onClick={() => setFullscreen((f) => !f)} title="Fullscreen">
          <Maximize2 className="h-3.5 w-3.5" />
        </Button>
        <span className="ml-1 text-[10px] text-muted tabular-nums" title="Zoom relative to natural pixels">
          {zoomLabel}
        </span>
        <label className="ml-2 flex items-center gap-1 text-[11px] text-muted">
          Bright
          <input type="range" min={50} max={150} value={brightness} onChange={(e) => setBrightness(+e.target.value)} />
        </label>
        <label className="flex items-center gap-1 text-[11px] text-muted">
          Contrast
          <input type="range" min={50} max={180} value={contrast} onChange={(e) => setContrast(+e.target.value)} />
        </label>
        <select
          className="rounded border border-line bg-canvas px-1 py-0.5 text-[11px]"
          value={cmap}
          onChange={(e) => setCmap(e.target.value as keyof typeof CMAPS)}
        >
          {Object.keys(CMAPS).map((k) => (
            <option key={k} value={k}>
              {k}
            </option>
          ))}
        </select>
      </div>

      <div
        ref={viewportRef}
        className="relative h-[clamp(300px,55vh,760px)] cursor-grab overflow-hidden bg-canvas active:cursor-grabbing"
        onWheel={(e) => {
          e.preventDefault();
          setZoom((z) => Math.min(16, Math.max(0.05, z * (e.deltaY < 0 ? 1.1 : 0.9))));
        }}
        onMouseDown={(e) => {
          drag.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
        }}
        onMouseUp={() => {
          drag.current = null;
        }}
        onMouseLeave={() => {
          drag.current = null;
          setHover(null);
        }}
        onMouseMove={(e) => {
          if (drag.current) {
            setPan({
              x: drag.current.px + (e.clientX - drag.current.x),
              y: drag.current.py + (e.clientY - drag.current.y),
            });
          }
          const rect = imageRef.current?.getBoundingClientRect();
          if (!rect || !arrayHint || rect.width <= 0 || rect.height <= 0) return;
          const nx = (e.clientX - rect.left) / rect.width;
          const ny = (e.clientY - rect.top) / rect.height;
          if (nx < 0 || nx >= 1 || ny < 0 || ny >= 1) {
            setHover(null);
            return;
          }
          setHover({
            x: e.clientX - rect.left,
            y: e.clientY - rect.top,
            px: Math.floor(nx * arrayHint.width),
            py: Math.floor(ny * arrayHint.height),
          });
        }}
      >
        {!err ? (
          <div
            className="absolute inset-0 flex items-center justify-center"
            style={{ transform: `translate(${pan.x}px,${pan.y}px) scale(${zoom})`, transformOrigin: "center center" }}
          >
            <div className="relative" style={{ width: natural?.w, height: natural?.h }}>
              <img
                ref={imageRef}
                src={src}
                alt={title}
                style={{
                  filter,
                  width: natural?.w ?? "auto",
                  height: natural?.h ?? "auto",
                  maxWidth: "none",
                  maxHeight: "none",
                }}
                className="block select-none"
                onLoad={(e) => {
                  const img = e.currentTarget;
                  setNatural({ w: img.naturalWidth, h: img.naturalHeight });
                }}
                onError={() => setErr(true)}
                draggable={false}
              />
              {overlay.map((r) => (
                <button
                  key={r.rank}
                  type="button"
                  title={`ROI ${r.rank}`}
                  onClick={(ev) => {
                    ev.stopPropagation();
                    onSelectRoi?.(r.rank);
                  }}
                  className="absolute border-2 text-[10px] font-semibold leading-none text-white"
                  style={{
                    left: `${r.left}%`,
                    top: `${r.top}%`,
                    width: `${r.width}%`,
                    height: `${r.height}%`,
                    borderColor: activeRank === r.rank ? "#f0a202" : "#2dd4bf",
                    background: activeRank === r.rank ? "rgba(240,162,2,0.2)" : "rgba(45,212,191,0.12)",
                    textShadow: "0 0 2px #000",
                  }}
                >
                  <span className="absolute left-0.5 top-0.5">R{r.rank}</span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="flex h-full items-center justify-center p-3 text-center text-xs text-muted">
            Channel unavailable (missing local data or modality). Frozen tables remain usable.
          </div>
        )}
        {hover?.px != null && (
          <div className="pointer-events-none absolute left-2 top-2 rounded bg-canvas/80 px-2 py-1 text-[10px] text-ink">
            px ({hover.px}, {hover.py}){pitchUm != null ? ` · local x ≈ ${(hover.px * pitchUm).toFixed(2)} µm` : ""}
          </div>
        )}
      </div>
      {caption ? <p className="border-t border-line px-3 py-1.5 text-[11px] text-muted">{caption}</p> : null}
    </Card>
  );
}
