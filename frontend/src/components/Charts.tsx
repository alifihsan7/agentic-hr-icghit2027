// Grafik Insight Retention dalam SVG/HTML polos; warna dari token di styles.css, angka selalu tertulis sehingga warna tidak berdiri sendiri.
import { useRef, useState, type MouseEvent, type ReactNode } from "react";
import type { Json } from "../types";
import { Table } from "./ui";

const pct = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toLocaleString("id-ID", { maximumFractionDigits: 1 })}%`);
const dec = (x: number, digits = 3) => x.toLocaleString("id-ID", { maximumFractionDigits: digits });

export function phaseLabel(phase: string): string {
  const m = /^phase_(\d+)_(\d+)-(\d+)$/.exec(phase);
  return m ? `Fase ${m[1]} · ${m[2]}–${m[3]} thn kerja` : phase;
}

// Bar dengan ujung data membulat 4px; pangkal di garis dasar tetap persegi.
function barRight(x: number, y: number, w: number, h: number, r = 4) {
  const rr = Math.min(r, w, h / 2);
  return `M${x},${y}h${w - rr}a${rr},${rr} 0 0 1 ${rr},${rr}v${h - 2 * rr}a${rr},${rr} 0 0 1 -${rr},${rr}h-${w - rr}z`;
}
function barUp(x: number, y: number, w: number, h: number, r = 4) {
  const rr = Math.min(r, h, w / 2);
  return `M${x},${y + h}v-${h - rr}a${rr},${rr} 0 0 1 ${rr},-${rr}h${w - 2 * rr}a${rr},${rr} 0 0 1 ${rr},${rr}v${h - rr}z`;
}

function useTip() {
  const box = useRef<HTMLDivElement>(null);
  const [tip, setTip] = useState<{ x: number; y: number; text: ReactNode } | null>(null);
  const show = (e: MouseEvent, text: ReactNode) => {
    const r = box.current?.getBoundingClientRect();
    if (r) setTip({ x: e.clientX - r.left, y: e.clientY - r.top, text });
  };
  const layer = tip && <div className="viz-tip" style={{ left: tip.x, top: tip.y }} role="status">{tip.text}</div>;
  return { box, show, hide: () => setTip(null), layer };
}

function Legend({ items }: { items: [string, string][] }) {
  return (
    <ul className="viz-legend">
      {items.map(([cls, label]) => <li key={label}><span className={`viz-swatch ${cls}`} />{label}</li>)}
    </ul>
  );
}

function DataTable({ rows }: { rows: Json[] }) {
  return (
    <details className="viz-data">
      <summary>Tabel data grafik</summary>
      <Table rows={rows} />
    </details>
  );
}

const ROW = 30, BAR = 16, LABEL_W = 26, PANEL_W = 300, VALUE_W = 64;

function ClusterPanel({ title, clusters, value, max, text, reference, onHover, onLeave }: {
  title: string; clusters: Json[]; value: (c: Json) => number | null; max: number; text: (c: Json) => string;
  reference?: { at: number; label: string }; onHover: (e: MouseEvent, c: Json) => void; onLeave: () => void;
}) {
  const plot = PANEL_W - LABEL_W - VALUE_W, top = 22, height = top + clusters.length * ROW + 4;
  const x = (v: number) => LABEL_W + (max ? (v / max) * plot : 0);
  return (
    <figure className="viz-panel">
      <figcaption>{title}</figcaption>
      <svg viewBox={`0 0 ${PANEL_W} ${height}`} role="img" aria-label={`${title}: ${clusters.map((c) => `${c.cluster} ${text(c)}`).join(", ")}`}>
        {reference && (
          <g className="viz-ref">
            <line x1={x(reference.at)} x2={x(reference.at)} y1={top - 6} y2={height - 2} />
            <text x={x(reference.at)} y={top - 10} textAnchor="middle">{reference.label}</text>
          </g>
        )}
        {clusters.map((c, i) => {
          const y = top + i * ROW, v = value(c);
          return (
            <g key={c.cluster} onMouseMove={(e) => onHover(e, c)} onMouseLeave={onLeave}>
              <rect x={0} y={y} width={PANEL_W} height={ROW} className="viz-hit" />
              <text x={0} y={y + ROW / 2 + 5} className="viz-label">{c.cluster}</text>
              {v != null && v > 0 && <path d={barRight(LABEL_W, y + (ROW - BAR) / 2, x(v) - LABEL_W, BAR)} className="viz-bar" />}
              <text x={(v != null ? x(v) : LABEL_W) + 6} y={y + ROW / 2 + 5} className="viz-value">{text(c)}</text>
            </g>
          );
        })}
        <line x1={LABEL_W} x2={LABEL_W} y1={top - 2} y2={height - 2} className="viz-axis" />
      </svg>
    </figure>
  );
}

export function ClusterCharts({ clusters, threshold }: { clusters: Json[]; threshold: number }) {
  const { box, show, hide, layer } = useTip();
  const total = clusters.reduce((s, c) => s + c.n, 0);
  const exited = clusters.every((c) => c.exited != null) ? clusters.reduce((s, c) => s + c.exited, 0) : null;
  const hover = (e: MouseEvent, c: Json) => show(e, <>
    <strong>Cluster {c.cluster}</strong> · {c.meaning}<br />
    {c.n} karyawan{c.exited != null && `, ${c.exited} keluar (${pct(c.exit_rate)})`}<br />
    rerata skor risiko {c.mean_risk_score == null ? "–" : dec(c.mean_risk_score)}
  </>);
  const common = { clusters, onHover: hover, onLeave: hide };
  return (
    <div className="viz" ref={box}>
      <div className="viz-panels">
        <ClusterPanel title="Jumlah karyawan" value={(c) => c.n} max={Math.max(...clusters.map((c) => c.n))} text={(c) => String(c.n)} {...common} />
        {exited != null && (
          <ClusterPanel title="Tingkat keluar" value={(c) => c.exit_rate} max={1} text={(c) => pct(c.exit_rate)}
            reference={{ at: exited / total, label: `semua ${pct(exited / total)}` }} {...common} />
        )}
        <ClusterPanel title="Rerata skor risiko" value={(c) => c.mean_risk_score} max={1}
          text={(c) => (c.mean_risk_score == null ? "–" : dec(c.mean_risk_score))} reference={{ at: threshold, label: `ambang ${dec(threshold)}` }} {...common} />
      </div>
      {layer}
    </div>
  );
}

const H = { w: 640, h: 250, l: 44, r: 12, t: 26, b: 34 };

function niceStep(max: number) {
  const raw = max / 4, p = 10 ** Math.floor(Math.log10(raw || 1));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? raw;
}

export function RiskHistogram({ bins, threshold }: { bins: Json[]; threshold: number }) {
  const { box, show, hide, layer } = useTip();
  const labelled = bins.every((b) => b.exited != null);
  const plotW = H.w - H.l - H.r, plotH = H.h - H.t - H.b;
  const max = Math.max(...bins.map((b) => b.n), 1), step = niceStep(max), top = Math.ceil(max / step) * step;
  const x = (v: number) => H.l + v * plotW, y = (v: number) => H.t + plotH - (v / top) * plotH;
  const slot = plotW / bins.length, gap = 2;
  const ticks = Array.from({ length: Math.round(top / step) + 1 }, (_, i) => i * step);
  return (
    <div className="viz" ref={box}>
      {labelled && <Legend items={[["viz-stayed", "Bertahan"], ["viz-exited", "Keluar"]]} />}
      <svg viewBox={`0 0 ${H.w} ${H.h}`} role="img" aria-label="Histogram skor risiko per selang 0,05; tabel data di bawah grafik">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={H.l} x2={H.w - H.r} y1={y(t)} y2={y(t)} className={t ? "viz-grid" : "viz-axis"} />
            <text x={H.l - 6} y={y(t) + 4} textAnchor="end" className="viz-tick">{t}</text>
          </g>
        ))}
        {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => <text key={t} x={x(t)} y={H.h - H.b + 16} textAnchor="middle" className="viz-tick">{dec(t, 1)}</text>)}
        <text x={H.l + plotW / 2} y={H.h - 2} textAnchor="middle" className="viz-tick">skor risiko (out-of-fold)</text>
        {bins.map((b, i) => {
          const bx = H.l + i * slot + gap / 2, bw = slot - gap;
          const stayed = labelled ? b.n - b.exited : b.n, hStayed = y(0) - y(stayed), hExited = labelled ? y(0) - y(b.exited) : 0;
          const tip = <>Skor {dec(b.start, 2)}–{dec(b.end, 2)}<br />{b.n} karyawan{labelled && `, ${b.exited} keluar (${pct(b.exit_rate)})`}</>;
          return (
            <g key={i} onMouseMove={(e) => show(e, tip)} onMouseLeave={hide}>
              <rect x={H.l + i * slot} y={H.t} width={slot} height={plotH} className="viz-hit" />
              {stayed > 0 && <path d={hExited > 0 ? `M${bx},${y(0) - hStayed}h${bw}v${hStayed}h-${bw}z` : barUp(bx, y(0) - hStayed, bw, hStayed)} className="viz-stayed" />}
              {hExited > 0 && <path d={barUp(bx, y(0) - hStayed - hExited - (stayed > 0 ? gap : 0), bw, hExited)} className="viz-exited" />}
            </g>
          );
        })}
        <g className="viz-ref">
          <line x1={x(threshold)} x2={x(threshold)} y1={H.t - 8} y2={y(0)} />
          <text x={x(threshold) + 4} y={H.t - 12}>ambang risiko tinggi {dec(threshold)}</text>
        </g>
      </svg>
      {layer}
      <DataTable rows={bins.map((b) => ({ selang: `${dec(b.start, 2)}–${dec(b.end, 2)}`, karyawan: b.n, keluar: b.exited, tingkat_keluar: pct(b.exit_rate) }))} />
    </div>
  );
}

const HEAT = [0.1, 0.2, 0.4, 0.6];
const HEAT_LABELS = ["< 10%", "10–20%", "20–40%", "40–60%", "≥ 60%"];
const heatClass = (rate: number) => `heat-${HEAT.filter((t) => rate >= t).length}`;

export const cellKey = (c: Json) => `${c.phase}|${c.cluster}`;

/** `onSelect`: sel yang punya rekomendasi menjadi tombol; `selected` = cellKey sel terpilih. */
export function CellMap({ cells, clusters, minCell, selected, onSelect }: {
  cells: Json[]; clusters: Json[]; minCell: number; selected?: string; onSelect?: (c: Json) => void;
}) {
  const { box, show, hide, layer } = useTip();
  const phases = [...new Set(cells.map((c) => c.phase))];
  const labelled = cells.every((c) => c.exited != null);
  return (
    <div className="viz" ref={box}>
      <Legend items={[...(labelled ? HEAT_LABELS.map((l, i) => [`heat-${i}`, `keluar ${l}`] as [string, string]) : []),
        ["viz-norec", "tanpa rekomendasi sel"]]} />
      <div className="cellmap" role="table" aria-label="Fase karier x cluster: jumlah karyawan dan tingkat keluar">
        <div role="row" className="cellmap-row">
          <span role="columnheader" />
          {clusters.map((c) => <span key={c.cluster} role="columnheader" className="cellmap-head"><strong>{c.cluster}</strong><small>{c.meaning}</small></span>)}
        </div>
        {phases.map((p) => (
          <div key={p} role="row" className="cellmap-row">
            <span role="rowheader" className="cellmap-phase">{phaseLabel(p)}</span>
            {cells.filter((c) => c.phase === p).map((c) => {
              const pickable = Boolean(onSelect && c.has_recommendation);
              const cls = ["cellmap-cell", c.n && labelled ? heatClass(c.exit_rate) : "heat-none", c.has_recommendation ? "" : "viz-norec",
                pickable ? "pickable" : "", selected === cellKey(c) ? "picked" : ""].join(" ");
              const tip = <>{phaseLabel(p)} · Cluster {c.cluster}<br />{c.n} karyawan{labelled && c.n > 0 && `, ${c.exited} keluar (${pct(c.exit_rate)})`}<br />
                {c.has_recommendation ? "ada rekomendasi sel" : c.n < minCell ? `tanpa rekomendasi: di bawah ${minCell} karyawan` : "tanpa rekomendasi sel"}</>;
              const body = <>
                {c.n ? <><span className="cellmap-rate">{labelled ? pct(c.exit_rate) : "–"}</span><span className="cellmap-n">{c.n} orang</span></>
                  : <span className="cellmap-n">kosong</span>}
                {!c.has_recommendation && c.n > 0 && <span className="cellmap-note">{c.n < minCell ? `< ${minCell} orang` : "tanpa rekomendasi"}</span>}
              </>;
              return pickable ? (
                <button key={c.cluster} type="button" role="cell" className={cls} aria-pressed={selected === cellKey(c)}
                  aria-label={`${phaseLabel(p)}, Cluster ${c.cluster}: tampilkan rekomendasi`}
                  onClick={() => onSelect?.(c)} onMouseMove={(e) => show(e, tip)} onMouseLeave={hide}>{body}</button>
              ) : (
                <span key={c.cluster} role="cell" className={cls} onMouseMove={(e) => show(e, tip)} onMouseLeave={hide}>{body}</span>
              );
            })}
          </div>
        ))}
      </div>
      {layer}
      <DataTable rows={cells.map((c) => ({ fase: phaseLabel(c.phase), cluster: c.cluster, karyawan: c.n, keluar: c.exited, tingkat_keluar: pct(c.exit_rate),
        rekomendasi_sel: c.has_recommendation ? "ada" : "tidak ada" }))} />
    </div>
  );
}
