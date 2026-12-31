// Rekomendasi Analytics per unit (sel Retention, posisi, atau individu Development): tindakan tampil, tulisan agen lain di detail.
import type { Json } from "../types";
import { phaseLabel } from "./Charts";

const pct = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toLocaleString("id-ID", { maximumFractionDigits: 1 })}%`);

export const itemsOf = (u: Json): Json[] => (u.recommendations ?? []).filter((x: Json) => x && typeof x === "object");
const DECIMAL_POINT = /(?<!\d)(?<!\d[.,])(\d+)\.(\d{1,2}|\d{4,})(?!\d|[.,]\d)/g;    // 0.17 -> 0,17; 1.470 (ribuan) dibiarkan
/** Kode program, jenis pelatihan, nama kolom, dan istilah Inggris di kalimat agen diganti labelnya; desimal bertitik menjadi koma.
 *  Sama dengan `readable_text` di server; teks asli di berkas hasil tetap. */
export function readable(text: string | null | undefined, labels: Record<string, string>): string {
  if (!text) return text ?? "";
  const codes = Object.keys(labels).map((c) => c.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const named = codes.length ? text.replace(new RegExp(`\\b(${codes.join("|")})\\b`, "g"), (code) => labels[code]) : text;
  return named.replace(DECIMAL_POINT, "$1,$2");
}
export const labelOf = (labels: Record<string, string>, code?: string | null) => (code ? labels[code] ?? code : "");

function heading(u: Json, labels: Record<string, string>): [string, string] {
  if (u.phase) return [`${phaseLabel(u.phase)} × Cluster ${u.cluster}`, `${u.n} orang, ${u.exited} keluar (${pct(u.exit_rate ?? (u.n ? u.exited / u.n : null))})`];
  if (u.level === "position") {
    const [department, role] = String(u.subject).split("|");
    return [role ?? String(u.subject), department && role ? department : "posisi jabatan"];
  }
  const program = [u.program, u.supporting_program].filter(Boolean).map((p: string) => labelOf(labels, p)).join(" + ");
  return [`Karyawan ${u.subject}`, program];
}

export function RecommendationList({ units, labels = {} }: { units: Json[]; labels?: Record<string, string> }) {
  if (!units.length) return <p className="small muted">Agen tidak mencatat rekomendasi.</p>;
  return (
    <div className="recs">
      {units.map((u, i) => {
        const items = itemsOf(u);
        const [title, meta] = heading(u, labels);
        const marked = items.filter((x) => x.evidence_model_features?.length > 0).length;
        return (
          <article key={i} className="rec">
            <header>
              <strong>{title}</strong>{meta && <span className="muted small"> · {meta}</span>}
              {u.revision && <span className="tag" title="Diganti hasil revisi agen atas permintaan data scientist di HC2">direvisi</span>}
              {marked > 0 && <span className="tag" title="Kolom bukti juga fitur model pembentuk cluster: asosiasi, bukan sebab">{marked} dari {items.length} butir memakai fitur model</span>}
            </header>
            <ol>{items.map((x, j) => <li key={j}>{readable(x.action, labels)}</li>)}</ol>
            <details>
              <summary>Alasan dan batasan dari agen</summary>
              {u.summary && <p>{readable(u.summary, labels)}</p>}
              <ol>
                {items.map((x, j) => <li key={j}><span className="muted">bukti: {(x.evidence_columns ?? []).join(", ")}.</span> {readable(x.reason, labels)}</li>)}
              </ol>
              {u.program_basis?.length > 0 && <p className="muted">Dasar program: {u.program_basis.join(", ")}</p>}
              {u.limits && <p><span className="muted">Batasan:</span> {readable(u.limits, labels)}</p>}
            </details>
          </article>
        );
      })}
    </div>
  );
}
