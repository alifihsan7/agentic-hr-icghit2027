// Tinjauan gerbang HC1 untuk data scientist: ringkasan pemeriksa di atas, lalu tab fitur domain dan konteks O*NET, satu baris per butir.
import { Fragment, useState } from "react";
import type { Json } from "../types";
import { readable } from "./Recommendations";
import { Alert, Metric } from "./ui";

type Tab = "features" | "context";
type Check = [string, string, string];

const CHECK_TEXT: Record<string, (m: string) => string> = {
  similar_column: (m) => `mirip kolom asal: ${m.replace("similar to original column: ", "")}`,
  similar_feature: (m) => `mirip fitur lain: ${m.replace("similar to feature ", "")}`,
};

/** Catatan pemeriksa dalam kalimat; catatan sumber belum diverifikasi ditulis sekali di atas tabel, jadi dilewati di sini. */
function findings(checks: Check[] = []): { text: string; error: boolean }[] {
  return checks.filter(([, kind]) => kind !== "source")
    .map(([level, kind, message]) => ({ text: CHECK_TEXT[kind]?.(message) ?? message, error: level === "error" }));
}

function Expandable({ cols, rows }: { cols: string[]; rows: { key: string; cells: React.ReactNode[]; detail: React.ReactNode; flagged?: boolean }[] }) {
  const [open, setOpen] = useState<Set<string>>(new Set());
  const toggle = (k: string) => setOpen((s) => { const n = new Set(s); n.has(k) ? n.delete(k) : n.add(k); return n; });
  return (
    <div className="table-wrap">
      <table>
        <thead><tr>{cols.map((c) => <th key={c} scope="col">{c}</th>)}<th scope="col"><span className="sr-only">detail</span></th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <Fragment key={r.key}>
              <tr className={r.flagged ? "flagged" : undefined}>
                {r.cells.map((c, i) => <td key={i}>{c}</td>)}
                <td><button type="button" className="link" aria-expanded={open.has(r.key)} onClick={() => toggle(r.key)}>{open.has(r.key) ? "tutup" : "detail"}</button></td>
              </tr>
              {open.has(r.key) && <tr className="row-detail"><td colSpan={cols.length + 1}>{r.detail}</td></tr>}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** `decided`: tampilan baca-saja sesudah gerbang dijawab, dengan fitur yang dipakai dan pasangan yang ditolak di HC1. */
export function Hc1Review({ gate, values, labels, selecting, features, toggleFeature, rejected, toggleContext, decided }: {
  gate: Json; values: Json; labels: Record<string, string>; selecting: boolean; features: string[]; toggleFeature: (name: string) => void;
  rejected: string[]; toggleContext: (pair: string) => void; decided?: { features?: string[]; rejected: string[] };
}) {
  const proposals: Json[] = gate.feature_proposals ?? [];
  const records: Json[] = gate.context?.records ?? [];
  const unavailable: Json[] = gate.context?.unavailable ?? [];
  const issues: Record<string, string[]> = gate.context_checks?.issues ?? {};
  const [tab, setTab] = useState<Tab>(proposals.length ? "features" : "context");
  const validation = values?.validation ?? {};
  const agent = values?.agent_results?.validation;
  const flagged = proposals.filter((p) => findings(gate.feature_checks?.[p.name]).length > 0);
  const unverified = proposals.filter((p) => p.source_status !== "verified").length;
  const ordered = [...flagged, ...proposals.filter((p) => !flagged.includes(p))];
  const pairKey = (r: Json) => `${r.department}|${r.job_role}`;
  const toDecision = () => document.getElementById("hc-decision")?.scrollIntoView({ behavior: "smooth", block: "start" });
  const tabs: [Tab, string, number][] = [["features", "Fitur domain", proposals.length], ["context", "Konteks O*NET", records.length]];

  return (
    <section className="review">
      <div className="review-head">
        <p className="small muted">{decided ? "Isi yang ditinjau saat gerbang dijawab." : "Periksa hasil Enrichment dan Validation, lalu putuskan. Memilih fitur dan menolak pasangan konteks dilakukan lewat \"setuju dengan koreksi\"."}</p>
        {!decided && <button type="button" className="link" onClick={toDecision}>Langsung ke keputusan</button>}
      </div>
      <div className="metrics">
        <Metric label="Baris dengan isu" value={`${validation.affected_rows ?? 0}/${validation.rows ?? "?"}`} note="pemeriksa kode Validation" />
        {agent && <Metric label="Temuan agen Validation" value={String(agent.findings ?? 0)} />}
        <Metric label="Konteks tercatat" value={`${records.length}/${records.length + unavailable.length}`} note={`${Object.keys(issues).length} pasangan dengan isu`} />
        <Metric label="Fitur diusulkan" value={String(proposals.length)} note={`${flagged.length} ditandai pemeriksa`} />
      </div>
      <div role="tablist" className="tabs" aria-label="Bagian HC1">
        {tabs.filter(([, , n]) => n > 0).map(([id, label, n]) => (
          <button key={id} type="button" role="tab" aria-selected={tab === id} className={tab === id ? "tab active" : "tab"} onClick={() => setTab(id)}>
            {label} <span className="muted">({n})</span>
          </button>
        ))}
      </div>
      <div role="tabpanel">
        {tab === "features" && (
          <>
            <p className="small muted">
              Fitur yang ditandai pemeriksa ada di atas. {unverified > 0 && `Sumber teori ${unverified} fitur belum diverifikasi manusia. `}
              {selecting ? "Centang fitur yang dipakai; boleh kosong." : "Klik \"detail\" untuk teori dan alasan agen."}
            </p>
            <Expandable cols={[...(selecting ? ["pakai"] : []), ...(decided?.features ? ["dipakai"] : []), "fitur", "rumus", "catatan pemeriksa"]} rows={ordered.map((p) => {
              const notes = findings(gate.feature_checks?.[p.name]);
              return {
                key: p.name, flagged: notes.length > 0,
                cells: [
                  ...(selecting ? [<input type="checkbox" aria-label={`pakai ${p.name}`} checked={features.includes(p.name)} onChange={() => toggleFeature(p.name)} />] : []),
                  ...(decided?.features ? [decided.features.includes(p.name) ? "ya" : <span className="bad">tidak</span>] : []),
                  <span className="mono">{p.name}</span>, <code>{p.formula}</code>,
                  notes.length ? notes.map((n) => <div key={n.text} className={n.error ? "bad" : undefined}>{n.text}</div>) : <span className="muted">tidak ada</span>,
                ],
                detail: <dl className="kv"><dt>teori</dt><dd>{p.theory}</dd><dt>alasan agen</dt><dd>{p.reason}</dd>
                  <dt>kolom</dt><dd>{(p.columns_used ?? []).join(", ")}{p.uses_group_median ? " (median kelompok)" : ""}</dd></dl>,
              };
            })} />
          </>
        )}
        {tab === "context" && (
          <>
            <p className="small muted">Isi dipilih agen dari halaman O*NET; tren dan pendidikan diisi kode. {selecting ? "Centang pasangan yang isinya Anda tolak." : "Klik \"detail\" untuk kompetensi, pelatihan, dan sumber."}</p>
            <Expandable cols={[...(selecting ? ["tolak"] : []), ...(decided ? ["ditolak"] : []), "jabatan", "O*NET", "tren", "pendidikan"]} rows={records.map((r) => ({
              key: pairKey(r), flagged: !!issues[pairKey(r)],
              cells: [
                ...(selecting ? [<input type="checkbox" aria-label={`tolak ${r.job_role} ${r.department}`} checked={rejected.includes(pairKey(r))} onChange={() => toggleContext(pairKey(r))} />] : []),
                ...(decided ? [decided.rejected.includes(pairKey(r)) ? <span className="bad">ya</span> : "tidak"] : []),
                <><strong>{r.job_role}</strong><div className="small muted">{r.department}</div>{issues[pairKey(r)] && <div className="bad small">{issues[pairKey(r)].join("; ")}</div>}</>,
                <><span className="mono">{r.occupation_code}</span><div className="small">{r.occupation_title}</div></>,
                <>{r.market_trend}<div className="small muted">{r.projected_growth ?? ""}</div></>,
                r.typical_education?.item ?? "tidak ada",
              ],
              detail: <dl className="kv">
                <dt>kompetensi</dt><dd>{(r.key_competencies ?? []).map((c: Json) => c.item).join(", ")}</dd>
                <dt>jabatan lanjutan</dt><dd>{(r.typical_next_roles ?? []).map((c: Json) => c.item).join(", ")}</dd>
                <dt>pelatihan</dt><dd>{(r.training_types ?? []).map((c: Json) => `${readable(c.category, labels)}: ${c.evidence}`).join(" | ")}</dd>
                <dt>sumber</dt><dd><a href={r.source_url} target="_blank" rel="noreferrer">{r.source_url}</a> (diambil {r.retrieved_date}). {r.attribution}</dd>
              </dl>,
            }))} />
            {unavailable.length > 0 && (
              <Alert kind="warning">Tidak tersedia (halaman gagal dibaca): {unavailable.map((u: Json) => `${u.job_role} · ${u.department} (${u.reason})`).join("; ")}</Alert>
            )}
          </>
        )}
      </div>
    </section>
  );
}
