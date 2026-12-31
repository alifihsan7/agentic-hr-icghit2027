// Decision Support (proposal 3.2.8): HR manager menilai tiap rekomendasi yang sudah disetujui di HC2 (diterapkan, diubah, ditolak)
// dan menulis tindakan konkretnya. Bukan gerbang: alur tidak menunggu, dan keputusan bisa diganti kapan saja (yang terbaru berlaku).
import { useEffect, useState } from "react";
import { api, messageOf } from "../api";
import type { Config, Json } from "../types";
import { Approval, programText } from "./Insight";
import { readable } from "./Recommendations";
import { Alert, Empty, Metric } from "./ui";

type Props = { config: Config; values: Json; thread: string; outputDir: string };

function Row({ row, data, labels, by, onSaved }: { row: Json; data: Json; labels: Record<string, string>; by: string; onSaved: () => void }) {
  const [decision, setDecision] = useState<string>(row.review_status === "not_reviewed" ? "" : row.review_status);
  const [note, setNote] = useState<string>(row.note ?? "");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const needsNote = data.note_required.includes(decision);
  const changed = decision !== (row.review_status === "not_reviewed" ? "" : row.review_status) || note !== (row.note ?? "");
  const save = () => {
    setBusy(true); setError(null);
    api.post(`/runs/${data.thread}/decision-support`, { key: row.key, decision, note, by }, { output_dir: data.outputDir })
      .then(onSaved).catch((e) => setError(messageOf(e))).finally(() => setBusy(false));
  };
  const name = `ds-${row.key}`;
  return (
    <article className="rec">
      <header>
        <strong>{row.title}</strong>
        {row.program && <span className="muted small"> · {programText(labels, ...String(row.program).split(" + "))}</span>}
        <span className="tag">{row.review_status === "not_reviewed" ? "belum dinilai" : `${data.decisions[row.review_status]} (${row.id})`}</span>
      </header>
      {row.action && <p className="small">{readable(row.action, labels)}</p>}
      <fieldset className="ds-choice">
        <legend className="sr-only">Keputusan untuk {row.title}</legend>
        {Object.entries(data.decisions as Record<string, string>).map(([id, label]) => (
          <label key={id}><input type="radio" name={name} value={id} checked={decision === id} onChange={() => setDecision(id)} /> {label}</label>
        ))}
      </fieldset>
      <label className="small" htmlFor={`${name}-note`}>{needsNote ? "Tindakan konkret atau alasan (wajib)" : "Catatan (boleh kosong)"}</label>
      <textarea id={`${name}-note`} rows={2} maxLength={data.note_limit} value={note} onChange={(e) => setNote(e.target.value)} />
      {error && <Alert kind="error">{error}</Alert>}
      <button type="button" onClick={save} disabled={busy || !decision || !changed || (needsNote && !note.trim())}>
        {busy ? "Menyimpan…" : "Simpan keputusan"}
      </button>
    </article>
  );
}

export function DecisionSupport({ config, thread, outputDir }: Props) {
  const [data, setData] = useState<Json | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [kind, setKind] = useState<string>("retention_cell");
  const [by, setBy] = useState<string>("");
  const [version, setVersion] = useState(0);
  useEffect(() => {
    api.get<Json>(`/runs/${thread}/decision-support`, { output_dir: outputDir }).then(setData).catch((e) => setError(messageOf(e)));
  }, [thread, outputDir, version]);
  if (error) return <Alert kind="error">{error}</Alert>;
  if (!data) return <p className="muted">Memuat…</p>;
  const intro = (
    <p className="small muted">
      Untuk HR manager: nilai tiap rekomendasi sistem, lalu tulis tindakan konkret yang dipakai. Pilih "diubah" bila rekomendasi dipakai dengan
      penyesuaian, "ditolak" bila tidak dipakai; keduanya wajib diberi catatan. Keputusan bisa diganti; yang terbaru berlaku dan riwayatnya tetap tersimpan.
    </p>
  );
  if (!data.available) return <>{intro}<Empty>{data.reason ?? "Rekomendasi belum tersedia."}</Empty></>;
  const rows: Json[] = data.rows;
  const reviewed = rows.filter((r) => r.review_status !== "not_reviewed").length;
  const shown = rows.filter((r) => r.kind === kind);
  const ctx = { ...data, thread, outputDir };
  return (
    <>
      <Approval config={config} hc2={data.hc2} />
      {data.run_kind === "manual_test" && <Alert kind="info">Alur ini uji alur: keputusan dicatat dengan tanda manual_test dan tidak dihitung sebagai pemakaian sungguhan.</Alert>}
      {intro}
      <div className="metrics">
        <Metric label="Sudah dinilai" value={`${reviewed}/${rows.length}`} />
        {Object.keys(data.decisions).map((d) => <Metric key={d} label={data.decisions[d]} value={String(rows.filter((r) => r.review_status === d).length)} />)}
      </div>
      <label htmlFor="ds-by">Dinilai oleh (nama atau jabatan, boleh kosong)</label>
      <input id="ds-by" type="text" value={by} onChange={(e) => setBy(e.target.value)} style={{ maxWidth: "24rem" }} />
      <div role="tablist" className="tabs" aria-label="Bagian rekomendasi">
        {Object.entries(data.kinds as Record<string, string>).map(([id, label]) => {
          const s = data.summary[id];
          return (
            <button key={id} type="button" role="tab" aria-selected={kind === id} className={kind === id ? "tab active" : "tab"} onClick={() => setKind(id)}>
              {label} <span className="muted">({s.total - s.not_reviewed}/{s.total})</span>
            </button>
          );
        })}
      </div>
      <div role="tabpanel" className="recs">
        {shown.length ? shown.map((r) => (
          <Row key={`${r.key}-${r.id ?? "new"}`} row={r} data={ctx} labels={config.code_labels} by={by} onSaved={() => setVersion((v) => v + 1)} />
        )) : <p className="small muted">Tidak ada rekomendasi di bagian ini.</p>}
      </div>
      <a href={api.url(`/runs/${thread}/decision-support.csv`, { output_dir: outputDir })} download>Unduh status tinjauan (CSV)</a>
      <p className="small muted">Log keputusan: <code>{data.log}</code></p>
    </>
  );
}
