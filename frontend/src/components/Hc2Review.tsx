// Tinjauan rekomendasi di gerbang HC2 untuk data scientist: asumsi analisis dan faktor yang diprioritaskan di atas, lalu rekomendasi
// per fase (Retention: per sel dan karyawan berisiko; Development: per posisi dan per individu).
import { useEffect, useState } from "react";
import { api, messageOf } from "../api";
import type { Config, Json } from "../types";
import { CellMap, cellKey } from "./Charts";
import { programText as programs, shortPhase } from "./Insight";
import { RecommendationList, itemsOf, readable } from "./Recommendations";
import { Alert, Table } from "./ui";

type Phase = "retention" | "development";
type Sub = "cells" | "employees" | "positions" | "individuals";
const FIRST_SUB: Record<Phase, Sub> = { retention: "cells", development: "positions" };
const PHASE_NAME: Record<Phase, string> = { retention: "Retention", development: "Development" };

const score = (x: number | null | undefined) => (x == null ? "" : x.toLocaleString("id-ID", { minimumFractionDigits: 3, maximumFractionDigits: 3 }));
const yesNo = (x: boolean | null | undefined) => (x == null ? "tidak dinilai" : x ? "ya" : "tidak");

function topCell(cells: Json[]): string | undefined {
  const ranked = cells.filter((c) => c.has_recommendation).sort((a, b) => (b.exit_rate ?? 0) - (a.exit_rate ?? 0));
  return ranked.length ? cellKey(ranked[0]) : undefined;
}

function Tabs<T extends string>({ items, value, onChange, label, sub }: {
  items: [T, string, number | null][]; value: T; onChange: (v: T) => void; label: string; sub?: boolean;
}) {
  return (
    <div role="tablist" className={sub ? "tabs sub" : "tabs"} aria-label={label}>
      {items.map(([id, text, n]) => (
        <button key={id} type="button" role="tab" aria-selected={value === id} className={value === id ? "tab active" : "tab"} onClick={() => onChange(id)}>
          {text}{n != null && <span className="muted"> ({n})</span>}
        </button>
      ))}
    </div>
  );
}

function Models({ rows }: { rows: Json[] }) {
  if (!rows.length) return <p className="small muted">Perbandingan model tidak tercatat pada alur ini (alur sebelum metrik disimpan kode).</p>;
  return (
    <Table caption="Model yang dilatih agen Retention: metrik dihitung kode (validasi silang 5 x 3), recall dan F1 metrik utama; dipakai = pembentuk cluster"
           rows={rows.map((r) => ({ model: r.model, konfigurasi: `${r.imbalance}, ambang ${r.threshold}, ${r.features} fitur`,
             recall: score(r.recall), F1: score(r.f1), presisi: score(r.precision), akurasi: score(r.accuracy), "ROC-AUC": score(r.roc_auc),
             "PR-AUC": score(r.pr_auc), dipakai: r.used ? "ya" : "" }))} />
  );
}

function Assumptions({ rows, models }: { rows: Json[]; models: Json[] }) {
  if (!rows.length) return <p className="small muted">Asumsi tidak tersedia: fase Analytics belum berjalan atau gagal.</p>;
  return (
    <>
      {(["retention", "development"] as Phase[]).map((p) => {
        const part = rows.filter((r) => r.phase === p);
        return part.length > 0 && (
          <div key={p}>
            <Table caption={`Fase ${PHASE_NAME[p]}`} rows={part.map((r) => ({ asumsi: r.label, nilai: r.value, sumber: r.source }))} />
            {p === "retention" && <Models rows={models} />}
          </div>
        );
      })}
    </>
  );
}

function Factors({ rows }: { rows: Json[] }) {
  const retention = rows.filter((r) => r.retention_cells + r.retention_programs > 0);
  const development = rows.filter((r) => r.development_positions + r.development_individuals + r.development_program_basis > 0);
  if (!rows.length) return <p className="small muted">Belum ada rekomendasi yang mencatat kolom bukti.</p>;
  return (
    <>
      <p className="small muted">
        Jumlah butir rekomendasi yang memakai tiap kolom sebagai bukti, dari yang paling sering. Periksa kolom yang sering dipakai tanpa
        tuas tindakan, atau yang hanya fitur model: apakah kolom itu berguna untuk keputusan manajerial.
      </p>
      {retention.length > 0 && (
        <Table caption="Fase Retention" rows={retention.map((r) => ({
          kolom: r.column, "butir sel": r.retention_cells, "program karyawan": r.retention_programs,
          "tuas program": (r.levers ?? []).join("; ") || "tidak ada", "fitur model risiko": yesNo(r.model_feature),
        }))} />
      )}
      {development.length > 0 && (
        <Table caption="Fase Development (tanpa model prediksi)" rows={development.map((r) => ({
          kolom: r.column, "butir posisi": r.development_positions, "butir individu": r.development_individuals,
          "dasar program individu": r.development_program_basis,
        }))} />
      )}
    </>
  );
}

export function Hc2Review({ config, values, thread, outputDir, decided = false }: { config: Config; values: Json; thread: string; outputDir: string; decided?: boolean }) {
  const [review, setReview] = useState<Json | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>("retention");
  const [sub, setSub] = useState<Sub>("cells");
  const [picked, setPicked] = useState<string | undefined>();
  useEffect(() => {
    api.get<Json>(`/runs/${thread}/review`, { output_dir: outputDir }).then((r) => { setReview(r); setPicked(topCell(r.cell_map)); })
      .catch((e) => setError(messageOf(e)));
  }, [thread, outputDir]);

  const phases = values?.agent_results?.analytics?.phases ?? {};
  const cells: Json[] = phases.retention?.recommendations ?? [];
  const development: Json[] = phases.development?.recommendations ?? [];
  const positions = development.filter((u) => u.level === "position");
  const individuals = development.filter((u) => u.level === "individual");
  const employees: Json[] = review?.risk_employees ?? [];
  const labels = config.code_labels;
  const chosen = cells.find((c) => cellKey(c) === picked);
  const toDecision = () => document.getElementById("hc-decision")?.scrollIntoView({ behavior: "smooth", block: "start" });
  const choosePhase = (p: Phase) => { setPhase(p); setSub(FIRST_SUB[p]); };

  return (
    <section className="review">
      <div className="review-head">
        <p className="small muted">Batasan umum: {config.general_limits}</p>
        {!decided && <button type="button" className="link" onClick={toDecision}>Langsung ke keputusan</button>}
      </div>
      {error && <Alert kind="error">{error}</Alert>}
      <details open>
        <summary>Asumsi analisis</summary>
        <p className="small muted">Nilai yang dipakai agen dan kode pada alur ini. {decided ? "" : "Koreksi asumsi yang tidak sesuai konteks organisasi lewat keputusan di bawah atau memori."}</p>
        <Assumptions rows={review?.assumptions ?? []} models={review?.models ?? []} />
      </details>
      <details>
        <summary>Faktor yang diprioritaskan</summary>
        <Factors rows={review?.factors ?? []} />
      </details>

      <Tabs label="Fase analisis" value={phase} onChange={choosePhase}
            items={[["retention", "Retention", null], ["development", "Development", null]]} />
      {phase === "retention" && (
        <Tabs sub label="Bagian Retention" value={sub} onChange={setSub}
              items={[["cells", "Per sel", cells.length], ["employees", "Karyawan berisiko", employees.length]]} />
      )}
      {phase === "development" && (
        <Tabs sub label="Bagian Development" value={sub} onChange={setSub}
              items={[["positions", "Per posisi", positions.length], ["individuals", "Per individu", individuals.length]]} />
      )}

      <div role="tabpanel">
        {sub === "cells" && (
          <>
            <p className="small muted">Pilih sel untuk melihat rekomendasinya. Warna = tingkat keluar pada data historis. {config.circular_note}</p>
            {review?.cell_map?.length ? (
              <CellMap cells={review.cell_map} clusters={review.clusters} minCell={review.min_cell} selected={picked} onSelect={(c) => setPicked(cellKey(c))} />
            ) : <p className="small muted">Peta sel tidak tersedia; semua rekomendasi sel ditampilkan.</p>}
            <RecommendationList units={review?.cell_map?.length ? (chosen ? [chosen] : []) : cells} labels={labels} />
          </>
        )}
        {sub === "employees" && (
          employees.length ? (
            <>
              <p className="small muted">
                Karyawan Cluster B dan C yang diberi program retensi, diurutkan dari skor risiko tertinggi. Peringkat dihitung di antara semua
                karyawan. Klik "detail" untuk alasan dan kolom bukti dari agen.
              </p>
              <Table rows={employees.map((r) => ({
                peringkat: r.rank, karyawan: r.EmployeeNumber, skor: score(r.risk_score), cluster: r.cluster, fase: shortPhase(r.career_phase),
                "program + pendamping": programs(labels, r.recommended_retention_program, r.supporting_program),
                tuas: r.retention_focus ?? "", alasan: readable(r.program_reason, labels), "kolom bukti": r.evidence_columns,
              }))} detail={["alasan", "kolom bukti"]} />
            </>
          ) : <p className="small muted">Tidak ada program retensi pada alur ini (cluster tidak terbentuk, permintaan HR membatasi lingkup, atau agen tidak mencatat).</p>
        )}
        {sub === "positions" && <RecommendationList units={positions} labels={labels} />}
        {sub === "individuals" && (
          <>
            <p className="small muted">Klik "detail" untuk tindakan, alasan, dan batasan dari agen.</p>
            <Table rows={individuals.map((u) => ({
              karyawan: u.subject,
              posisi: String(review?.positions?.[u.subject] ?? "").replace("|", " · "),
              "program + pendamping": programs(labels, u.program, u.supporting_program),
              "fokus pelatihan": (u.training_focus ?? []).join(", "),
              tindakan: itemsOf(u).map((x, i) => `${i + 1}. ${readable(x.action, labels)}`).join(" "),
              ringkasan: readable(u.summary, labels),
              alasan: itemsOf(u).map((x, i) => `${i + 1}. ${readable(x.reason, labels)}`).join(" "),
              batasan: readable(u.limits, labels),
            }))} detail={["tindakan", "ringkasan", "alasan", "batasan"]} />
          </>
        )}
      </div>
    </section>
  );
}
