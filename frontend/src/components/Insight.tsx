// Insight untuk HR manager (proposal 3.2.7): hasil yang sudah disetujui data scientist di HC2, dalam bahasa HR. Rincian teknis
// (model, ambang, nama kolom) dilipat di "Catatan teknis".
import { api } from "../api";
import type { Config, Json } from "../types";
import { CellMap, ClusterCharts, RiskHistogram } from "./Charts";
import { RecommendationList, itemsOf, labelOf, readable } from "./Recommendations";
import { Alert, Empty, Metric, Table } from "./ui";

export const GROUP_NAMES: Record<string, string> = {
  A: "Berprestasi dan cenderung bertahan",
  B: "Kinerja kurang dan berisiko keluar",
  C: "Berprestasi tetapi berisiko keluar",
  D: "Kinerja kurang dan cenderung bertahan",
};
const PRIORITY_NAMES: Record<string, string> = { high: "Prioritas tinggi", medium: "Prioritas sedang", low: "Prioritas rendah" };

export const shortPhase = (phase?: string) => {
  const m = /^phase_\d+_(\d+)-(\d+)$/.exec(phase ?? "");
  return m ? `${m[1]}-${m[2]} thn` : phase ?? "";
};
export const programText = (labels: Record<string, string>, ...codes: (string | null | undefined)[]) =>
  codes.filter(Boolean).map((p) => labelOf(labels, p)).join(" + ");
const count = (clusters: Json[], ids: string[]) => clusters.filter((c) => ids.includes(c.cluster)).reduce((n, c) => n + (c.n ?? 0), 0);
const score = (x?: number | null) => (x == null ? "" : x.toLocaleString("id-ID", { minimumFractionDigits: 3, maximumFractionDigits: 3 }));

export function Approval({ config, hc2 }: { config: Config; hc2: Json }) {
  if (!hc2) return null;
  const label = config.decision_labels[hc2.decision] ?? hc2.decision;
  return (
    <Alert kind={hc2.decision === "revise" ? "warning" : "success"}>
      Rekomendasi di halaman ini sudah ditinjau data scientist dan diputuskan "{label}" di {hc2.id}.
      {hc2.decision === "revise" && hc2.reason && <> Koreksi data scientist: {hc2.reason}</>}
    </Alert>
  );
}

export function Insight({ config, ins, thread, outputDir }: { config: Config; ins: Json; thread: string; outputDir: string }) {
  const intro = (
    <p className="small muted">
      Ringkasan risiko keluar dan kebutuhan pengembangan karyawan, dari data historis perusahaan. Batasan umum: {config.general_limits}
    </p>
  );
  if (!ins.available) return <>{intro}<Empty>{ins.reason}</Empty></>;
  const r = ins.retention, d = ins.development, labels = config.code_labels;
  const revised = [...(r.cells ?? []), ...(d?.position ?? []), ...(d?.individual ?? [])].filter((u: Json) => u.revision).length;
  return (
    <div className="insight">
      <Approval config={config} hc2={ins.hc2} />
      {revised > 0 && <p className="small muted">{revised} rekomendasi direvisi agen atas permintaan data scientist di HC2 (bertanda "direvisi").</p>}
      {intro}

      <h2 style={{ marginTop: "1rem" }}>Retention: risiko karyawan keluar</h2>
      {!r.available ? <Alert kind="info">{r.reason}</Alert> : (
        <>
          <div className="metrics">
            <Metric label="Karyawan dianalisis" value={String(r.employees_total)} />
            <Metric label="Berisiko keluar" value={String(count(r.clusters, ["B", "C"]))} note="kelompok B dan C" />
            <Metric label="Berprestasi tetapi berisiko" value={String(count(r.clusters, ["C"]))} note="kelompok C, prioritas dipertahankan" />
            <Metric label="Diberi program retensi" value={String(r.with_program)} note="berisiko tertinggi" />
            {r.turnover_benchmark?.internal_percent != null && (
              <Metric label="Keluar (data historis)" value={`${r.turnover_benchmark.internal_percent.toLocaleString("id-ID")}%`}
                      note={`pembanding: ${r.turnover_benchmark.percent.toLocaleString("id-ID")}% ${r.turnover_benchmark.label}`} />
            )}
          </div>
          {r.turnover_benchmark && (
            <p className="small muted">
              Sumber pembanding: <a href={r.turnover_benchmark.url} target="_blank" rel="noreferrer">{r.turnover_benchmark.source}</a>. Ini {r.turnover_benchmark.note}.
            </p>
          )}
          <h3>Kelompok karyawan</h3>
          <p className="small muted">Karyawan dikelompokkan menurut kinerja dan tingkat risiko keluar:</p>
          <ul className="small">
            {["A", "B", "C", "D"].map((c) => <li key={c}><strong>Kelompok {c}</strong>: {GROUP_NAMES[c]}</li>)}
          </ul>
          <ClusterCharts clusters={r.clusters} threshold={r.cluster_settings.threshold} />
          <h3>Sebaran tingkat risiko</h3>
          <p className="small muted">Karyawan di kanan garis masuk kelompok berisiko (B atau C). Warna oranye: karyawan yang benar-benar keluar pada data historis.</p>
          <RiskHistogram bins={r.histogram} threshold={r.cluster_settings.threshold} />
          <h3>Karyawan dengan risiko keluar tertinggi ({r.top.length} teratas)</h3>
          <p className="small muted">
            Skor risiko 0 sampai 1; makin tinggi, makin mirip dengan karyawan yang keluar pada data historis. Program retensi hanya disusun
            untuk {r.with_program} karyawan kelompok B dan C berisiko tertinggi. Klik "detail" untuk alasan dan rekomendasi kelompoknya.
          </p>
          <Table rows={r.top.map((e: Json) => ({
            peringkat: e.rank, karyawan: e.EmployeeNumber, skor: score(e.risk_score), kelompok: e.cluster, "masa kerja": shortPhase(e.career_phase),
            "program retensi": programText(labels, e.recommended_retention_program, e.supporting_program) || "tidak ada",
            tindakan: e.retention_focus ?? "", alasan: readable(e.program_reason, labels), "rekomendasi kelompoknya": readable(e.cell_recommendation, labels),
          }))} detail={["alasan", "rekomendasi kelompoknya"]} />
          <a href={api.url(`/runs/${thread}/insight.csv`, { output_dir: outputDir })} download>Unduh daftar semua karyawan (CSV)</a>
          <details style={{ marginTop: ".8rem" }}>
            <summary>Daftar program retensi</summary>
            <p className="small muted">Program dipilih dari daftar tetap ini. Program pendamping hanya ada bila karyawan punya alasan tersendiri untuknya.</p>
            <Table rows={config.programs.map((p) => ({ program: p.name, tindakan: p.action, sumber: p.source,
              peran: p.supporting_only ? "hanya pendamping" : "utama atau pendamping" }))} />
          </details>
          <h3>Rekomendasi per kelompok dan masa kerja</h3>
          <p className="small muted">Warna menunjukkan persentase karyawan yang keluar. Kotak bergaris putus tidak punya rekomendasi; kelompok di bawah {r.min_cell} orang tidak dianalisis.</p>
          <CellMap cells={r.cell_map} clusters={r.clusters} minCell={r.min_cell} />
          <RecommendationList units={r.cells} labels={labels} />
          <details>
            <summary>Catatan teknis</summary>
            <p className="small">
              Model skor risiko {r.cluster_settings.model}; ambang risiko tinggi {r.cluster_settings.threshold} (ditetapkan manusia, HC2-001);
              kinerja tinggi = {r.cluster_settings.performance} 4. Skor dihitung pada data historis yang sama (out-of-fold), bukan prediksi untuk
              karyawan baru. {r.model_feature_items > 0 && <>{r.model_feature_items} dari {r.items.length} butir rekomendasi kelompok memakai fitur model. {config.circular_note}</>}
              {r.hr_request && ` Permintaan HR: kelompok ${r.hr_request.cluster}${r.hr_request.phase ? `, ${r.hr_request.phase}` : ""}.`}
            </p>
          </details>
        </>
      )}

      <h2 style={{ marginTop: "1.6rem" }}>Development: kebutuhan pengembangan</h2>
      {!d?.available ? <Alert kind="info">{d?.reason ?? "Fase Development tidak berjalan."}</Alert> : (
        <>
          <p className="small muted">
            Prioritas tinggi: frekuensi pelatihan di bawah median posisinya dan stagnan (belum promosi {d.stagnation_threshold?.YearsSinceLastPromotion} tahun
            atau lebih, atau di peran yang sama {d.stagnation_threshold?.YearsInCurrentRole} tahun atau lebih). Konteks kompetensi dari O*NET (pasar kerja Amerika Serikat).
          </p>
          <div className="metrics">
            {["high", "medium", "low"].map((k) => <Metric key={k} label={PRIORITY_NAMES[k]} value={String(d.priority_counts?.[k] ?? 0)} note="karyawan" />)}
          </div>
          <h3>Kesenjangan keterampilan per posisi ({d.position.length})</h3>
          <RecommendationList units={d.position} labels={labels} />
          <h3>Jalur pengembangan per karyawan ({d.individual.length})</h3>
          <p className="small muted">Karyawan prioritas tinggi yang dipilih sistem. Klik "detail" untuk tindakan, alasan, dan batasan.</p>
          <Table rows={d.individual.map((u: Json) => ({
            karyawan: u.subject, posisi: String(d.positions?.[u.subject] ?? "").replace("|", " · "),
            program: programText(labels, u.program, u.supporting_program), "fokus pelatihan": (u.training_focus ?? []).join(", "),
            ...(u.revision ? { status: `direvisi (${u.revision})` } : {}),
            tindakan: itemsOf(u).map((x, i) => `${i + 1}. ${readable(x.action, labels)}`).join(" "), ringkasan: readable(u.summary, labels),
            alasan: itemsOf(u).map((x, i) => `${i + 1}. ${readable(x.reason, labels)}`).join(" "), batasan: readable(u.limits, labels),
          }))} detail={["tindakan", "ringkasan", "alasan", "batasan"]} />
        </>
      )}
    </div>
  );
}
