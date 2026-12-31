// Isi per bagian alur, dipilih dari rel tahap: tiap tahap, kedua gerbang, penguncian, lalu Insight, Decision Support, Feedback, dan Jejak.
import { useEffect, useState, type ReactElement } from "react";
import { api, messageOf } from "../api";
import type { Config, Json } from "../types";
import { DecisionSupport } from "./DecisionSupport";
import { Hc1Review } from "./Hc1Review";
import { Hc2Review } from "./Hc2Review";
import { Insight } from "./Insight";
import { Alert, Empty, Metric, Table } from "./ui";

interface TabProps {
  config: Config;
  values: Json;
  thread: string;
  outputDir: string;
}

function AgentCards({ config, values, stage }: { config: Config; values: Json; stage: string }) {
  const results = values.agent_results ?? {};
  const shown = config.stage_agents[stage].filter((a) => a in results);
  return (
    <>
      {shown.flatMap((a) => (results[a].phases ? Object.entries(results[a].phases as Record<string, Json>).map(([p, r]) => [`${a}.${p}`, r] as [string, Json])
        : [[a, results[a]] as [string, Json]])).map(([id, r]) => {
        const a = id.split(".")[0];
        const keys = config.summary_keys.filter((k) => r[k] !== undefined && r[k] !== null && r[k] !== "" && !(Array.isArray(r[k]) && !r[k].length)
          && !(typeof r[k] === "object" && !Array.isArray(r[k]) && !Object.keys(r[k]).length));
        return (
          <div key={id} className="card">
            <h3>{config.agent_labels[a] ?? a}{r.phase ? ` · ${config.phase_labels[r.phase] ?? r.phase}` : ""}</h3>
            <dl className="kv">
              {keys.map((k) => [<dt key={k + "t"}>{k}</dt>, <dd key={k + "d"}>{typeof r[k] === "object" ? JSON.stringify(r[k]) : String(r[k])}</dd>])}
            </dl>
            {r.summary && (
              <details>
                <summary>Ringkasan agen (belum diverifikasi)</summary>
                <p style={{ whiteSpace: "pre-wrap" }} className="small">{r.summary}</p>
              </details>
            )}
          </div>
        );
      })}
      {!shown.length && <p className="small muted">Tidak ada agen tahap ini pada alur ini.</p>}
    </>
  );
}

function Preview({ thread, outputDir, fileKey, title }: { thread: string; outputDir: string; fileKey: string; title: string }) {
  const [rows, setRows] = useState<Json[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = () => api.get<Json[]>(`/runs/${thread}/preview`, { output_dir: outputDir, key: fileKey }).then(setRows).catch((e) => setError(messageOf(e)));
  return (
    <details onToggle={(e) => (e.currentTarget as HTMLDetailsElement).open && rows === null && load()}>
      <summary>Pratinjau {title} (15 baris pertama)</summary>
      {error && <Alert kind="error">{error}</Alert>}
      {rows && <Table rows={rows} />}
    </details>
  );
}

function Enrichment({ config, values, thread, outputDir }: TabProps) {
  const files = values.files ?? {};
  return (
    <>
      <p className="small muted">Putaran Enrichment {values.round ?? 0}</p>
      <AgentCards config={config} values={values} stage="stage3_enrichment" />
      {files.data && <Preview thread={thread} outputDir={outputDir} fileKey="data" title="data hasil Enrichment" />}
    </>
  );
}

function Validation({ config, values }: TabProps) {
  const r = values.validation;
  if (!r) return <Empty>Tahap 4 belum berjalan.</Empty>;
  return (
    <>
      <Metric label="Baris dengan isu" value={`${r.affected_rows}/${r.rows}`} />
      <Table rows={Object.entries(r.issues).map(([k, n]) => ({ issue: k, rows: n, example_ids: JSON.stringify(r.examples?.[k] ?? []) }))} />
      <p className="small muted">Laporan: <code>{r.report}</code></p>
      <AgentCards config={config} values={values} stage="stage4_validation" />
    </>
  );
}

function Graph({ config, values }: TabProps) {
  const g = values.graph;
  if (!g) return <Empty>Tahap 5 belum berjalan.</Empty>;
  return (
    <>
      <Table rows={[{ source: g.source === "agent" ? "agen KT (lulus evaluasi)" : "acuan (konfigurasi tetap di kode)", nodes: g.nodes, relations: g.relations,
        reference_passed: g.reference_passed }]} />
      <AgentCards config={config} values={values} stage="stage5_knowledge_transformation" />
    </>
  );
}

function Analytics({ config, values }: TabProps) {
  const results = values.agent_results ?? {};
  if (!config.stage_agents.stage6_analytics.some((a) => a in results)) return <Empty>Tahap 6 belum berjalan.</Empty>;
  return (
    <>
      <AgentCards config={config} values={values} stage="stage6_analytics" />
    </>
  );
}

function useFetched<T>(path: string, outputDir: string, refresh: Json): [T | null, string | null] {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.get<T>(path, { output_dir: outputDir }).then(setData).catch((e) => setError(messageOf(e)));
  }, [path, outputDir, refresh]);
  return [data, error];
}

function InsightSection({ config, values, thread, outputDir }: TabProps) {
  const [ins, error] = useFetched<Json>(`/runs/${thread}/insight`, outputDir, values.status);
  if (error) return <Alert kind="error">{error}</Alert>;
  if (!ins) return <p className="muted">Memuat insight…</p>;
  return <Insight config={config} ins={ins} thread={thread} outputDir={outputDir} />;
}

function Feedback({ config, values, thread, outputDir }: TabProps) {
  const [fb, error] = useFetched<Json>(`/runs/${thread}/feedback`, outputDir, JSON.stringify(values.decisions ?? {}));
  if (error) return <Alert kind="error">{error}</Alert>;
  if (!fb) return <p className="muted">Memuat feedback…</p>;
  const intro = null;
  if (!fb.available) return <>{intro}<Empty>{fb.reason}</Empty></>;
  return (
    <>
      {intro}
      <h3>Keputusan Human Cooperate alur ini</h3>
      <Table rows={fb.decisions.map((r: Json) => ({ ...r, decision: config.decision_labels[r.decision] ?? r.decision }))} />
      {!fb.memory_on ? (
        <Alert kind="warning">Memori Level 3 tidak aktif pada alur ini.</Alert>
      ) : (
        <>
          {(fb.written.length > 0 || fb.revoked.length > 0) && (
            <>
              <h3>Entri yang dikirim dari gerbang</h3>
              <Table rows={fb.written} />
              <Table rows={fb.revoked} />
            </>
          )}
          <h3>Entri memori aktif ({fb.entries.length}; {fb.from_this_run} dari keputusan alur ini)</h3>
          {fb.entries.length ? <Table rows={fb.entries} /> : <p className="small muted">Belum ada entri memori aktif.</p>}
          <p className="small muted">Entri HC2 berlaku mulai alur berikutnya; entri HC1 mulai putaran Enrichment berikutnya bila HC1 menolak, selain itu alur berikutnya.</p>
          {fb.applied.length > 0 && (
            <>
              <h3>Penerapan memori oleh agen pada alur ini</h3>
              <Table rows={fb.applied} />
            </>
          )}
          <h3>Observasi agen ({fb.observations.length}; {fb.observations.filter((o: Json) => o.from_this_run).length} dari alur ini)</h3>
          {fb.observations.length ? <Table rows={fb.observations} /> : <p className="small muted">Agen belum mencatat observasi.</p>}
          <p className="small muted">Observasi ditulis agen, belum diverifikasi, tidak mengikat, dan tidak pernah diterapkan. Bila setuju, tuliskan sebagai entri memori di gerbang berikutnya.</p>
        </>
      )}
    </>
  );
}

function Trace({ values }: TabProps) {
  return (
    <>
      <ul className="log">{(values.log ?? []).map((line: string, i: number) => <li key={i}>{line}</li>)}</ul>
      {values.cost_approvals?.length > 0 && (<><h3>Persetujuan biaya</h3><Table rows={values.cost_approvals} /></>)}
      {values.files && (<><h3>Berkas alur</h3><Table rows={Object.entries(values.files).map(([k, v]) => ({ key: k, path: v }))} /></>)}
    </>
  );
}

function StageLog({ values, prefix, empty }: { values: Json; prefix: string; empty: string }) {
  const lines = (values.log ?? []).filter((l: string) => l.startsWith(prefix));
  return lines.length ? <ul className="log">{lines.map((l: string, i: number) => <li key={i}>{l}</li>)}</ul> : <Empty>{empty}</Empty>;
}

function Hc1Decided({ config, values, thread, outputDir }: TabProps) {
  const [review, error] = useFetched<Json>(`/runs/${thread}/hc1-review`, outputDir, values.decisions?.HC1?.id);
  if (error) return <Alert kind="error">{error}</Alert>;
  if (!review) return <p className="muted">Memuat tinjauan HC1…</p>;
  if (!review.feature_proposals.length && !review.context?.records?.length) return null;
  const approved = values.approved ?? {};
  const none = () => undefined;
  return <Hc1Review gate={review} values={values} labels={config.code_labels} selecting={false} features={[]} toggleFeature={none} rejected={[]} toggleContext={none}
                    decided={{ features: approved.features, rejected: approved.context_rejected ?? [] }} />;
}

function Decision({ config, values, point, thread, outputDir }: TabProps & { point: string }) {
  const d = values.decisions?.[point];
  if (!d) return <Empty>{point} belum diputuskan.</Empty>;
  return (
    <>
      <dl className="kv">
        <dt>Catatan</dt><dd>{d.id}</dd>
        <dt>Keputusan</dt><dd>{config.decision_labels[d.decision] ?? d.decision}</dd>
        <dt>Alasan</dt><dd>{d.reason || "(tanpa alasan)"}</dd>
      </dl>
      {point === "HC1" && <Hc1Decided config={config} values={values} thread={thread} outputDir={outputDir} />}
      {point === "HC2" && <Hc2Review config={config} values={values} thread={thread} outputDir={outputDir} decided />}
    </>
  );
}

function Lock({ values }: TabProps) {
  const files = values.files ?? {};
  const approved = values.approved ?? {};
  if (values.mode === "from_locked") return <Empty>Alur ini memakai data terkunci yang sudah ada; tidak ada penguncian baru.</Empty>;
  if (!files.locked_dir) return <Empty>Data dikunci sesudah HC1 lolos.</Empty>;
  return (
    <>
      <Alert kind="success">Data dikunci di <code>{files.locked_dir}</code>. Memindahkannya ke data resmi dilakukan peneliti.</Alert>
      {approved.features && <p><strong>Fitur domain yang disetujui:</strong> {approved.features.join(", ") || "tidak ada"}</p>}
    </>
  );
}

export type SectionProps = TabProps;
/** Bagian yang dapat dipilih dari rel: kunci = node tahap orkestrator, atau bagian hasil akhir. */
export const SECTIONS: Record<string, (p: TabProps) => ReactElement> = {
  stage1_raw_data: (p) => <StageLog values={p.values} prefix="stage1" empty="Tahap 1 belum berjalan." />,
  stage2_preprocessing: (p) => <StageLog values={p.values} prefix="stage2" empty="Tahap 2 belum berjalan." />,
  stage3_enrichment: Enrichment,
  stage4_validation: Validation,
  hc1: (p) => <Decision {...p} point="HC1" />,
  lock: Lock,
  stage5_knowledge_transformation: Graph,
  stage6_analytics: Analytics,
  hc2: (p) => <Decision {...p} point="HC2" />,
  insight: InsightSection,
  decision_support: DecisionSupport,
  feedback: Feedback,
  trace: Trace,
};
export const EXTRA_SECTIONS: [string, string][] = [["insight", "Insight"], ["decision_support", "Decision Support"], ["feedback", "Feedback"], ["trace", "Jejak"]];
