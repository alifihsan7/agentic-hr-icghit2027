// Form gerbang biaya, HC1, dan HC2. Server memeriksa jawaban dengan pemeriksa yang sama dengan orkestrator.
import { useEffect, useState } from "react";
import { api, ceiling, messageOf } from "../api";
import type { Config, Json, MemoryTemplate } from "../types";
import { Hc1Review } from "./Hc1Review";
import { Hc2Review } from "./Hc2Review";
import { Alert, Table } from "./ui";

interface GateProps {
  config: Config;
  gate: Json;
  thread: string;
  outputDir: string;
  onSent: () => void;
}

function useSend({ thread, outputDir, onSent }: Pick<GateProps, "thread" | "outputDir" | "onSent">) {
  const [error, setError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const send = async (answer: Json) => {
    setSending(true);
    setError(null);
    try {
      await api.post(`/runs/${thread}/answer`, answer, { output_dir: outputDir });
      onSent();
    } catch (e) {
      setError(messageOf(e));
    } finally {
      setSending(false);
    }
  };
  return { error, sending, send };
}

export function CostGate({ config, gate, ...rest }: GateProps) {
  const { error, sending, send } = useSend(rest);
  const [limits, setLimits] = useState<Record<string, { max_calls: number; max_tokens: number }>>(
    () => Object.fromEntries(gate.plan.map((i: Json) => [i.agent, { ...i.limits }])));
  const [sizes, setSizes] = useState<Record<string, number>>(
    () => Object.fromEntries(gate.plan.filter((i: Json) => "size" in i).map((i: Json) => [config.size_of[i.agent], i.size])));
  const [approve, setApprove] = useState(true);
  const [reason, setReason] = useState("");
  const setLimit = (a: string, k: "max_calls" | "max_tokens", v: string) => setLimits((x) => ({ ...x, [a]: { ...x[a], [k]: Number(v) } }));

  return (
    <form onSubmit={(e) => { e.preventDefault(); send({ approve, reason: reason.trim(), limits, sizes }); }}>
      <h2>Persetujuan biaya · {config.stage_labels[gate.stage] ?? gate.stage}</h2>
      <p className="small muted">
        Token terpakai sejauh ini: {Number(gate.tokens_used_so_far).toLocaleString("id-ID")}.
      </p>
      {gate.error && <Alert kind="error">Jawaban sebelumnya belum sah: {gate.error}</Alert>}
      {gate.plan.map((item: Json) => {
        const a = item.agent;
        return (
          <fieldset key={a} style={{ marginBottom: ".8rem" }}>
            <legend>{config.agent_labels[a] ?? a} <span className="mono muted">({a})</span></legend>
            <div className="row">
              <label className="field">Batas panggilan
                <input type="number" min={1} max={2000} value={limits[a].max_calls} onChange={(e) => setLimit(a, "max_calls", e.target.value)} />
              </label>
              <label className="field">Batas token
                <input type="number" min={1000} max={50000000} step={10000} value={limits[a].max_tokens} onChange={(e) => setLimit(a, "max_tokens", e.target.value)} />
              </label>
              {"size" in item && (
                <label className="field">Jumlah karyawan
                  <input type="number" min={1} max={5000} value={sizes[config.size_of[a]]}
                    onChange={(e) => setSizes((x) => ({ ...x, [config.size_of[a]]: Number(e.target.value) }))} />
                </label>
              )}
            </div>
            <p className="small muted">
              Plafon total: {ceiling(limits[a], item.loops)}{"size" in item ? `, dihitung untuk ${item.size} karyawan` : ""}.
            </p>
          </fieldset>
        );
      })}
      <fieldset>
        <legend>Keputusan biaya</legend>
        <div className="choices">
          <label className="check"><input type="radio" name="cost" checked={approve} onChange={() => setApprove(true)} />Setujui dan jalankan</label>
          <label className="check"><input type="radio" name="cost" checked={!approve} onChange={() => setApprove(false)} />Hentikan alur</label>
        </div>
      </fieldset>
      <label className="field" style={{ marginTop: ".8rem" }}>Alasan (wajib bila menghentikan alur)
        <textarea value={reason} onChange={(e) => setReason(e.target.value)} />
      </label>
      {error && <Alert kind="error">Belum dapat dikirim: {error}</Alert>}
      <div className="actions"><button className="primary" type="submit" disabled={sending}>{sending ? "Mengirim…" : "Kirim keputusan biaya"}</button></div>
    </form>
  );
}

function MemoryForm({ config, point, active, entries, setEntries, revokes, setRevokes }: {
  config: Config; point: string; active: Json[];
  entries: Json[]; setEntries: (x: Json[]) => void; revokes: Json[]; setRevokes: (x: Json[]) => void;
}) {
  const templates = config.memory_templates.filter((t) => t.point === point);
  const [key, setKey] = useState(templates[0]?.key ?? "");
  const t: MemoryTemplate | undefined = templates.find((x) => x.key === key);
  const [fields, setFields] = useState<Record<string, string>>({});
  const [description, setDescription] = useState("");
  const [reason, setReason] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [revokeId, setRevokeId] = useState(active[0]?.id ?? "");
  const [revokeWhy, setRevokeWhy] = useState("");

  const add = async () => {
    setError(null);
    try {
      const entry = await api.post<Json>("/memory/entry", { key, fields, description, reason });
      setEntries([...entries, entry]);
      setFields({});
      setDescription("");
      setReason("");
    } catch (e) {
      setError(messageOf(e));
    }
  };
  const addRevoke = () => {
    if (!revokeWhy.trim()) return setError("Alasan pencabutan wajib diisi.");
    if (revokes.some((r) => r.id === revokeId)) return setError("Entri itu sudah ada di daftar pencabutan.");
    setError(null);
    setRevokes([...revokes, { id: revokeId, reason: revokeWhy.trim() }]);
    setRevokeWhy("");
  };
  const LABELS: Record<string, string> = {
    column: "Kolom", number: "Batas atas", phrase: "Frasa (minimal 3 kata dan 12 karakter)", from_column: "Dari kolom", to_column: "Ke kolom",
    model: "Model", evidence: "Kolom bukti", d: "|d| minimum", exited: "Minimum karyawan keluar",
    stagnation: "Kolom stagnan", years: "Ambang (tahun)", employees: "Minimum karyawan per posisi", program: "Program",
  };

  return (
    <details open={entries.length > 0 || revokes.length > 0}>
      <summary>Memori agen (opsional) · {entries.length} entri, {revokes.length} pencabutan</summary>
      {active.length > 0 && (
        <>
          <h3>Entri aktif ({active.length})</h3>
          <Table rows={active.map((e) => ({ id: e.id, agent: e.agent, analysis: e.dataset, category: e.category, description: e.description, hc_source: e.hc_source }))} />
          <div className="row">
            <label className="field">Entri yang dicabut
              <select value={revokeId} onChange={(e) => setRevokeId(e.target.value)}>{active.map((e) => <option key={e.id}>{e.id}</option>)}</select>
            </label>
            <label className="field">Alasan pencabutan (wajib)
              <input type="text" value={revokeWhy} onChange={(e) => setRevokeWhy(e.target.value)} />
            </label>
            <div style={{ flex: "0 0 auto" }}><button type="button" onClick={addRevoke}>Tambahkan pencabutan</button></div>
          </div>
        </>
      )}
      <h3>Entri baru</h3>
      <div className="row">
        <label className="field">Jenis aturan
          <select value={key} onChange={(e) => { setKey(e.target.value); setFields({}); }}>
            {templates.map((x) => <option key={x.key} value={x.key}>{x.label}</option>)}
          </select>
        </label>
      </div>
      <div className="row" style={{ marginTop: ".6rem" }}>
        {t?.fields.map((fd) => (
          <label key={fd.name} className="field">{LABELS[fd.name] ?? fd.name}{fd.range && <span className="hint">Rentang {fd.range[0]} sampai {fd.range[1]}</span>}
            {fd.choices ? (
              <select value={fields[fd.name] ?? ""} onChange={(e) => setFields({ ...fields, [fd.name]: e.target.value })}>
                <option value="">(pilih)</option>
                {fd.choices.map((c) => <option key={c}>{c}</option>)}
              </select>
            ) : (
              <input type={["number", "d", "exited", "years", "employees"].includes(fd.name) ? "number" : "text"} step={fd.name === "d" ? 0.05 : undefined}
                min={fd.range?.[0]} max={fd.range?.[1]} value={fields[fd.name] ?? ""} onChange={(e) => setFields({ ...fields, [fd.name]: e.target.value })} />
            )}
          </label>
        ))}
      </div>
      <div className="row" style={{ marginTop: ".6rem" }}>
        <label className="field">Deskripsi aturan (wajib)<input type="text" value={description} onChange={(e) => setDescription(e.target.value)} /></label>
        <label className="field">Alasan (opsional; bawaan: rujukan ke keputusan ini)<input type="text" value={reason} onChange={(e) => setReason(e.target.value)} /></label>
        <div style={{ flex: "0 0 auto" }}><button type="button" onClick={add}>Tambahkan entri</button></div>
      </div>
      {error && <Alert kind="error">{error}</Alert>}
      {entries.length > 0 && (
        <>
          <ol className="small">{entries.map((e, i) => <li key={i}><strong>{e.agent}/{e.dataset}</strong> · <code>{JSON.stringify(e.rule)}</code> · {e.description}</li>)}</ol>
          <button type="button" onClick={() => setEntries([])}>Kosongkan daftar entri</button>
        </>
      )}
      {revokes.length > 0 && <ul className="small">{revokes.map((r) => <li key={r.id}>Akan dicabut: <strong>{r.id}</strong> · {r.reason}</li>)}</ul>}
    </details>
  );
}

const ANALYSIS_LABEL: Record<string, string> = { retention: "Retention", development: "Development" };

const KIND_LABEL: Record<string, string> = { question: "Tanya", revision: "Minta perbaikan rekomendasi" };

function revisedItems(q: Json): string[] {
  return (q.recommendations ?? []).map((r: Json) => {
    const actions = (r.recommendations ?? []).map((x: Json) => x.action).join("; ");
    if (r.level === "position") return `Posisi ${r.subject}: ${actions}`;
    if (r.level === "individual") return `Karyawan ${r.subject} · ${r.program}: ${actions}`;
    return `${r.phase} · Cluster ${r.cluster}: ${actions}`;
  });
}

/** Tanya agen Analytics di HC2 atau minta revisi rekomendasi; revisi baru dipakai bila dipilih pada "setuju dengan koreksi". */
function AskPanel({ thread, outputDir, onLoaded }: { thread: string; outputDir: string; onLoaded: (questions: Json[]) => void }) {
  const [data, setData] = useState<Json | null>(null);
  const [analysis, setAnalysis] = useState("");
  const [kind, setKind] = useState("question");
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const load = () => api.get<Json>(`/runs/${thread}/questions`, { output_dir: outputDir }).then((d) => {
    setData(d);
    onLoaded(d.questions);
    setAnalysis((x) => x || Object.keys(d.remaining)[0] || "");
  }).catch((e) => setError(messageOf(e)));
  useEffect(() => { load(); }, [thread, outputDir]);   // eslint-disable-line react-hooks/exhaustive-deps

  const send = async () => {
    setBusy(true);
    setError(null);
    try {
      await api.post(`/runs/${thread}/ask`, { analysis, question, kind }, { output_dir: outputDir });
      setQuestion("");
    } catch (e) {
      setError(messageOf(e));
    } finally {
      setBusy(false);
      load();
    }
  };
  if (!data) return null;
  const analyses = Object.keys(data.remaining);
  if (!analyses.length) return null;
  const left = data.remaining[analysis];
  const fmt = (n: number) => Number(n).toLocaleString("id-ID");
  const STATUS: Record<string, string> = { rejected: "Jawaban ditolak pemeriksa", no_answer: "Agen tidak memberi jawaban",
    no_revision: "Tidak ada rekomendasi revisi yang lolos pemeriksa" };

  return (
    <details open className="ask">
      <summary>Tanya agen Analytics · {data.questions.length} permintaan</summary>
      {data.questions.map((q: Json) => (
        <div key={q.id} className="qa">
          <div className="qa-q"><span className="mono muted">{q.id} · {ANALYSIS_LABEL[q.analysis]}{q.kind === "revision" ? " · perbaikan" : ""}</span> {q.question}</div>
          {q.status === "revised" ? (
            <div className="qa-a">
              <strong>Usulan revisi (lolos pemeriksa, belum dipakai).</strong> {q.answer}
              <ul className="small" style={{ margin: ".3rem 0 0" }}>{revisedItems(q).map((t) => <li key={t}>{t}</li>)}</ul>
            </div>
          ) : q.answer && q.kind !== "revision" ? <div className="qa-a">{q.answer}</div> : (
            <div className="qa-a"><strong>{STATUS[q.status] ?? q.status}.</strong> {q.kind === "revision" ? q.answer : q.problems?.join("; ")}</div>
          )}
          <div className="small muted">{q.calls} panggilan · {fmt(q.tokens)} token</div>
        </div>
      ))}
      <form onSubmit={(e) => { e.preventDefault(); send(); }}>
        <div className="row" style={{ marginTop: ".6rem" }}>
          {analyses.length > 1 && (
            <label className="field" style={{ flex: "0 1 11rem" }}>Analisis
              <select value={analysis} onChange={(e) => setAnalysis(e.target.value)}>
                {analyses.map((d) => <option key={d} value={d}>{ANALYSIS_LABEL[d]}</option>)}
              </select>
            </label>
          )}
          <label className="field" style={{ flex: "0 1 15rem" }}>Jenis
            <select value={kind} onChange={(e) => setKind(e.target.value)}>
              {Object.entries(KIND_LABEL).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
            </select>
          </label>
          <label className="field" style={{ flexGrow: 4 }}>{kind === "revision" ? "Yang perlu diperbaiki" : "Pertanyaan"}
            <textarea value={question} maxLength={1000} onChange={(e) => setQuestion(e.target.value)} style={{ minHeight: "3.2rem" }} />
          </label>
        </div>
        {error && <Alert kind="error">{error}</Alert>}
        <div className="actions" style={{ marginTop: ".5rem" }}>
          <button type="submit" disabled={busy || !question.trim() || !analysis}>{busy ? "Agen sedang bekerja…" : KIND_LABEL[kind]}</button>
          {left && <span className="small muted">Sisa batas {ANALYSIS_LABEL[analysis]}: {fmt(left.max_calls)} panggilan, {fmt(left.max_tokens)} token</span>}
        </div>
      </form>
    </details>
  );
}

export function HcGate({ config, gate, memoryOn, values, ...rest }: GateProps & { memoryOn: boolean; values: Json }) {
  const { error, sending, send } = useSend(rest);
  const point: string = gate.point;
  const proposals: Json[] = gate.feature_proposals ?? [];
  const phases: string[] = gate.phases ?? [];
  const options: Json[] = gate.options ?? config.decisions.map((d) => ({ decision: d, label: config.decision_labels[d], help: "", available: true }));
  const [features, setFeatures] = useState<string[]>(proposals.map((p) => p.name));
  const [contextRejected, setContextRejected] = useState<string[]>([]);
  const [decision, setDecision] = useState<string>(options[0].decision);
  const [reason, setReason] = useState("");
  const [reworkPhases, setReworkPhases] = useState<string[]>(phases);
  const [entries, setEntries] = useState<Json[]>([]);
  const [revokes, setRevokes] = useState<Json[]>([]);
  const [revisions, setRevisions] = useState<Json[]>([]);
  const [chosen, setChosen] = useState<Record<string, string>>({});       // analisis -> id revisi
  const selecting = point === "HC1" && decision === "revise";             // fitur dan konteks hanya dipilih pada setuju dengan koreksi
  const toggle = (list: string[], set: (v: string[]) => void, x: string) => set(list.includes(x) ? list.filter((y) => y !== x) : [...list, x]);

  const submit = () => {
    const answer: Json = { decision, reason: reason.trim() };
    if (selecting) {
      if (proposals.length) answer.features = features;
      if (contextRejected.length) answer.context_rejected = contextRejected;
    }
    const picked = Object.values(chosen).filter(Boolean);
    if (point === "HC2" && decision === "revise" && picked.length) answer.revisions = picked;
    if (point === "HC2" && decision === "rework") answer.phases = reworkPhases;
    if (entries.length) answer.memory = entries;
    if (revokes.length) answer.memory_revoke = revokes;
    send(answer);
  };
  const required = config.reason_required.includes(decision);

  return (
    <div>
      <h2>Gerbang {point}{gate.round ? ` · putaran Enrichment ${gate.round}` : ""}</h2>
      {point === "HC1" && (
        <Hc1Review gate={gate} values={values} labels={config.code_labels} selecting={selecting} features={features}
                   toggleFeature={(x) => toggle(features, setFeatures, x)} rejected={contextRejected} toggleContext={(x) => toggle(contextRejected, setContextRejected, x)} />
      )}
      {point === "HC2" && <Hc2Review config={config} values={values} thread={rest.thread} outputDir={rest.outputDir} />}
      <details>
        <summary>{point === "HC2" ? "Teks lengkap gerbang (graf, ringkasan agen, program retensi per karyawan)" : "Teks lengkap gerbang (ringkasan agen dan pemeriksa)"}</summary>
        <pre className="summary">{gate.summary}</pre>
      </details>
      {gate.error && <Alert kind="error">Jawaban sebelumnya belum sah: {gate.error}</Alert>}
      {point === "HC2" && <AskPanel thread={rest.thread} outputDir={rest.outputDir} onLoaded={(q) => setRevisions(q.filter((x) => x.status === "revised"))} />}
      {memoryOn && (
        <MemoryForm config={config} point={point} active={gate.memory_entries ?? []} entries={entries} setEntries={setEntries} revokes={revokes} setRevokes={setRevokes} />
      )}
      <form onSubmit={(e) => { e.preventDefault(); submit(); }}>
        <fieldset style={{ marginTop: "1rem" }}>
          <legend id="hc-decision">Keputusan</legend>
          {options.map((o) => (
            <label key={o.decision} className="check">
              <input type="radio" name={`decision-${point}`} checked={decision === o.decision} disabled={!o.available} onChange={() => setDecision(o.decision)} />
              <span><strong>{o.label}</strong>{o.help && <span className="small muted">: {o.help}</span>}
                {!o.available && o.note && <span className="small muted"> {o.note}</span>}</span>
            </label>
          ))}
          {gate.waiting_note && <p className="small muted" style={{ margin: ".4rem 0 0" }}>{gate.waiting_note}</p>}
        </fieldset>
        {point === "HC2" && decision === "rework" && phases.length > 0 && (
          <fieldset style={{ marginTop: ".8rem" }}>
            <legend>Fase yang direvisi agen</legend>
            <div className="choices">
              {phases.map((p) => (
                <label key={p} className="check">
                  <input type="checkbox" checked={reworkPhases.includes(p)} onChange={() => toggle(reworkPhases, setReworkPhases, p)} />{config.phase_labels[p] ?? p}
                </label>
              ))}
            </div>
          </fieldset>
        )}
        {point === "HC2" && decision === "revise" && revisions.length > 0 && (
          <fieldset style={{ marginTop: ".8rem" }}>
            <legend>Rekomendasi revisi yang dipakai</legend>
            {Object.keys(ANALYSIS_LABEL).filter((d) => revisions.some((q) => q.analysis === d)).map((d) => (
              <label key={d} className="field" style={{ maxWidth: "24rem" }}>{ANALYSIS_LABEL[d]}
                <select value={chosen[d] ?? ""} onChange={(e) => setChosen({ ...chosen, [d]: e.target.value })}>
                  <option value="">Tidak ada (rekomendasi saat ini)</option>
                  {revisions.filter((q) => q.analysis === d).map((q) => <option key={q.id} value={q.id}>{q.id}</option>)}
                </select>
              </label>
            ))}
            <p className="small muted" style={{ margin: ".3rem 0 0" }}>Butir revisi mengganti butir yang sama; butir lain tetap.</p>
          </fieldset>
        )}
        <label className="field" style={{ marginTop: ".8rem" }}>{decision === "rework" ? "Catatan koreksi untuk agen (wajib)" : `Catatan${required ? " (wajib)" : " (opsional)"}`}
          <textarea value={reason} onChange={(e) => setReason(e.target.value)} />
        </label>
        {error && <Alert kind="error">Belum dapat dikirim: {error}</Alert>}
        <div className="actions">
          <button className="primary" type="submit" disabled={sending || (required && !reason.trim()) || (decision === "rework" && point === "HC2" && !reworkPhases.length)}>
            {sending ? "Mengirim…" : "Kirim keputusan"}
          </button>
        </div>
      </form>
    </div>
  );
}
