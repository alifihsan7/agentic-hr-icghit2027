// Mulai alur baru. Semua agen dan memori Level 3 selalu aktif; batas agen disetujui sekali saat Mulai, tanpa gerbang biaya per tahap.
// Masukan diperiksa server sebelum tombol Mulai aktif.
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { go } from "../App";
import { agentCount, api, ceiling, messageOf } from "../api";
import { Alert, PageHead } from "../components/ui";
import type { Config, Json } from "../types";

const NO_REQUEST = "";
const OPTION_HELP: Record<string, string> = {
  from_raw: "tahap 1 sampai 6, termasuk Enrichment",
  from_locked: "memakai data yang disetujui di HC1, tanpa Enrichment",
  runtime: "keputusan gerbang dicatat sebagai Human Cooperate",
  manual_test: "untuk menguji sistem, keputusan tidak dihitung",
};

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

function Part({ n, title, children }: { n: number; title: string; children: ReactNode }) {
  return (
    <section className="part">
      <h2><span className="part-n">{n}</span>{title}</h2>
      {children}
    </section>
  );
}

function Fold({ title, open, setOpen, children }: { title: string; open: boolean; setOpen: (x: boolean) => void; children: ReactNode }) {
  return (
    <details open={open} onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}>
      <summary>{title}</summary>
      <div style={{ paddingTop: ".6rem" }}>{children}</div>
    </details>
  );
}

export default function StartPage({ config }: { config: Config }) {
  const P: Json = config.preset ?? {};
  const d = config.defaults;
  const [f, setF] = useState(() => ({
    output_dir: P.output_dir ?? d.output_dir,
    mode: P.mode ?? "from_raw",
    raw_dir: d.raw_dir,
    locked_dir: "",
    hc_log: P.hc_log ?? d.hc_log,
    hc_kind: P.hc_kind ?? "runtime",
    max_rounds: Math.min(Math.max(P.max_rounds ?? 2, 1), 5),
    limits: Object.fromEntries(Object.values(config.stage_agents).flat().map((a) => [a, { ...(P.agent_limits?.[a] ?? {
      max_calls: P.max_calls ?? d.limits.max_calls, max_tokens: P.max_tokens ?? d.limits.max_tokens }) }])) as Record<string, { max_calls: number; max_tokens: number }>,
    size_retention: P.sizes?.retention ?? d.sizes.retention,
    cluster: NO_REQUEST,
    phase: "",
    memory_path: P.memory_path ?? d.memory_path,
    matches_file: P.matches_file ?? d.matches_file,
  }));
  const set = (k: keyof typeof f, v: Json) => setF((x) => ({ ...x, [k]: v }));
  const lockedMode = f.mode === "from_locked";
  const agents = Object.entries(config.stage_agents).flatMap(([stage, names]) => (lockedMode && stage === "stage3_enrichment" ? [] : names));

  const values = useMemo(() => {
    const v: Json = {
      mode: f.mode, raw_dir: f.raw_dir.trim(), locked_dir: lockedMode ? f.locked_dir.trim() || null : null,
      output_dir: f.output_dir.trim(), hc_log: f.hc_log.trim(), hc_kind: f.hc_kind, max_rounds: Number(f.max_rounds), agents,
      memory_path: f.memory_path.trim() || null, hr_request: null, matches_file: f.matches_file.trim() || null
    };
    {
      v.cost_gates = false;                                             // batas disetujui sekali di form ini
      v.limits = Object.fromEntries(agents.map((a) => [a, { max_calls: Number(f.limits[a].max_calls), max_tokens: Number(f.limits[a].max_tokens) }]));
      v.sizes = {};
      if (agents.includes("analytics")) v.sizes.retention = Number(f.size_retention);
      if (agents.includes("analytics") && f.cluster !== NO_REQUEST) v.hr_request = { cluster: f.cluster, phase: f.phase || null };
    }
    return v;
  }, [f, agents, lockedMode]);

  const [problems, setProblems] = useState<string[] | null>(null);
  const [loops, setLoops] = useState<Record<string, number>>({});
  const checked = useDebounced(values, 400);
  useEffect(() => {
    let live = true;
    api.post<{ problems: string[]; loops: Record<string, number> }>("/check", checked)
      .then((r) => { if (live) { setProblems(r.problems); setLoops(r.loops); } })
      .catch((e) => live && setProblems([messageOf(e)]));
    return () => { live = false; };
  }, [checked]);

  const [pathsOpen, setPathsOpen] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  useEffect(() => { if (problems?.length) setPathsOpen(true); }, [problems]);   // masalah masukan biasanya soal jalur berkas

  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  const start = async () => {
    setStarting(true);
    setStartError(null);
    try {
      const r = await api.post<{ thread: string; output_dir: string }>("/runs", values);
      go("/alur", { thread: r.thread, out: r.output_dir });
    } catch (e) {
      setStartError(messageOf(e));
      setStarting(false);
    }
  };

  const setLimit = (a: string, k: "max_calls" | "max_tokens", v: string) => set("limits", { ...f.limits, [a]: { ...f.limits[a], [k]: v } });
  const stale = JSON.stringify(checked) !== JSON.stringify(values);

  return (
    <>
      <p style={{ margin: "0 0 .6rem" }}><a href="#/">Kembali ke daftar alur</a></p>
      <PageHead title="Mulai alur baru" />
      {config.preset_problems.map((p) => <Alert key={p} kind="error">Preset form tidak dipakai: {p}</Alert>)}

      <Part n={1} title="Alur">
        <div className="choices">
          {Object.entries(config.mode_labels).map(([k, label]) => (
            <label key={k} className="check"><input type="radio" name="mode" checked={f.mode === k} onChange={() => set("mode", k)} /><span>{label}<span className="small muted">: {OPTION_HELP[k]}</span></span></label>
          ))}
        </div>
        <div className="choices" style={{ marginTop: ".4rem" }}>
          {Object.entries(config.kind_labels).map(([k, label]) => (
            <label key={k} className="check"><input type="radio" name="kind" checked={f.hc_kind === k} onChange={() => set("hc_kind", k)} /><span>{label}<span className="small muted">: {OPTION_HELP[k]}</span></span></label>
          ))}
        </div>
        {lockedMode && (
          <label className="field" style={{ marginTop: ".6rem" }}>Folder data terkunci <span className="hint">Hasil penguncian sesudah HC1</span>
                        <input type="text" value={f.locked_dir} onChange={(e) => set("locked_dir", e.target.value)} />
          </label>
        )}
      </Part>

      <Part n={2} title="Agen dan batas">
        <div className="table-wrap">
          <table>
            <thead><tr><th scope="col">Agen</th><th scope="col">Batas panggilan</th><th scope="col">Batas token</th><th scope="col">Plafon total</th></tr></thead>
            <tbody>
              {Object.entries(config.stage_agents).filter(([, names]) => names.some((a) => agents.includes(a))).flatMap(([stage, names]) => names.map((a, i) => (
                <tr key={a}>
                  {i === 0 && <th scope="rowgroup" rowSpan={names.length} style={{ background: "none", color: "var(--fg)" }}>{config.agent_names[stage]}</th>}
                  <td><input aria-label={`Batas panggilan ${config.agent_labels[a]}`} type="number" min={1} max={2000} value={f.limits[a].max_calls} onChange={(e) => setLimit(a, "max_calls", e.target.value)} /></td>
                  <td><input aria-label={`Batas token ${config.agent_labels[a]}`} type="number" min={1000} max={50000000} step={10000} value={f.limits[a].max_tokens} onChange={(e) => setLimit(a, "max_tokens", e.target.value)} /></td>
                  <td className="small">{ceiling(f.limits[a], loops[a])}</td>
                </tr>
              )))}
            </tbody>
          </table>
        </div>
        <div className="row">
          <label className="field">Karyawan yang mendapat program retensi
            <span className="hint">Karyawan berisiko tinggi (Cluster B dan C), dari skor risiko tertinggi</span>
            <input type="number" min={1} max={1470} value={f.size_retention} onChange={(e) => set("size_retention", e.target.value)} />
          </label>
        </div>
        <p className="small muted" style={{ margin: ".6rem 0 0" }}>
          Batas panggilan model dan token berlaku per loop agen; loop berhenti bila salah satu tercapai. Plafon total = batas × jumlah loop.
        </p>
      </Part>

      <div className="section" style={{ marginTop: "1.4rem" }}>
        <Fold title="Lokasi berkas" open={pathsOpen} setOpen={setPathsOpen}>
          <div className="grid-2">
            <label className="field">Folder keluaran <span className="hint">Tempat hasil alur disimpan</span><input type="text" value={f.output_dir} onChange={(e) => set("output_dir", e.target.value)} /></label>
            <label className="field">Catatan Human Cooperate <span className="hint">Log keputusan HC1 dan HC2</span><input type="text" value={f.hc_log} onChange={(e) => set("hc_log", e.target.value)} /></label>
            <label className="field">Folder raw data <span className="hint">Berisi WA_Fn-UseC_-HR-Employee-Attrition.csv</span><input type="text" value={f.raw_dir} onChange={(e) => set("raw_dir", e.target.value)} /></label>
            <label className="field">Memori Level 3 <span className="hint">Aturan dari keputusan gerbang, dibaca agen di alur berikutnya</span><input type="text" value={f.memory_path} onChange={(e) => set("memory_path", e.target.value)} /></label>
            <label className="field">Tabel padanan O*NET <span className="hint">Kode O*NET per jabatan untuk konteks pasar kerja; kosong: dilewati</span>
              <input type="text" value={f.matches_file} onChange={(e) => set("matches_file", e.target.value)} />
            </label>
          </div>
        </Fold>
        <Fold title="Opsi lanjutan" open={moreOpen} setOpen={setMoreOpen}>
          <div className="row">
            <label className="field">Batas putaran Enrichment <span className="hint">Berapa kali Enrichment boleh berjalan, termasuk koreksi di HC1</span>
              <input type="number" min={1} max={5} value={f.max_rounds} onChange={(e) => set("max_rounds", e.target.value)} />
            </label>
            <label className="field">Permintaan HR (Retention) <span className="hint">Batasi analisis Retention ke satu cluster</span>
              <select value={f.cluster} onChange={(e) => set("cluster", e.target.value)}>
                <option value={NO_REQUEST}>Tidak ada</option>
                {config.clusters.map((c) => <option key={c} value={c}>Cluster {c}</option>)}
              </select>
            </label>
            <label className="field">Fase karier <span className="hint">Masa kerja; aktif bila cluster dipilih</span>
              <select value={f.phase} disabled={f.cluster === NO_REQUEST} onChange={(e) => set("phase", e.target.value)}>
                <option value="">Semua</option>
                {config.career_phases.map((p) => <option key={p} value={p}>{p}</option>)}
              </select>
            </label>
          </div>
        </Fold>
      </div>

      <div className="start-bar">
        {problems?.map((p) => <Alert key={p} kind="error">Masukan belum lengkap: {p}</Alert>)}
        {startError && <Alert kind="error">Alur tidak dimulai: {startError}</Alert>}
        <div className="actions">
          <button className="primary" onClick={start} disabled={starting || stale || problems === null || problems.length > 0}>
            {starting ? "Memulai…" : "Mulai alur"}
          </button>
          <span className="small muted">
            {stale ? "Memeriksa masukan…" : `${config.mode_labels[f.mode]} · ${agentCount(config.stage_agents, agents)} agen · ${config.kind_labels[f.hc_kind]}`}
          </span>
        </div>
      </div>
    </>
  );
}
