// Alur aktif: rel tahap di kiri, gerbang yang menunggu dan isi bagian terpilih di kanan. Selama alur berjalan, state diambil ulang tiap 4 detik.
import { useCallback, useEffect, useState } from "react";
import { go } from "../App";
import { agentCount, api, messageOf } from "../api";
import { CostGate, HcGate } from "../components/Gates";
import { EXTRA_SECTIONS, SECTIONS } from "../components/Results";
import { Alert, Empty } from "../components/ui";
import type { Config, RunState, Step } from "../types";

const POLL_MS = 4000;
const MARK = { done: "✓", wait: "!", stop: "×", idle: "·" } as const;

/** Bagian yang dibuka otomatis: tahap yang menunggu gerbang, tahap yang sedang berjalan, Insight bila selesai, atau tahap terakhir. */
function defaultSection(state: RunState): string {
  const waiting = state.steps.find((s) => s.state === "wait");
  if (waiting) return waiting.node;
  const lastDone = [...state.steps].reverse().find((s) => s.state !== "idle");
  if (state.running) return state.steps[state.steps.indexOf(lastDone ?? state.steps[0]) + (lastDone ? 1 : 0)]?.node ?? state.steps[0].node;
  if (state.values?.status === "finished") return "insight";
  return lastDone?.node ?? state.steps[0].node;
}

function Rail({ steps, current, choose }: { steps: Step[]; current: string; choose: (x: string) => void }) {
  const item = (key: string, top: string | null, title: string, state?: Step["state"], text?: string) => (
    <li key={key}>
      <button className={`rail-item ${state ?? ""}`} aria-current={current === key ? "true" : undefined} onClick={() => choose(key)}>
        {state && <span className="rail-mark" aria-hidden="true">{MARK[state]}</span>}
        <span className="rail-text">
          {top && <span className="rail-top">{top}</span>}
          <span className="rail-title">{title}</span>
          {text && <span className="rail-state">{text}</span>}
        </span>
      </button>
    </li>
  );
  return (
    <nav className="rail" aria-label="Posisi alur">
      <ol>{steps.map((s) => item(s.node, s.top, s.title, s.state, s.text))}</ol>
      <ul className="rail-extra">{EXTRA_SECTIONS.map(([key, title]) => item(key, null, title))}</ul>
    </nav>
  );
}

export default function RunPage({ config, thread, outputDir }: { config: Config; thread: string; outputDir: string }) {
  const [state, setState] = useState<RunState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [section, setSection] = useState<string | null>(null);

  const [retrying, setRetrying] = useState(false);

  const load = useCallback(() => {
    api.get<RunState>(`/runs/${thread}`, { output_dir: outputDir }).then((s) => { setState(s); setError(null); }).catch((e) => setError(messageOf(e)));
  }, [thread, outputDir]);

  useEffect(() => { setState(null); setSection(null); load(); }, [load]);
  useEffect(() => {
    if (!state?.running) return;
    const t = setInterval(load, POLL_MS);
    return () => clearInterval(t);
  }, [state?.running, load]);

  const gateKey = state?.gate ? `${state.gate.point}-${state.gate.stage ?? ""}-${state.gate.round ?? ""}-${state.values?.log?.length ?? 0}` : "";
  const autoKey = state ? `${gateKey}|${state.running}|${state.values?.status ?? ""}` : "";
  useEffect(() => { if (state) setSection(defaultSection(state)); }, [autoKey]);   // eslint-disable-line react-hooks/exhaustive-deps

  const retry = () => {
    setRetrying(true);
    api.post(`/runs/${thread}/retry`, {}, { output_dir: outputDir }).then(load).catch((e) => setError(messageOf(e))).finally(() => setRetrying(false));
  };

  const current = section ?? (state ? defaultSection(state) : "");
  const Body = SECTIONS[current];
  const title = state?.steps.find((s) => s.node === current)?.title ?? EXTRA_SECTIONS.find(([k]) => k === current)?.[1] ?? "";

  return (
    <>
      <div className="run-head">
        <div>
          <p style={{ margin: "0 0 .3rem" }}><a href="#/">Daftar alur</a></p>
          <h1 className="run-title mono">{thread}</h1>
          {state && (
            <p className="small muted" style={{ margin: ".3rem 0 0" }}>
              {state.values?.mode === "from_locked" ? "Data terkunci" : "Raw data"} · {agentCount(config.stage_agents, state.record.agents)} agen · catatan {state.values?.hc_kind ?? state.record.hc_kind} · {state.model_calls} panggilan model · keluaran <code>{state.run_folder}</code>
            </p>
          )}
        </div>
        <button onClick={() => go("/")} title="Kembali ke daftar alur. Alur tetap tersimpan dan dapat dibuka lagi.">Tutup alur</button>
      </div>
      {error && <Alert kind="error">{error}</Alert>}
      {!state && !error && <p className="muted">Memuat alur…</p>}
      {state && !state.found && <Empty>Checkpoint alur ini tidak ditemukan di folder keluaran.</Empty>}
      {state?.found && (
        <div className="run-layout">
          <Rail steps={state.steps} current={current} choose={setSection} />
          <div className="run-main">
            {state.error && <Alert kind="error">Alur berhenti karena galat: {state.error}</Alert>}
            {state.can_retry && (
              <Alert kind="warning">
                Node <code>{state.next.join(", ")}</code> belum selesai. Setelah penyebab galat diatasi, ulangi node itu saja; hasil tahap sebelumnya tetap dipakai.{" "}
                <button onClick={retry} disabled={retrying}>{retrying ? "Mengulang…" : "Ulangi node"}</button>
              </Alert>
            )}
            {state.running && (
              <Alert kind="info">
                Alur berjalan sejak {state.started} · {state.model_calls} panggilan model. Jangan matikan server.
              </Alert>
            )}
            {!state.running && state.gate && (
              <section className="panel gate" aria-label="Gerbang yang menunggu">
                {state.gate.point === "cost" ? (
                  <CostGate key={gateKey} config={config} gate={state.gate} thread={thread} outputDir={outputDir} onSent={load} />
                ) : (
                  <HcGate key={gateKey} config={config} gate={state.gate} thread={thread} outputDir={outputDir} onSent={load} memoryOn={Boolean(state.values?.memory_path)} values={state.values} />
                )}
              </section>
            )}
            {!state.running && !state.gate && state.status_text && (
              <Alert kind={state.values?.status === "finished" ? "success" : "warning"}>{state.status_text}</Alert>
            )}
            <section className="run-section" aria-labelledby="section-title">
              <h2 id="section-title">{title}</h2>
              {Body ? <Body config={config} values={state.values ?? {}} thread={thread} outputDir={outputDir} /> : null}
            </section>
          </div>
        </div>
      )}
    </>
  );
}
