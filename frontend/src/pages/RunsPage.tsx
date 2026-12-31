// Daftar alur yang pernah dimulai dari antarmuka, terbaru di atas.
import { useEffect, useState } from "react";
import { go } from "../App";
import { agentCount, api, messageOf } from "../api";
import { Alert, Empty, PageHead } from "../components/ui";
import type { Config, RunRecord } from "../types";

export default function RunsPage({ config }: { config: Config }) {
  const [outDir, setOutDir] = useState<string>(config.preset?.output_dir ?? config.defaults.output_dir);
  const [runs, setRuns] = useState<RunRecord[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const t = setTimeout(() => {
      if (!outDir.trim()) return setRuns([]);
      api.get<RunRecord[]>("/runs", { output_dir: outDir.trim() }).then((r) => { setRuns(r); setError(null); }).catch((e) => setError(messageOf(e)));
    }, 400);
    return () => clearTimeout(t);
  }, [outDir]);

  return (
    <>
      <PageHead title="Alur" />
      <div className="actions" style={{ marginTop: 0, marginBottom: "1.4rem" }}>
        <button className="primary" onClick={() => go("/baru")}>Mulai alur baru</button>
      </div>
      <label className="field" style={{ maxWidth: "36rem" }}>Folder keluaran
        <input type="text" value={outDir} onChange={(e) => setOutDir(e.target.value)} />
      </label>
      {error && <Alert kind="error">{error}</Alert>}
      {runs && !runs.length && (
        <div style={{ marginTop: "1rem" }}><Empty>Belum ada alur di folder ini.</Empty></div>
      )}
      {runs && runs.length > 0 && (
        <div className="table-wrap" style={{ marginTop: "1rem" }}>
          <table>
            <thead>
              <tr>
                <th scope="col">Alur</th><th scope="col">Dimulai</th><th scope="col">Data</th><th scope="col">Agen</th>
                <th scope="col">Jenis catatan</th><th scope="col"><span className="sr-only">Aksi</span></th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.thread}>
                  <td className="mono">{r.thread}</td>
                  <td>{r.date}</td>
                  <td>{r.mode === "from_locked" ? "data terkunci" : "raw data"}</td>
                  <td>{r.agents.length ? `${agentCount(config.stage_agents, r.agents)} agen` : "tanpa agen"}</td>
                  <td>{r.hc_kind}</td>
                  <td><button onClick={() => go("/alur", { thread: r.thread, out: outDir.trim() })}>Buka</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
