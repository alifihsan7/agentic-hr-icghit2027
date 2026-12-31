// Data terkunci: mencocokkan hash berkas terkunci hasil alur dengan manifestnya. Hanya membaca.
import { useEffect, useState } from "react";
import { api, messageOf } from "../api";
import { Alert, Empty, Metric, PageHead, Table } from "../components/ui";
import type { Config, Json } from "../types";

interface Folder { name: string; path: string }

export default function LockedPage({ config }: { config: Config }) {
  const [root, setRoot] = useState<string>(config.preset?.output_dir ?? config.defaults.output_dir);
  const [folders, setFolders] = useState<Folder[] | null>(null);
  const [chosen, setChosen] = useState("");
  const [result, setResult] = useState<Json | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const t = setTimeout(() => {
      api.get<Folder[]>("/locked", { output_dir: root.trim() || "." }).then((f) => { setFolders(f); setChosen(f[0]?.path ?? ""); setError(null); })
        .catch((e) => setError(messageOf(e)));
    }, 400);
    return () => clearTimeout(t);
  }, [root]);

  const verify = (folder: string) => {
    setResult(null);
    api.get<Json>("/locked/verify", { folder }).then(setResult).catch((e) => setError(messageOf(e)));
  };
  useEffect(() => { if (chosen) verify(chosen); }, [chosen]);

  const rows = result ? Object.entries(result.files).map(([file, status]) => ({ file, status })) : [];

  return (
    <>
      <PageHead title="Data terkunci" />
      <label className="field">Folder keluaran
        <input type="text" value={root} onChange={(e) => setRoot(e.target.value)} />
      </label>
      {error && <Alert kind="error">{error}</Alert>}
      {folders && !folders.length && <div style={{ marginTop: "1rem" }}><Empty>Belum ada data terkunci di folder ini.</Empty></div>}
      {folders && folders.length > 0 && (
        <>
          <div className="row" style={{ marginTop: "1rem" }}>
            <label className="field">Alur
              <select value={chosen} onChange={(e) => setChosen(e.target.value)}>{folders.map((f) => <option key={f.path} value={f.path}>{f.name}</option>)}</select>
            </label>
            <div style={{ flex: "0 0 auto" }}><button onClick={() => verify(chosen)}>Periksa ulang</button></div>
          </div>
          {!result && <p className="muted">Memeriksa hash…</p>}
          {result && (
            <>
              <div className="metrics">
                <Metric label="Berkas cocok" value={`${rows.filter((r) => r.status === "cocok").length}/${rows.length}`} />
                <Metric label="Manifest" value={result.manifest ? "ada" : "tidak ada"} />
              </div>
              <Table rows={rows} columns={["file", "status"]} />
              {result.manifest && (
                <details>
                  <summary>Manifest</summary>
                  <p className="small">Disetujui {result.manifest.approved_by?.id} ({result.manifest.approved_by?.decision}), dikunci {result.manifest.locked_date}, thread {result.manifest.run?.thread} putaran {result.manifest.run?.round}.</p>
                  <pre className="summary">{JSON.stringify(result.manifest, null, 2)}</pre>
                </details>
              )}
            </>
          )}
        </>
      )}
    </>
  );
}
