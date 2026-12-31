// Riwayat Human Cooperate: audit keputusan HC1 dan HC2 dari berkas catatan. Hanya membaca.
import { useEffect, useMemo, useState } from "react";
import { api, messageOf } from "../api";
import { Alert, Empty, Metric, PageHead, Table, downloadCsv } from "../components/ui";
import type { Config, Json } from "../types";

const COLUMNS = ["id", "date", "point", "kind", "decision", "reason", "dataset", "subject", "author"];

function Filter({ legend, options, chosen, setChosen, label }: {
  legend: string; options: string[]; chosen: string[]; setChosen: (x: string[]) => void; label?: (x: string) => string;
}) {
  return (
    <fieldset>
      <legend>{legend}</legend>
      <div className="choices">
        {options.map((o) => (
          <label key={o} className="check">
            <input type="checkbox" checked={chosen.includes(o)} onChange={() => setChosen(chosen.includes(o) ? chosen.filter((x) => x !== o) : [...chosen, o])} />
            {label ? label(o) : o}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export default function DecisionsPage({ config }: { config: Config }) {
  const [path, setPath] = useState<string>(config.preset?.hc_log ?? config.defaults.hc_log);
  const [rows, setRows] = useState<Json[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [points, setPoints] = useState<string[]>([]);
  const [kinds, setKinds] = useState<string[]>([]);
  const [decisions, setDecisions] = useState<string[]>([]);

  useEffect(() => {
    const t = setTimeout(() => {
      if (!path.trim()) return setRows([]);
      api.get<Json[]>("/decisions", { path: path.trim() }).then((r) => {
        setRows(r);
        setError(null);
        setPoints([...new Set(r.map((x) => x.point))].sort());
        setKinds([...new Set(r.map((x) => x.kind))].sort());
        setDecisions([...new Set(r.map((x) => x.decision))].sort());
      }).catch((e) => setError(messageOf(e)));
    }, 400);
    return () => clearTimeout(t);
  }, [path]);

  const all = rows ?? [];
  const shown = useMemo(() => all.filter((r) => points.includes(r.point) && kinds.includes(r.kind) && decisions.includes(r.decision)), [all, points, kinds, decisions]);
  const table = shown.map((r) => Object.fromEntries(COLUMNS.map((c) => [c, c === "decision" ? config.decision_labels[r[c]] ?? r[c] : r[c]])));

  return (
    <>
      <PageHead title="Riwayat keputusan" />
      <label className="field">Berkas catatan Human Cooperate
        <input type="text" value={path} onChange={(e) => setPath(e.target.value)} />
      </label>
      {error && <Alert kind="error">{error}</Alert>}
      {rows && !all.length && <div style={{ marginTop: "1rem" }}><Empty>Belum ada keputusan di berkas ini.</Empty></div>}
      {all.length > 0 && (
        <>
          <div className="grid-2" style={{ marginTop: "1rem" }}>
            <Filter legend="Gerbang" options={[...new Set(all.map((r) => r.point))].sort()} chosen={points} setChosen={setPoints} />
            <Filter legend="Jenis catatan" options={[...new Set(all.map((r) => r.kind))].sort()} chosen={kinds} setChosen={setKinds} />
            <Filter legend="Keputusan" options={[...new Set(all.map((r) => r.decision))].sort()} chosen={decisions} setChosen={setDecisions}
              label={(d) => config.decision_labels[d] ?? d} />
          </div>
          <div className="metrics">
            <Metric label="Keputusan tampil" value={`${shown.length}/${all.length}`} />
            <Metric label="HC1" value={shown.filter((r) => r.point === "HC1").length} />
            <Metric label="HC2" value={shown.filter((r) => r.point === "HC2").length} />
          </div>
          <Table rows={table} columns={COLUMNS} />
          <button onClick={() => downloadCsv(table, COLUMNS, "hc_decisions.csv")}>Unduh CSV</button>
        </>
      )}
    </>
  );
}
