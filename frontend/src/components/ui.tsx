// Komponen dasar: pesan, keadaan kosong, tabel, metrik, kepala halaman.
import { Fragment, useState, type ReactNode } from "react";
import type { Json } from "../types";

const ALERT_WORD = { error: "Galat:", warning: "Perhatian:", success: "Selesai:", info: "Info:" } as const;

export function Alert({ kind, children }: { kind: keyof typeof ALERT_WORD; children: ReactNode }) {
  return (
    <div className={`alert ${kind}`} role={kind === "error" ? "alert" : "status"}>
      <strong>{ALERT_WORD[kind]}</strong>
      {children}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}

export function PageHead({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="page-head">
      <h1>{title}</h1>
      {children && <p>{children}</p>}
    </header>
  );
}

export function Metric({ label, value, note }: { label: string; value: ReactNode; note?: string }) {
  return (
    <div className="metric">
      <div className="k">{label}</div>
      <div className="v">{value}</div>
      {note && <div className="small muted">{note}</div>}
    </div>
  );
}

function cell(v: Json): string {
  if (v === null || v === undefined) return "";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

/** Tabel dari daftar objek; kolom diambil dari baris pertama bila tidak diberikan. Kolom `detail` (teks panjang) tidak jadi kolom,
 *  tetapi dibuka per baris. */
export function Table({ rows, columns, caption, detail = [] }: { rows: Json[]; columns?: string[]; caption?: string; detail?: string[] }) {
  const [open, setOpen] = useState<Set<number>>(new Set());
  const cols = (columns ?? Array.from(new Set(rows.flatMap((r) => Object.keys(r ?? {}))))).filter((c) => !detail.includes(c));
  if (!rows.length) return null;
  const toggle = (i: number) => setOpen((s) => { const n = new Set(s); n.has(i) ? n.delete(i) : n.add(i); return n; });
  return (
    <div className="table-wrap">
      <table>
        {caption && <caption className="small muted" style={{ textAlign: "left", padding: ".4rem .6rem" }}>{caption}</caption>}
        <thead>
          <tr>{cols.map((c) => <th key={c} scope="col">{c}</th>)}{detail.length > 0 && <th scope="col"><span className="sr-only">detail</span></th>}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => {
            const extra = detail.filter((c) => cell(r?.[c]) !== "");
            return (
              <Fragment key={i}>
                <tr>
                  {cols.map((c) => (
                    <td key={c} className={typeof r?.[c] === "number" ? "num" : cell(r?.[c]).length > 40 ? "long" : cell(r?.[c]).length > 20 ? "medium" : undefined}>{cell(r?.[c])}</td>
                  ))}
                  {detail.length > 0 && (
                    <td>{extra.length > 0 && <button type="button" className="link" aria-expanded={open.has(i)} onClick={() => toggle(i)}>{open.has(i) ? "tutup" : "detail"}</button>}</td>
                  )}
                </tr>
                {open.has(i) && (
                  <tr className="row-detail">
                    <td colSpan={cols.length + 1}>
                      <dl className="kv">{extra.map((c) => [<dt key={c + "t"}>{c}</dt>, <dd key={c + "d"}>{cell(r[c])}</dd>])}</dl>
                    </td>
                  </tr>
                )}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function downloadCsv(rows: Json[], columns: string[], name: string) {
  const esc = (v: Json) => {
    const s = cell(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const text = [columns.join(","), ...rows.map((r) => columns.map((c) => esc(r[c])).join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  a.click();
  URL.revokeObjectURL(url);
}
