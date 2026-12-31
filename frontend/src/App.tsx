// Kerangka: navigasi hash (#/ daftar alur, #/baru, #/alur?..., #/riwayat, #/terkunci), jadi server cukup melayani index.html.
import { useEffect, useState } from "react";
import { api, messageOf } from "./api";
import { Alert } from "./components/ui";
import DecisionsPage from "./pages/DecisionsPage";
import LockedPage from "./pages/LockedPage";
import RunPage from "./pages/RunPage";
import RunsPage from "./pages/RunsPage";
import StartPage from "./pages/StartPage";
import type { Config } from "./types";

export function useHash(): [string, URLSearchParams] {
  const read = () => {
    const [path, query] = (window.location.hash.slice(1) || "/").split("?");
    return [path, new URLSearchParams(query ?? "")] as [string, URLSearchParams];
  };
  const [state, setState] = useState(read);
  useEffect(() => {
    const on = () => setState(read());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return state;
}

export function go(path: string, params?: Record<string, string>) {
  window.location.hash = path + (params ? "?" + new URLSearchParams(params).toString() : "");
}

const NAV = [
  { path: "/", label: "Alur", match: (p: string) => p === "/" || p === "/alur" || p === "/baru" },
  { path: "/riwayat", label: "Riwayat Human Cooperate", match: (p: string) => p === "/riwayat" },
  { path: "/terkunci", label: "Data terkunci", match: (p: string) => p === "/terkunci" },
];

export default function App() {
  const [path, params] = useHash();
  const [config, setConfig] = useState<Config | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.get<Config>("/config").then(setConfig).catch((e) => setError(messageOf(e)));
  }, []);

  let page = null;
  if (config) {
    if (path === "/alur" && params.get("thread") && params.get("out")) page = <RunPage config={config} thread={params.get("thread")!} outputDir={params.get("out")!} />;
    else if (path === "/riwayat") page = <DecisionsPage config={config} />;
    else if (path === "/terkunci") page = <LockedPage config={config} />;
    else if (path === "/baru") page = <StartPage config={config} />;
    else page = <RunsPage config={config} />;
  }

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="#/">Agentic DS · HR Analytics</a>
          <nav className="nav" aria-label="Halaman">
            {NAV.map((n) => (
              <a key={n.path} href={`#${n.path}`} aria-current={n.match(path) ? "page" : undefined}>{n.label}</a>
            ))}
          </nav>
        </div>
      </header>
      <main>
        {error && <Alert kind="error">Server API tidak dapat dihubungi ({error}). Jalankan <code>python -m agentic_ds.web</code> dari akar repositori.</Alert>}
        {!config && !error && <p className="muted">Memuat pengaturan dari server…</p>}
        {page}
      </main>
    </>
  );
}
