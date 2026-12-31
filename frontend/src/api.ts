// Klien API web. Galat FastAPI ({detail}) diubah menjadi teks yang dapat ditampilkan.

export class ApiError extends Error {
  status: number;
  problems: string[];
  constructor(status: number, problems: string[]) {
    super(problems.join("; "));
    this.status = status;
    this.problems = problems;
  }
}

function problemsOf(detail: unknown): string[] {
  if (Array.isArray(detail)) return detail.map((d) => (typeof d === "string" ? d : (d as { msg?: string }).msg ?? JSON.stringify(d)));
  if (typeof detail === "string") return [detail];
  return [JSON.stringify(detail)];
}

async function request<T>(method: string, path: string, params?: Record<string, string>, body?: unknown): Promise<T> {
  const query = params ? "?" + new URLSearchParams(params).toString() : "";
  const res = await fetch(`/api${path}${query}`, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail: unknown = res.statusText;
    try {
      detail = (await res.json()).detail;
    } catch {
      /* bukan JSON */
    }
    throw new ApiError(res.status, problemsOf(detail));
  }
  return res.json() as Promise<T>;
}

export const api = {
  get: <T,>(path: string, params?: Record<string, string>) => request<T>("GET", path, params),
  post: <T,>(path: string, body: unknown, params?: Record<string, string>) => request<T>("POST", path, params, body),
  url: (path: string, params: Record<string, string>) => `/api${path}?${new URLSearchParams(params).toString()}`,
};

/** Jumlah agen (satu per tahap 3-6) dari daftar agen yang dijalankan. */
export function agentCount(stageAgents: Record<string, string[]>, runs: string[]): number {
  return Object.values(stageAgents).filter((names) => names.some((a) => runs.includes(a))).length;
}

/** Plafon total agen: batas per loop dikali jumlah loop dari server. */
export function ceiling(limits: { max_calls: number | string; max_tokens: number | string }, loops?: number): string {
  if (!loops) return "…";
  const fmt = (v: number | string) => (Number(v) * loops).toLocaleString("id-ID");
  return `${fmt(limits.max_tokens)} token, ${fmt(limits.max_calls)} panggilan (${loops} loop)`;
}

export function messageOf(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
