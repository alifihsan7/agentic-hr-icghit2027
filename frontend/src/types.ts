// Bentuk data dari API. State orkestrator dibiarkan longgar (Json) karena isinya ditulis kode Python per tahap.

export type Json = any; // eslint-disable-line @typescript-eslint/no-explicit-any

export interface MemoryField {
  name: string;
  choices: string[] | null;
  range: [number, number] | null;
}

export interface MemoryTemplate {
  key: string;
  point: "HC1" | "HC2";
  agent: string;
  dataset: string;
  label: string;
  fields: MemoryField[];
}

export interface Config {
  preset: Json;
  preset_problems: string[];
  preset_path: string | null;
  defaults: {
    output_dir: string;
    raw_dir: string;
    matches_file: string;
    hc_log: string;
    memory_path: string;
    limits: { max_calls: number; max_tokens: number };
    sizes: Record<string, number>;
  };
  stage_agents: Record<string, string[]>;
  agent_names: Record<string, string>;
  agent_labels: Record<string, string>;
  phase_labels: Record<string, string>;
  stage_labels: Record<string, string>;
  mode_labels: Record<string, string>;
  kind_labels: Record<string, string>;
  summary_keys: string[];
  decisions: string[];
  decision_labels: Record<string, string>;
  reason_required: string[];
  passing: string[];
  clusters: string[];
  career_phases: string[];
  size_of: Record<string, string>;
  memory_templates: MemoryTemplate[];
  circular_note: string;
  general_limits: string;
  code_labels: Record<string, string>;
  programs: { id: string; name: string; action: string; columns: string[]; source: string; supporting_only: boolean }[];
}

export interface Step {
  node: string;
  top: string;
  title: string;
  state: "done" | "wait" | "stop" | "idle";
  text: string;
}

export interface RunRecord {
  thread: string;
  date: string;
  mode: string;
  agents: string[];
  hc_kind: string;
  cost_gates?: boolean;
}

export interface RunState {
  thread: string;
  output_dir: string;
  run_folder: string;
  record: RunRecord;
  values: Json;
  gate: Json | null;
  next: string[];
  running: boolean;
  started: string | null;
  error: string | null;
  can_retry: boolean;
  model_calls: number;
  found: boolean;
  status_text: string | null;
  steps: Step[];
}
