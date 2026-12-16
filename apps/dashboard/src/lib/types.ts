export type Persona = "vicktor" | "doom";
export type AssistantState = "starting" | "standby" | "listening" | "thinking" | "speaking" | "muted";

export interface Devices {
  mic?: string;
  speaker?: string;
  brain?: string;
  duplex?: boolean;
}
export interface Gate {
  enabled?: boolean;
  profile?: string | null;
  threshold?: number;
}
export interface Pending {
  kind: string;
  describe: string;
  expires: number;
  at: number; // client receive time (ms)
}
export interface TaskInfo {
  status: "running" | "done";
  text: string;
}
export interface SystemStats {
  cpu: number;
  mem: number;
}

export type Entry =
  | { id: number; kind: "user"; text: string; ts: number; speaker: string | null; score: number; status: string; ignored: boolean; reason: string; typed: boolean }
  | { id: number; kind: "assistant"; text: string; ts: number; persona: Persona }
  | { id: number; kind: "action"; text: string; ts: number; label: string }
  | { id: number; kind: "note"; text: string; ts: number; warn: boolean };

export interface ModeInfo { key: string; label: string }
export interface MoodInfo { label: string; confidence: number; stated: boolean }
export interface StageStats { n: number; p50: number; p95: number; p99: number; last: number }
export interface Metrics {
  stages: Record<string, StageStats>;
  target_first_audio: number;
  within_target: number | null;
  errors: { t: string; what: string }[];
  recoveries: { t: string; what: string }[];
}

export interface Privacy { audio_leaves_mac?: boolean; cloud_audio_providers?: string[]; text_to?: string; allow_cloud?: boolean; usage?: { day: string; providers: Record<string, Record<string, number | boolean>>; limits: Record<string, number> } }
export interface Utterance {
  id: string; outcome: "heard" | "rejected" | "ignored"; text?: string; reason?: string;
  audio?: { seconds: number; rms_dbfs: number; peak: number; clipped: number };
  confidence?: number; quality?: string; models_agree?: boolean | null; language?: string; no_speech?: number;
  stt_seconds?: number; latency_s?: number; speaker?: string | null; speaker_score?: number;
  dropped_frames?: number; stats?: { heard: number; rejected: number; low: number };
}
export interface ConvState { state: string; topic: string | null; suspended: string[]; decisions: string[]; interrupted: boolean }
export interface AudioDev { name: string; transport: string; input: boolean; output: boolean }
export interface AudioEvent { t: string; kind: string; name?: string; failed?: string; to?: string; was?: string; side?: string; error?: string; ok?: boolean }
export interface AudioStatus {
  mode: "auto" | "preferred" | "manual";
  input: string | null;
  output: string | null;
  input_transport: string | null;
  output_transport: string | null;
  devices: AudioDev[];
  chosen: { input: string | null; output: string | null };
  preferred: string[];
  events: AudioEvent[];
}

export interface ServerInfo {
  version: string;
  started: number;
}

export interface ViewState {
  connected: boolean;
  authFailed: boolean; // the server refused our token: retrying cannot help
  serverUp: boolean | null; // /api/health reachable? (null = not checked yet)
  lastConnected: number | null;
  server: ServerInfo | null;
  state: AssistantState;
  persona: Persona;
  muted: boolean;
  devices: Devices;
  gate: Gate;
  pending: Pending | null;
  task: TaskInfo | null;
  system: SystemStats | null;
  audio: AudioStatus | null;
  conv: ConvState | null;
  utterance: Utterance | null;
  privacy: Privacy | null;
  mode: ModeInfo;
  mood: MoodInfo;
  metrics: Metrics | null;
  brainOk: boolean;
  memoryCount: number;
  entries: Entry[];
}
