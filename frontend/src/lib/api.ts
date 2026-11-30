// Typed client for the FastAPI backend.

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// The backend's access key (APP_ACCESS_KEY). It is typed in by the user and kept only in this
// browser - it is never part of the build.
const KEY_STORAGE = "graphrag-access-key";
export const UNAUTHORIZED_EVENT = "graphrag:unauthorized";

export function getAccessKey(): string {
  try {
    return localStorage.getItem(KEY_STORAGE) ?? "";
  } catch {
    return "";
  }
}

export function setAccessKey(key: string) {
  try {
    if (key) localStorage.setItem(KEY_STORAGE, key);
    else localStorage.removeItem(KEY_STORAGE);
  } catch {}
}

export type DocStatus = "queued" | "processing" | "ready" | "failed" | "deleting";

export interface Doc {
  id: string;
  filename: string;
  size: number;
  status: DocStatus;
  progress: number;
  chunks: number;
  entities: number;
  relationships: number;
  error: string | null;
  created_at: number;
}

export interface Health {
  status: string;
  auth_required?: boolean;
  llm_configured: boolean;
  llm_provider: string;
  llm_model: string | null;
  embedding_model: string;
}

export interface Stats {
  documents: number;
  documents_ready: number;
  chunks: number;
  entities: number;
  relationships: number;
  entity_types: Record<string, number>;
  top_relations: Record<string, number>;
  communities: number;
  community_status: { status: string; error: string | null; stale: boolean };
}

export interface EntitySummary {
  id: string;
  name: string;
  type: string;
  description: string;
  degree: number;
  community: number | null;
  doc_ids: string[];
  aliases: string[];
}

export interface Relationship {
  source: string;
  target: string;
  source_name: string;
  target_name: string;
  relation: string;
  description: string;
  weight: number;
  doc_ids: string[];
  chunk_ids: string[];
}

export interface EntityDetail extends EntitySummary {
  descriptions: string[];
  relationships: Relationship[];
  documents: { id: string; name: string }[];
  mentions: { chunk_id: string; doc_name: string; text: string }[];
}

export interface GraphLink {
  source: string;
  target: string;
  relation: string;
  weight: number;
}

export interface GraphData {
  nodes: EntitySummary[];
  links: GraphLink[];
  total_nodes: number;
}

export interface PathResult {
  source: string;
  target: string;
  paths: {
    nodes: EntitySummary[];
    steps: { from: string; to: string; relationships: Relationship[] }[];
  }[];
}

export interface Community {
  id: number;
  title: string;
  summary: string;
  findings: string[];
  size: number;
  members: string[];
  top_entities: string[];
}

export interface Source {
  id: string;
  chunk_id: string;
  doc_id: string;
  doc_name: string;
  text: string;
  similarity: number;
}

export type QueryMode = "graph" | "vector" | "global";

export interface QueryResponse {
  answer: string;
  mode: QueryMode;
  sources: Source[];
  entities: EntitySummary[];
  relationships: Relationship[];
  paths: string[][];
  communities: { id: number; title: string; summary?: string }[];
  seed_entities?: string[];
  note?: string;
}

// FastAPI validation errors (422) arrive as a list like [{loc: ["body", "title"], msg: "..."}].
function validationMessage(detail: unknown): string {
  if (!Array.isArray(detail)) return JSON.stringify(detail);
  return detail
    .map((e: { loc?: unknown[]; msg?: string }) => {
      const field = (e.loc ?? []).filter((p) => p !== "body" && p !== "query").join(".");
      return field ? `${field}: ${e.msg}` : String(e.msg);
    })
    .join("; ");
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  const headers = new Headers(init?.headers);
  const key = getAccessKey();
  if (key) headers.set("X-Access-Key", key);
  try {
    res = await fetch(`${API_URL}${path}`, { ...init, headers });
  } catch {
    throw new Error(`Cannot reach the backend at ${API_URL}. Is it running?`);
  }
  if (res.status === 401 && typeof window !== "undefined") {
    window.dispatchEvent(new Event(UNAUTHORIZED_EVENT)); // opens the access key prompt
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : validationMessage(body.detail);
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<Health>("/api/health"),
  stats: () => request<Stats>("/api/stats"),
  documents: () => request<Doc[]>("/api/documents"),
  upload: (files: File[]) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    return request<{ documents: Doc[]; errors: { filename: string; error: string }[] }>("/api/documents", {
      method: "POST",
      body: form,
    });
  },
  addText: (title: string, text: string) => request<Doc>("/api/documents/text", json({ title, text })),
  loadSamples: () => request<{ documents: Doc[] }>("/api/samples/load", { method: "POST" }),
  deleteDocument: (id: string) => request<{ ok: boolean }>(`/api/documents/${id}`, { method: "DELETE" }),
  retryDocument: (id: string) => request<Doc>(`/api/documents/${id}/retry`, { method: "POST" }),
  graph: (params: { limit?: number; types?: string[]; doc_id?: string; community?: number }) => {
    const q = new URLSearchParams();
    if (params.limit) q.set("limit", String(params.limit));
    if (params.types?.length) q.set("types", params.types.join(","));
    if (params.doc_id) q.set("doc_id", params.doc_id);
    if (params.community !== undefined) q.set("community", String(params.community));
    return request<GraphData>(`/api/graph?${q}`);
  },
  searchEntities: (q: string, limit = 8) =>
    request<EntitySummary[]>(`/api/entities?${new URLSearchParams({ q, limit: String(limit) })}`),
  entity: (id: string) => request<EntityDetail>(`/api/entities/${encodeURIComponent(id)}`),
  path: (source: string, target: string) =>
    request<PathResult>(`/api/graph/path?${new URLSearchParams({ source, target })}`),
  communities: () => request<{ status: Stats["community_status"]; communities: Community[] }>("/api/communities"),
  buildCommunities: () => request<{ ok: boolean }>("/api/communities/build", { method: "POST" }),
  query: (question: string, mode: QueryMode, history: { role: "user" | "assistant"; content: string }[]) =>
    request<QueryResponse>("/api/query", json({ question, mode, history })),
};

// Consistent colours for entity types across the app
export const TYPE_COLORS: Record<string, string> = {
  PERSON: "#60a5fa",
  ORGANIZATION: "#f472b6",
  LOCATION: "#34d399",
  EVENT: "#fbbf24",
  CONCEPT: "#a78bfa",
  PRODUCT: "#fb923c",
};
export const typeColor = (t: string) => TYPE_COLORS[t] ?? "#94a3b8";

const COMMUNITY_PALETTE = [
  "#60a5fa", "#f472b6", "#34d399", "#fbbf24", "#a78bfa", "#fb923c",
  "#22d3ee", "#f87171", "#a3e635", "#e879f9", "#2dd4bf", "#facc15",
];
export const communityColor = (c: number | null) =>
  c === null || c === undefined ? "#64748b" : COMMUNITY_PALETTE[c % COMMUNITY_PALETTE.length];
