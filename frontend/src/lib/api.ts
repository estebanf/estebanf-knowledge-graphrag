export type SourceMetadata = Record<string, unknown>;

export type MetadataFilter = {
  key: string;
  value: string;
};

export type SearchResult = {
  score: number;
  chunk: string;
  chunk_id: string;
  source_id: string;
  source_path: string;
  source_metadata: SourceMetadata;
};

export type InsightSourceInfo = {
  source_id: string;
  source_path: string;
  source_metadata: SourceMetadata;
};

export type InsightResult = {
  score: number;
  insight: string;
  insight_id: string;
  topics?: string[];
  sources?: InsightSourceInfo[];
};

export type InsightRelatedGroup = {
  type: "first_hop" | "second_hop";
  sub_query?: string;
  insights: InsightResult[];
};

export type RetrieveInsightResult = {
  insight_id: string;
  insight: string;
  score: number;
  topics?: string[];
  sources?: InsightSourceInfo[];
  related: InsightRelatedGroup[];
};

export type SearchResponse = {
  results: {
    chunks: SearchResult[];
    insights: InsightResult[];
  };
};

export type RetrieveRelated = {
  entity: string;
  chunks: SearchResult[];
  second_level_related: Array<{
    entity: string;
    relationship: {
      label: string;
      metadata: Record<string, string | number | boolean | null>;
    };
    chunks: SearchResult[];
  }>;
};

export type RetrieveResult = SearchResult & {
  related: RetrieveRelated[];
};

export type RetrieveResponse = {
  retrieval_results: RetrieveResult[];
  insights: RetrieveInsightResult[];
};

export type SourceDetail = {
  source_id: string;
  name?: string | null;
  file_name?: string | null;
  file_type?: string | null;
  storage_path: string;
  metadata: SourceMetadata;
  markdown_content: string;
};

export type SourceSummary = {
  source_id: string;
  name?: string | null;
  file_name?: string | null;
  file_type?: string | null;
  metadata: SourceMetadata;
  created_at: string;
  insight_count: number;
};

export type SourceInsight = {
  insight_id: string;
  insight: string;
  topics: string[];
  chunk_id: string;
  chunk_index?: number | null;
  chunk_preview: string;
};

export type SourceListResponse = {
  sources: SourceSummary[];
  total: number;
  limit: number;
  offset: number;
};

export type SourceInsightsResponse = {
  insights: SourceInsight[];
};

export type FacetValue = { value: string; count: number };

export type FacetsResponse = { facets: Record<string, FacetValue[]> };

export type WorkingSet = {
  id: string;
  name: string;
  source_ids: string[];
  source_count: number;
  created_at: string;
};

export type CommunityRunSummary = {
  run_id: string;
  status: "running" | "completed" | "failed";
  created_at: string;
  result?: CommunityResponse;
  error?: string;
};

export type CommunityRunDetail = CommunityRunSummary & {
  params: Record<string, unknown>;
};

export type StageEntry = {
  stage: string;
  at?: string;
  counts?: Record<string, number>;
  error?: string;
};

export type StreamRunCallbacks = {
  onStage?: (entry: StageEntry) => void;
  onResult?: (data: CommunityResponse) => void;
  onError?: (error: { message: string }) => void;
};

export class UnauthorizedError extends Error {
  constructor() {
    super("unauthorized");
    this.name = "UnauthorizedError";
  }
}

type AuthErrorListener = () => void;
let authErrorListener: AuthErrorListener | null = null;

export function onAuthError(fn: AuthErrorListener | null): void {
  authErrorListener = fn;
}

async function ensureOk(response: Response): Promise<void> {
  if (response.status === 401) {
    if (authErrorListener) authErrorListener();
    throw new UnauthorizedError();
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const detail = payload?.detail;
    throw new Error(
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? detail.map((item: { msg: string }) => item.msg).join("; ")
          : `Request failed: ${response.status}`,
    );
  }
}

export async function authFetch(
  input: RequestInfo,
  init: RequestInit = {},
): Promise<Response> {
  const response = await fetch(input, { credentials: "include", ...init });
  if (response.status === 401 && authErrorListener) {
    authErrorListener();
  }
  return response;
}

async function postJson<T>(url: string, body: object): Promise<T> {
  const response = await fetch(url, {
    method: "POST",
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });

  await ensureOk(response);
  return response.json() as Promise<T>;
}

async function patchJson<T>(url: string, body: object): Promise<T> {
  const response = await fetch(url, {
    method: "PATCH",
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });

  await ensureOk(response);
  return response.json() as Promise<T>;
}

export async function getSource(sourceId: string): Promise<SourceDetail> {
  const response = await fetch(`/api/sources/${sourceId}`, {
    credentials: "include",
  });
  await ensureOk(response);
  return response.json() as Promise<SourceDetail>;
}

export async function listSources(
  limit = 20,
  offset = 0,
  metadataFilters: MetadataFilter[] = [],
  q = "",
): Promise<SourceListResponse> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  metadataFilters.forEach((filter) =>
    params.append("metadata", `${filter.key}:${filter.value}`),
  );
  if (q.trim()) params.set("q", q.trim());
  const response = await fetch(`/api/sources?${params.toString()}`, {
    credentials: "include",
  });
  await ensureOk(response);
  return response.json() as Promise<SourceListResponse>;
}

export async function getSourceInsights(
  sourceId: string,
): Promise<SourceInsightsResponse> {
  const response = await fetch(`/api/sources/${sourceId}/insights`, {
    credentials: "include",
  });
  await ensureOk(response);
  return response.json() as Promise<SourceInsightsResponse>;
}

export async function getFacets(
  metadataFilters: MetadataFilter[] = [],
): Promise<FacetsResponse> {
  const params = new URLSearchParams();
  metadataFilters.forEach((filter) =>
    params.append("metadata", `${filter.key}:${filter.value}`),
  );
  const query = params.toString();
  const response = await fetch(
    `/api/sources/facets${query ? `?${query}` : ""}`,
    { credentials: "include" },
  );
  await ensureOk(response);
  return response.json() as Promise<FacetsResponse>;
}

export async function listWorkingSets(): Promise<{
  working_sets: WorkingSet[];
}> {
  const response = await fetch("/api/working-sets", { credentials: "include" });
  await ensureOk(response);
  const payload = (await response.json()) as { working_sets: WorkingSet[] };
  return payload.working_sets ? payload : { working_sets: [] };
}

export function createWorkingSet(
  name: string,
  source_ids: string[],
): Promise<{ id: string }> {
  return postJson("/api/working-sets", { name, source_ids });
}

export function updateWorkingSet(
  id: string,
  payload: { name?: string; source_ids?: string[] },
): Promise<WorkingSet> {
  return patchJson(`/api/working-sets/${id}`, payload);
}

export async function deleteWorkingSet(
  id: string,
): Promise<{ deleted: string }> {
  const response = await fetch(`/api/working-sets/${id}`, {
    method: "DELETE",
    credentials: "include",
  });
  await ensureOk(response);
  return response.json() as Promise<{ deleted: string }>;
}

export async function getCommunityRun(id: string): Promise<CommunityRunDetail> {
  const response = await fetch(`/api/community/runs/${id}`, {
    credentials: "include",
  });
  await ensureOk(response);
  return response.json() as Promise<CommunityRunDetail>;
}

export async function streamRunEvents(
  runId: string,
  callbacks: StreamRunCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`/api/community/runs/${runId}/events`, {
    credentials: "include",
    signal,
  });

  if (!response.body) {
    await ensureOk(response);
    throw new Error(`Request failed: ${response.status}`);
  }
  await ensureOk(response);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    // sse-starlette (community runs) uses "\r\n" line separators by default;
    // the hand-rolled answer stream above uses "\n". Tolerate either.
    const events = buffer.split(/\r\n\r\n|\n\n/);
    buffer = events.pop() ?? "";

    for (const eventBlock of events) {
      const lines = eventBlock.split(/\r\n|\n/);
      const eventName = lines
        .find((line) => line.startsWith("event: "))
        ?.slice(7)
        .trim();
      const data = lines.find((line) => line.startsWith("data: "))?.slice(6);

      if (!eventName || !data) {
        continue;
      }

      const payload = JSON.parse(data);
      if (eventName === "stage") {
        callbacks.onStage?.(payload);
      } else if (eventName === "result") {
        callbacks.onResult?.(payload);
      } else if (eventName === "error") {
        callbacks.onError?.(payload);
      }
    }
  }
}

export type CommunityEntity = {
  entity_id: string;
  canonical_name: string;
  entity_type: string;
};

export type CommunityContributingSource = {
  source_id: string;
  source_name: string;
};

export type CommunityChunk = {
  chunk_id: string;
  source_id: string;
  source_name: string;
  entity_overlap_count: number;
  score: number;
  content: string;
};

export type CommunityItem = {
  community_id: string;
  is_cross_source: boolean;
  entity_count: number;
  entities: CommunityEntity[];
  contributing_sources: CommunityContributingSource[];
  chunks: CommunityChunk[];
  summary: string;
};

export type CommunityResponse = {
  metadata: {
    scope_mode: string;
    source_count: number;
    sources_excluded: Array<{ source_id: string; reason: string }>;
    parameters: {
      semantic_threshold: number;
      source_cooc_weight: number;
      cutoff: number;
      min_community_size: number;
      top_k_chunks: number;
    };
  };
  communities: CommunityItem[];
  virtual_merges?: Array<{
    representative_id: string;
    merged_ids: string[];
    canonical_names: string[];
  }>;
};

export type ThemeReportSummary = {
  id: string;
  run_id: string;
  status: "generating" | "completed" | "partial" | "failed";
  model: string;
  created_at: string;
};

export type ThemeReportEvidenceChunk = {
  content: string;
  source: string;
};

export type ThemeReportCommunity = {
  label: string;
  community_type: string;
  confidence: number;
  cross_source: boolean;
  summary: string;
  key_entities: string[];
  key_sources: string[];
  evidence_chunks: ThemeReportEvidenceChunk[];
  all_entities: string[];
};

export type ThemeReportBucket = {
  name: string;
  member_community_labels: string[];
  why: string;
};

export type ThemeReportDetail = ThemeReportSummary & {
  failed_community_ids: number[];
  report: {
    communities: ThemeReportCommunity[];
    buckets: ThemeReportBucket[];
    narrative: string;
    cleanup_recommendations: string[];
  };
};

export type EvidenceItem = {
  source_id: string;
  source_name: string;
  text: string;
};

export type SavedAnswer = {
  id: string;
  question: string;
  answer: string;
  model: string;
  params: Record<string, unknown>;
  evidence_snapshot: EvidenceItem[];
  created_at: string;
};

export function generateTheme(
  runId: string,
  model?: string,
): Promise<{ id: string }> {
  return postJson<{ id: string }>("/api/themes", {
    run_id: runId,
    ...(model ? { model } : {}),
  });
}

export async function listThemes(
  limit = 20,
  offset = 0,
): Promise<{
  reports: ThemeReportSummary[];
  total: number;
  limit: number;
  offset: number;
}> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  const response = await fetch(`/api/themes?${params.toString()}`, {
    credentials: "include",
  });
  await ensureOk(response);
  return response.json();
}

export async function getTheme(id: string): Promise<ThemeReportDetail> {
  const response = await fetch(`/api/themes/${id}`, { credentials: "include" });
  await ensureOk(response);
  return response.json() as Promise<ThemeReportDetail>;
}

export function regenerateTheme(
  id: string,
  model?: string,
): Promise<{ id: string }> {
  return postJson<{ id: string }>(`/api/themes/${id}/regenerate`, {
    ...(model ? { model } : {}),
  });
}

export function saveAnswer(
  question: string,
  answer: string,
  model: string,
  params: Record<string, unknown>,
  evidence: EvidenceItem[],
): Promise<{ id: string }> {
  return postJson<{ id: string }>("/api/answers", {
    question,
    answer,
    model,
    params,
    evidence,
  });
}

export async function listAnswers(
  limit = 20,
  offset = 0,
): Promise<{
  answers: SavedAnswer[];
  total: number;
  limit: number;
  offset: number;
}> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  const response = await fetch(`/api/answers?${params.toString()}`, {
    credentials: "include",
  });
  await ensureOk(response);
  return response.json();
}

export async function getAnswer(id: string): Promise<SavedAnswer> {
  const response = await fetch(`/api/answers/${id}`, {
    credentials: "include",
  });
  await ensureOk(response);
  return response.json() as Promise<SavedAnswer>;
}

export async function deleteAnswer(id: string): Promise<{ deleted: string }> {
  const response = await fetch(`/api/answers/${id}`, {
    method: "DELETE",
    credentials: "include",
  });
  await ensureOk(response);
  return response.json() as Promise<{ deleted: string }>;
}
