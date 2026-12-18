import { useEffect, useRef, useState } from "react";
import {
  authFetch,
  generateTheme,
  getCommunityRun,
  streamRunEvents,
  type CommunityResponse,
  type CommunityRunSummary,
  type StageEntry,
  type WorkingSet,
} from "../lib/api";
import {
  bodySchema,
  defaultsFor,
  executeOperation,
  resolveSchema,
  responseError,
  type Values,
} from "../lib/interface";
import { useInterface } from "../components/InterfaceContext";
import SchemaFields from "../components/SchemaFields";
import FieldHelp from "../components/FieldHelp";
import Markdown from "../components/Markdown";
import Icon from "../components/Icon";
import ListingOptions from "../components/ListingOptions";

type Props = {
  onView: (id: string) => void;
  initialSourceIds?: string[];
  onNavigateTheme?: (id: string) => void;
};
export default function CommunityView({
  onView,
  initialSourceIds,
  onNavigateTheme,
}: Props) {
  const contract = useInterface();
  const op = contract?.schema.paths["/api/community/runs"]?.post;
  const [values, setValues] = useState<Values>({ scope_mode: "ids" });
  const [sets, setSets] = useState<WorkingSet[]>([]);
  const [result, setResult] = useState<CommunityResponse | null>(null);
  const [runId, setRunId] = useState("");
  const [status, setStatus] = useState("idle");
  const [stages, setStages] = useState<StageEntry[]>([]);
  const [error, setError] = useState("");
  const [runs, setRuns] = useState<CommunityRunSummary[]>([]);
  const [limit, setLimit] = useState(20);
  const [offset, setOffset] = useState(0);
  const [historyRevision, setHistoryRevision] = useState(0);
  const [historyBusy, setHistoryBusy] = useState(false);
  const [themeModel, setThemeModel] = useState("");
  const [generating, setGenerating] = useState(false);
  const [themeId, setThemeId] = useState("");
  const abort = useRef<AbortController | null>(null);
  useEffect(() => {
    if (contract && op)
      setValues({
        ...defaultsFor(bodySchema(op), contract),
        scope_mode: initialSourceIds?.length ? "ids" : "working_set",
        ...(initialSourceIds?.length ? { source_ids: initialSourceIds } : {}),
      });
  }, [contract, op, initialSourceIds]);
  useEffect(() => {
    let active = true;
    authFetch("/api/working-sets")
      .then(async (r) => {
        if (!r.ok) throw await responseError(r);
        return r.json();
      })
      .then((r) => {
        if (active) setSets(r.working_sets || []);
      })
      .catch((e) => {
        if (active) setError(e.message);
      });
    return () => {
      active = false;
    };
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    setHistoryBusy(true);
    authFetch(`/api/community/runs?limit=${limit}&offset=${offset}`, {
      signal: controller.signal,
    })
      .then(async (r) => {
        if (!r.ok) throw await responseError(r);
        return r.json();
      })
      .then((r) => setRuns(r.runs || []))
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setHistoryBusy(false);
      });
    return () => controller.abort();
  }, [limit, offset, historyRevision]);
  useEffect(() => () => abort.current?.abort(), []);
  async function attach(id: string) {
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    setStatus("running");
    try {
      await streamRunEvents(
        id,
        {
          onStage: (entry) => setStages((prev) => [...prev, entry]),
          onResult: (data) => {
            setResult(data);
            setStatus("completed");
            setHistoryRevision((r) => r + 1);
          },
          onError: (e) => {
            setError(e.message);
            setStatus("failed");
          },
        },
        controller.signal,
      );
      if (!controller.signal.aborted) setHistoryRevision((r) => r + 1);
    } catch (e) {
      if (!controller.signal.aborted) {
        setStatus("disconnected");
        setError(
          e instanceof Error
            ? e.message
            : "Connection to run events lost. Reload the run to reconnect.",
        );
      }
    }
  }
  async function run(e: React.FormEvent) {
    e.preventDefault();
    if (!op) return;
    const mode = values.scope_mode;
    if (mode === "working_set" && !values.working_set_id) {
      setError("Choose a working set.");
      return;
    }
    if (mode === "ids" && !(values.source_ids as string[])?.length) {
      setError("Add at least one source ID.");
      return;
    }
    if (
      (mode === "search" || mode === "retrieve") &&
      !(values.criteria as string[])?.length
    ) {
      setError("Add at least one search or retrieval criterion.");
      return;
    }
    setError("");
    setResult(null);
    setStages([]);
    setStatus("running");
    setThemeId("");
    try {
      const response = await executeOperation(
        "/api/community/runs",
        "post",
        op,
        {},
        values,
      );
      const data = await response.json();
      setRunId(data.run_id);
      setHistoryRevision((r) => r + 1);
      void attach(data.run_id);
    } catch (e) {
      setStatus("failed");
      setError(e instanceof Error ? e.message : "Unable to start run");
    }
  }
  async function load(id: string) {
    abort.current?.abort();
    setError("");
    setStages([]);
    setThemeId("");
    try {
      const detail = await getCommunityRun(id);
      setRunId(id);
      setStatus(detail.status);
      setResult(detail.result || null);
      if (detail.status === "running") void attach(id);
      if (detail.error) setError(detail.error);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to load run");
    }
  }
  async function theme() {
    setGenerating(true);
    setError("");
    try {
      const r = await generateTheme(runId, themeModel || undefined);
      setThemeId(r.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to generate report");
    } finally {
      setGenerating(false);
    }
  }
  let schema = op && contract ? resolveSchema(bodySchema(op), contract) : {};
  if (schema.properties)
    schema = {
      ...schema,
      properties: {
        ...schema.properties,
        working_set_id: {
          ...schema.properties.working_set_id,
          enum: sets.map((s) => s.id),
          enumLabels: Object.fromEntries(sets.map((s) => [s.id, s.name])),
          description:
            "Saved working set used when scope mode is working_set. Source IDs are resolved on the server.",
        },
      },
    };
  const scope = String(values.scope_mode);
  const omit =
    scope === "working_set"
      ? ["source_ids", "criteria"]
      : scope === "ids"
        ? ["working_set_id", "criteria"]
        : ["working_set_id", "source_ids"];
  return (
    <div className="content">
      <form className="query-panel" aria-label="Community form" onSubmit={run}>
        {!contract || !op ? (
          <p className="panel-state">Loading options…</p>
        ) : (
          <>
            <SchemaFields
              contract={contract}
              schema={schema}
              value={values}
              onChange={setValues}
              omit={[
                ...omit,
                "search_options",
                "retrieve_options",
                "community_options",
              ]}
              prefix="CommunityRequest"
            />
            {scope === "working_set" ? (
              <p className="field-default">
                {sets.length
                  ? "Choose a saved working set to use its sources."
                  : "No working sets yet. Create one from Explore or Operations."}
              </p>
            ) : null}
            <details className="advanced-disclosure">
              <summary>Detection and retrieval options</summary>
              <SchemaFields
                contract={contract}
                schema={schema}
                value={values}
                onChange={setValues}
                omit={Object.keys(schema.properties || {}).filter(
                  (k) =>
                    ![
                      "community_options",
                      ...(scope === "search"
                        ? ["search_options"]
                        : scope === "retrieve"
                          ? ["retrieve_options"]
                          : []),
                    ].includes(k),
                )}
              />
            </details>
          </>
        )}
        <div className="community-actions">
          <button
            className="primary-button"
            disabled={status === "running" || !contract}
            type="submit"
          >
            {status === "running" ? "Running…" : "Run"}
          </button>
          {status === "running" ? (
            <button
              className="secondary-button"
              type="button"
              onClick={() => {
                abort.current?.abort();
                setStatus("disconnected");
              }}
            >
              Stop watching
            </button>
          ) : null}
          <span className="field-default">
            Runs continue on the server if you leave this view.
          </span>
        </div>
      </form>
      {error ? (
        <p className="panel-state--error" role="alert">
          {error}
        </p>
      ) : null}
      {runId ? (
        <section className="results-panel">
          <div className="results-panel__header">
            <h3>
              {status === "completed" ? "Detected communities" : "Run progress"}
            </h3>
            <span>{status}</span>
          </div>
          {stages.length ? (
            <details className="stage-progress" open={status === "running"}>
              <summary>Stage activity</summary>
              {stages.map((s, i) => (
                <p key={i}>
                  {s.stage.replace(/_/g, " ")}
                  {s.counts
                    ? ` / ${Object.entries(s.counts)
                        .map(([k, v]) => `${k}: ${v}`)
                        .join(", ")}`
                    : ""}
                  {s.error ? ` / ${s.error}` : ""}
                </p>
              ))}
            </details>
          ) : null}
          {status === "disconnected" ? (
            <button
              className="secondary-button"
              onClick={() => void load(runId)}
            >
              Reconnect to run
            </button>
          ) : null}
          {result ? (
            <>
              <div className="community-cards">
                {result.communities.map((c) => (
                  <article className="community-card" key={c.community_id}>
                    <div className="community-card__header">
                      <h3>Community {c.community_id}</h3>
                      <span>
                        {c.entity_count} entities
                        {c.is_cross_source ? " / Cross-source" : ""}
                      </span>
                    </div>
                    {c.summary ? <Markdown>{c.summary}</Markdown> : null}
                    <div className="community-card__sources">
                      {c.contributing_sources.map((s) => (
                        <button
                          className="ghost-button"
                          key={s.source_id}
                          onClick={() => onView(s.source_id)}
                        >
                          <Icon name="source" />
                          {s.source_name || s.source_id}
                        </button>
                      ))}
                    </div>
                    <details>
                      <summary>Entities and supporting chunks</summary>
                      <p className="community-card__entities">
                        {c.entities.map((e) => e.canonical_name).join(", ")}
                      </p>
                      {c.chunks.map((chunk) => (
                        <article
                          className="community-card__evidence-chunk"
                          key={chunk.chunk_id}
                        >
                          <Markdown>{chunk.content}</Markdown>
                          <button
                            className="ghost-button"
                            onClick={() => onView(chunk.source_id)}
                          >
                            View {chunk.source_name || "source"}
                          </button>
                        </article>
                      ))}
                    </details>
                  </article>
                ))}
              </div>
              {!result.communities.length ? (
                <p className="panel-state">
                  No communities met the detection thresholds.
                </p>
              ) : null}
              {result.communities.length ? (
                <div className="theme-generation">
                  <label>
                    Theme report model
                    <FieldHelp text="Model used for a theme report over this run. Leave empty to use the server default." />
                    <input
                      value={themeModel}
                      onChange={(e) => setThemeModel(e.target.value)}
                      placeholder={String(
                        contract?.defaults.ThemeRequest?.model || "",
                      )}
                    />
                    <span className="field-default">
                      Default:{" "}
                      {String(
                        contract?.defaults.ThemeRequest?.model || "Loading…",
                      )}
                    </span>
                  </label>
                  <button
                    className="primary-button"
                    disabled={generating}
                    onClick={() => void theme()}
                  >
                    {generating ? "Submitting…" : "Generate theme report"}
                  </button>
                  {themeId ? (
                    <button
                      className="secondary-button"
                      onClick={() => onNavigateTheme?.(themeId)}
                    >
                      View report progress
                    </button>
                  ) : null}
                </div>
              ) : null}
              <details className="trace-view">
                <summary>Full results JSON</summary>
                <pre>{JSON.stringify(result, null, 2)}</pre>
              </details>
            </>
          ) : null}
        </section>
      ) : null}
      <section className="results-panel">
        <div className="results-panel__header">
          <h2>Run history</h2>
          <button
            className="ghost-button"
            onClick={() => setHistoryRevision((r) => r + 1)}
          >
            Refresh
          </button>
        </div>
        <ListingOptions
          path="/api/community/runs"
          limit={limit}
          offset={offset}
          onApply={(nextLimit, nextOffset) => {
            setLimit(nextLimit);
            setOffset(nextOffset);
          }}
        />
        {historyBusy ? <p role="status">Loading runs…</p> : null}
        {!runs.length && !historyBusy ? (
          <p className="panel-state">No past runs.</p>
        ) : null}
        <div className="run-history-list">
          {runs.map((r) => (
            <article className="run-history-item" key={r.run_id}>
              <div className="run-history-item__info">
                <span
                  className={`run-status-badge run-status-badge--${r.status}`}
                >
                  {r.status}
                </span>
                <span>{new Date(r.created_at).toLocaleString()}</span>
                <span className="run-history-item__id">{r.run_id}</span>
              </div>
              <button
                className="ghost-button"
                onClick={() => void load(r.run_id)}
              >
                Load
              </button>
            </article>
          ))}
        </div>
        <div className="source-paginator">
          <button
            className="secondary-button"
            disabled={offset === 0 || historyBusy}
            onClick={() => setOffset(Math.max(0, offset - limit))}
          >
            Previous
          </button>
          <button
            className="secondary-button"
            disabled={runs.length < limit || historyBusy}
            onClick={() => setOffset(offset + limit)}
          >
            Next
          </button>
        </div>
      </section>
    </div>
  );
}
