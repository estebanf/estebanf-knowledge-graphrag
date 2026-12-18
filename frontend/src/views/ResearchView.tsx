import { useEffect, useRef, useState } from "react";
import {
  saveAnswer,
  type RetrieveResponse,
  type SearchResponse,
} from "../lib/api";
import {
  bodySchema,
  defaultsFor,
  executeOperation,
  readEvents,
  type Values,
} from "../lib/interface";
import { useInterface } from "../components/InterfaceContext";
import SchemaFields from "../components/SchemaFields";
import EvidenceResults from "../components/EvidenceResults";
import Markdown from "../components/Markdown";
import Icon from "../components/Icon";
import FieldHelp from "../components/FieldHelp";
import { evidenceSnapshot } from "../lib/evidence";

type Mode = "search" | "retrieve" | "answer";
export default function ResearchView({
  mode,
  onView,
  onCopyChunk,
  initialSourceIds,
}: {
  mode: Mode;
  onView: (id: string) => void;
  onCopyChunk: (text: string) => Promise<void>;
  initialSourceIds?: string[];
}) {
  const contract = useInterface();
  const path = mode === "answer" ? "/api/answer/stream" : `/api/${mode}`;
  const operation = contract?.schema.paths[path]?.post;
  const schema = operation ? bodySchema(operation) : {};
  const name =
    mode === "answer" ? "Answer" : mode === "retrieve" ? "Retrieve" : "Search";
  const [values, setValues] = useState<Values>({});
  const [query, setQuery] = useState("");
  const [advanced, setAdvanced] = useState(false);
  const [data, setData] = useState<
    Partial<RetrieveResponse> & Partial<SearchResponse>
  >({});
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");
  const [submitted, setSubmitted] = useState(false);
  const [lastParams, setLastParams] = useState<Values>({});
  const abort = useRef<AbortController | null>(null);
  useEffect(() => {
    if (contract && operation)
      setValues({
        ...defaultsFor(bodySchema(operation), contract),
        ...(initialSourceIds?.length ? { source_ids: initialSourceIds } : {}),
      });
  }, [contract, operation, initialSourceIds]);
  useEffect(() => () => abort.current?.abort(), []);
  useEffect(() => {
    if (initialSourceIds?.length) {
      abort.current?.abort();
      setBusy(false);
      setData({});
      setAnswer("");
      setSubmitted(false);
    }
  }, [initialSourceIds]);
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!query.trim() || !operation || busy) return;
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    const body = { ...values, query: query.trim() };
    setLastParams(body);
    setBusy(true);
    setError("");
    setFeedback("");
    setData({});
    setAnswer("");
    setSubmitted(true);
    try {
      const response = await executeOperation(
        path,
        "post",
        operation,
        {},
        body,
        controller.signal,
      );
      if (mode === "answer")
        await readEvents(response, ({ event, data: payload }) => {
          const p = payload as Record<string, unknown>;
          if (event === "answer_delta")
            setAnswer((prev) => prev + String(p.delta || ""));
          else if (event === "results") setData(p as RetrieveResponse);
          else if (event === "error")
            throw new Error(
              String(p.message || p.error || "Answer generation failed"),
            );
        });
      else setData(await response.json());
    } catch (e) {
      if (!controller.signal.aborted)
        setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      if (abort.current === controller) setBusy(false);
    }
  }
  async function copyResults() {
    try {
      await onCopyChunk(
        JSON.stringify(mode === "search" ? data.results : data, null, 2),
      );
      setFeedback("Results copied");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to copy results");
    }
  }
  async function save() {
    try {
      const evidence = evidenceSnapshot(data);
      await saveAnswer(
        String(lastParams.query),
        answer,
        String(lastParams.model),
        lastParams,
        evidence,
      );
      setFeedback("Answer saved to Library");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to save answer");
    }
  }
  const hasResults = Boolean(
    data.results?.chunks?.length ||
    data.results?.insights?.length ||
    data.retrieval_results?.length ||
    data.insights?.length,
  );
  return (
    <div className="content research-view">
      <form
        className="query-panel"
        aria-label={`${name} form`}
        onSubmit={submit}
      >
        <div className="query-label-row">
          <label className="query-panel__label" htmlFor={`query-${mode}`}>
            Semantic query
          </label>
          <FieldHelp text="Query text used to search, retrieve evidence, or generate an answer. Required; there is no default query." />
        </div>
        <div className="query-panel__controls">
          <Icon name="search" />
          <input
            id={`query-${mode}`}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            required
            placeholder={
              mode === "answer"
                ? "Ask a question about your sources"
                : "Search your sources and follow the evidence"
            }
          />
          <div className="query-panel__actions">
            <button
              className="ghost-button"
              type="button"
              disabled={busy}
              onClick={() => {
                setQuery("");
                setData({});
                setAnswer("");
                setSubmitted(false);
                setError("");
              }}
            >
              Clear
            </button>
            <button
              className={`primary-button${busy ? " is-busy" : ""}`}
              type="submit"
              disabled={busy || !contract}
            >
              {busy ? "Working…" : name}
            </button>
          </div>
        </div>
        <div className="query-panel__footer">
          <span>
            <Icon name="library" />
            {Array.isArray(values.source_ids) && values.source_ids.length
              ? `${values.source_ids.length} selected sources`
              : "All sources"}
          </span>
          <button
            className="ghost-button"
            type="button"
            aria-expanded={advanced}
            aria-controls={`options-${mode}`}
            onClick={() => setAdvanced(!advanced)}
          >
            <Icon name="tools" />
            Advanced options
          </button>
        </div>
        {!contract ? (
          <p className="panel-state">Loading options and server defaults…</p>
        ) : null}
        {advanced && contract ? (
          <div className="query-options" id={`options-${mode}`}>
            <SchemaFields
              schema={schema}
              contract={contract}
              value={values}
              onChange={setValues}
              omit={["query"]}
              prefix={`${name}Request`}
            />
          </div>
        ) : null}
      </form>
      <section className="results-panel" aria-busy={busy}>
        <div className="results-panel__header">
          <h2>{mode === "answer" ? "Answer & evidence" : "Top results"}</h2>
          <div className="results-header-actions">
            {busy ? (
              <button
                className="secondary-button"
                onClick={() => {
                  abort.current?.abort();
                  setBusy(false);
                  setFeedback("Stopped waiting for the response");
                }}
              >
                Stop
              </button>
            ) : null}
            {hasResults ? (
              <button
                className="icon-button"
                onClick={copyResults}
                aria-label="Copy results"
              >
                <Icon name="copy" />
              </button>
            ) : null}
          </div>
        </div>
        {error ? (
          <p className="panel-state panel-state--error" role="alert">
            {error}
          </p>
        ) : null}
        {feedback ? (
          <p className="feedback-message" role="status">
            <Icon name="check" />
            {feedback}
          </p>
        ) : null}
        {busy && !answer ? (
          <div
            className="loading-evidence"
            role="status"
            aria-label="Retrieving evidence"
          >
            <span />
            <span />
            <span />
          </div>
        ) : null}
        {answer ? (
          <section className="answer-output">
            <Markdown>{answer}</Markdown>
            <button className="secondary-button" disabled={busy} onClick={save}>
              <Icon name="library" />
              Save answer
            </button>
          </section>
        ) : null}
        {!busy && !hasResults && !answer && !error ? (
          <div className="empty-state">
            <Icon name={mode} />
            <h3>
              {submitted ? "No matching evidence" : "Start with a question"}
            </h3>
            <p>
              {submitted
                ? "Try broader terms or adjust the source scope and thresholds."
                : "Search returns chunks and insights. Retrieve follows their connections. Answer writes a response from the evidence."}
            </p>
          </div>
        ) : null}
        <EvidenceResults data={data} onView={onView} onCopy={onCopyChunk} />
        {Object.keys(data).some(
          (k) => !["results", "retrieval_results", "insights"].includes(k),
        ) ? (
          <details className="trace-view">
            <summary>Retrieval trace</summary>
            <pre>
              {JSON.stringify(
                Object.fromEntries(
                  Object.entries(data).filter(
                    ([k]) =>
                      !["results", "retrieval_results", "insights"].includes(k),
                  ),
                ),
                null,
                2,
              )}
            </pre>
          </details>
        ) : null}
      </section>
    </div>
  );
}
