import { useEffect, useState } from "react";
import type { SourceListResponse } from "../lib/api";
import {
  defaultsFor,
  executeOperation,
  parameterSchema,
  type Values,
} from "../lib/interface";
import { sourceDate, sourceTitle } from "../lib/sourceDisplay";
import { useInterface } from "../components/InterfaceContext";
import SchemaFields from "../components/SchemaFields";
import Icon from "../components/Icon";
import BulkMetadataEditor from "../components/BulkMetadataEditor";

export default function SourcesView({
  onView,
  revision,
  onMetadataUpdated,
}: {
  onView: (id: string) => void;
  revision: number;
  onMetadataUpdated: () => void;
}) {
  const contract = useInterface();
  const operation = contract?.schema.paths["/api/sources"]?.get;
  const [params, setParams] = useState<Values>({ limit: 20, offset: 0 });
  const [applied, setApplied] = useState<Values>({ limit: 20, offset: 0 });
  const [advanced, setAdvanced] = useState(false);
  const [data, setData] = useState<SourceListResponse | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const [editing, setEditing] = useState(false);
  const allOnPage = Boolean(
    data?.sources.length &&
    data.sources.every((s) => selected.includes(s.source_id)),
  );
  useEffect(() => {
    if (contract && operation) {
      const d = defaultsFor(parameterSchema(operation), contract);
      setParams(d);
      setApplied(d);
    }
  }, [contract, operation]);
  useEffect(() => {
    if (!operation) return;
    const controller = new AbortController();
    setBusy(true);
    setError("");
    executeOperation(
      "/api/sources",
      "get",
      operation,
      applied,
      {},
      controller.signal,
    )
      .then((r) => r.json())
      .then(setData)
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setBusy(false);
      });
    return () => controller.abort();
  }, [operation, applied, revision]);
  function page(offset: number) {
    const next = { ...applied, offset };
    setParams(next);
    setApplied(next);
  }
  return (
    <div className="content">
      <form
        className="query-panel"
        aria-label="Source filters"
        onSubmit={(e) => {
          e.preventDefault();
          const next = { ...params };
          setParams(next);
          setApplied(next);
        }}
      >
        <label className="query-panel__label" htmlFor="source-search">
          Search source metadata
        </label>
        <div className="query-panel__controls">
          <Icon name="search" />
          <input
            id="source-search"
            placeholder="Title, author, or key:value"
            value={String(params.q || "")}
            onChange={(e) =>
              setParams({ ...params, q: e.target.value, offset: 0 })
            }
          />
          <button className="primary-button" disabled={busy}>
            Search
          </button>
        </div>
        <div className="query-panel__footer">
          <span>{data ? `${data.total} sources` : "Sources"}</span>
          <button
            type="button"
            className="ghost-button"
            aria-expanded={advanced}
            onClick={() => setAdvanced(!advanced)}
          >
            <Icon name="tools" />
            All filters & pagination options
          </button>
        </div>
        {advanced && contract && operation ? (
          <div className="query-options">
            <SchemaFields
              contract={contract}
              schema={parameterSchema(operation)}
              value={params}
              onChange={setParams}
              omit={["q"]}
            />
          </div>
        ) : null}
      </form>
      {error ? (
        <p role="alert" className="panel-state--error">
          {error}
        </p>
      ) : null}
      <section className="results-panel" aria-busy={busy}>
        <div className="results-panel__header">
          <h2>Sources</h2>
          <span>{busy ? "Loading…" : `${data?.total || 0} sources`}</span>
        </div>
        {selected.length ? (
          <div className="selection-bar" aria-label="Selection actions">
            <span>{selected.length} selected</span>
            <button
              className="secondary-button"
              onClick={() => setEditing(true)}
              disabled={selected.length > 500}
            >
              Edit metadata
            </button>
            <button className="ghost-button" onClick={() => setSelected([])}>
              Clear selection
            </button>
            {selected.length > 500 ? (
              <span>Select up to 500 sources per edit.</span>
            ) : null}
          </div>
        ) : null}
        {data?.sources.length ? (
          <label className="source-select-all">
            <input
              type="checkbox"
              checked={allOnPage}
              aria-label="Select all sources on this page"
              disabled={busy}
              onChange={() =>
                setSelected((ids) =>
                  allOnPage
                    ? ids.filter(
                        (id) => !data.sources.some((s) => s.source_id === id),
                      )
                    : [
                        ...new Set([
                          ...ids,
                          ...data.sources.map((s) => s.source_id),
                        ]),
                      ],
                )
              }
            />
            Select page
          </label>
        ) : null}
        {data?.sources.map((source) => (
          <article
            className="source-list__item source-list__item--selectable"
            key={source.source_id}
          >
            <input
              type="checkbox"
              aria-label={`Select ${sourceTitle(source)}`}
              checked={selected.includes(source.source_id)}
              disabled={busy}
              onChange={() =>
                setSelected((ids) =>
                  ids.includes(source.source_id)
                    ? ids.filter((id) => id !== source.source_id)
                    : [...ids, source.source_id],
                )
              }
            />
            <button
              className="source-list__select"
              onClick={() => onView(source.source_id)}
            >
              <span className="source-list__title">
                <Icon name="source" />
                {sourceTitle(source)}
              </span>
              <span className="source-list__meta">
                {String(
                  source.metadata.source ||
                    source.metadata.author ||
                    source.file_name ||
                    "",
                )}{" "}
                / {sourceDate(source)}
              </span>
              <span className="source-list__attributes">
                {source.insight_count} insights
              </span>
            </button>
          </article>
        ))}
        {!busy && !data?.sources.length ? (
          <div className="empty-state">
            <Icon name="source" />
            <h4>No matching sources</h4>
            <p>Adjust the filters or submit a document in Operations.</p>
          </div>
        ) : null}
        <div className="source-paginator">
          <button
            className="secondary-button"
            disabled={busy || !data || data.offset === 0}
            onClick={() =>
              page(Math.max(0, (data?.offset || 0) - (data?.limit || 20)))
            }
          >
            Previous
          </button>
          <span>
            {data
              ? `${data.offset + Math.min(1, data.sources.length)}–${data.offset + data.sources.length} of ${data.total}`
              : ""}
          </span>
          <button
            className="secondary-button"
            disabled={busy || !data || data.offset + data.limit >= data.total}
            onClick={() => page((data?.offset || 0) + (data?.limit || 20))}
          >
            Next
          </button>
        </div>
      </section>
      {editing ? (
        <BulkMetadataEditor
          sourceIds={selected}
          onClose={() => setEditing(false)}
          onSaved={onMetadataUpdated}
        />
      ) : null}
    </div>
  );
}
