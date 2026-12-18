import { useEffect, useRef, useState } from "react";
import {
  bodySchema,
  defaultsFor,
  executeOperation,
  operationList,
  parameterSchema,
  readEvents,
  titleCase,
  type Values,
} from "../lib/interface";
import { useInterface } from "../components/InterfaceContext";
import SchemaFields from "../components/SchemaFields";
import DataView from "../components/DataView";
import ConfirmDialog from "../components/ConfirmDialog";
import Icon from "../components/Icon";
import { useAuth } from "../auth/AuthContext";

export default function ToolsView({
  onView,
  initialGroup = "jobs",
}: {
  onView: (id: string) => void;
  initialGroup?: string;
}) {
  const contract = useInterface();
  const { refresh } = useAuth();
  const ops = contract ? operationList(contract) : [];
  const groups = [...new Set(ops.map((o) => o.operation.tags?.[0] || "other"))];
  const [group, setGroup] = useState(initialGroup);
  const [key, setKey] = useState("");
  const choices = ops.filter(
    (o) => (o.operation.tags?.[0] || "other") === group,
  );
  const selected = choices.find((o) => o.key === key) || choices[0];
  const [params, setParams] = useState<Values>({});
  const [body, setBody] = useState<Values>({});
  const [result, setResult] = useState<unknown>(undefined);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [confirm, setConfirm] = useState(false);
  const [download, setDownload] = useState<{
    url: string;
    name: string;
  } | null>(null);
  const abort = useRef<AbortController | null>(null);
  const downloadUrl = useRef<string | null>(null);
  const selectedKey = selected?.key;
  useEffect(() => {
    abort.current?.abort();
    abort.current = null;
    setBusy(false);
    setResult(undefined);
    setError("");
    setConfirm(false);
    if (downloadUrl.current) URL.revokeObjectURL(downloadUrl.current);
    downloadUrl.current = null;
    setDownload(null);
    if (selected && contract) {
      setParams(defaultsFor(parameterSchema(selected.operation), contract));
      setBody(defaultsFor(bodySchema(selected.operation), contract));
    }
  }, [selectedKey, contract]);
  useEffect(
    () => () => {
      abort.current?.abort();
      if (downloadUrl.current) URL.revokeObjectURL(downloadUrl.current);
    },
    [],
  );
  async function run() {
    if (!selected) return;
    const controller = new AbortController();
    abort.current = controller;
    setBusy(true);
    setError("");
    setResult(undefined);
    if (downloadUrl.current) URL.revokeObjectURL(downloadUrl.current);
    downloadUrl.current = null;
    setDownload(null);
    setConfirm(false);
    try {
      const response = await executeOperation(
        selected.path,
        selected.method,
        selected.operation,
        params,
        body,
        controller.signal,
      );
      if (controller.signal.aborted || abort.current !== controller) return;
      const type = response.headers.get("content-type") || "";
      if (type.includes("event-stream")) {
        setResult([]);
        await readEvents(response, (event) => {
          if (controller.signal.aborted || abort.current !== controller) return;
          setResult((prev: unknown) =>
            [...(Array.isArray(prev) ? prev : []), event].slice(-500),
          );
        });
      } else if (type.includes("json")) {
        const payload = await response.json();
        if (!controller.signal.aborted && abort.current === controller)
          setResult(payload);
      } else if (
        type.startsWith("text/") &&
        !response.headers.get("content-disposition")
      ) {
        const text = await response.text();
        if (!controller.signal.aborted && abort.current === controller)
          setResult(text);
      } else {
        const blob = await response.blob();
        if (controller.signal.aborted || abort.current !== controller) return;
        if (downloadUrl.current) URL.revokeObjectURL(downloadUrl.current);
        downloadUrl.current = URL.createObjectURL(blob);
        setDownload({
          url: downloadUrl.current,
          name:
            response.headers
              .get("content-disposition")
              ?.match(/filename="?([^";]+)"?/)?.[1] || "source",
        });
      }
      if (
        selected.path.startsWith("/api/auth/") &&
        selected.method !== "get" &&
        !controller.signal.aborted
      )
        await refresh();
    } catch (e) {
      if (!controller.signal.aborted)
        setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      if (abort.current === controller) setBusy(false);
    }
  }
  function submit(e: React.FormEvent) {
    e.preventDefault();
    if (
      selected?.method === "delete" ||
      selected?.path.endsWith("/stop-all") ||
      selected?.path.endsWith("/baseline")
    )
      setConfirm(true);
    else void run();
  }
  if (!contract || !selected)
    return (
      <div className="content">
        <p className="panel-state">Loading available operations…</p>
      </div>
    );
  return (
    <div className="content tools-view">
      <div className="operation-picker">
        <label>
          Area
          <select
            value={group}
            onChange={(e) => {
              setGroup(e.target.value);
              setKey("");
            }}
          >
            {groups.map((g) => (
              <option value={g} key={g}>
                {titleCase(g)}
              </option>
            ))}
          </select>
        </label>
        <label>
          Action
          <select value={selected.key} onChange={(e) => setKey(e.target.value)}>
            {choices.map((o) => (
              <option key={o.key} value={o.key}>
                {o.operation.summary || o.key}
              </option>
            ))}
          </select>
        </label>
      </div>
      <form className="query-panel operation-form" onSubmit={submit}>
        <div className="operation-heading">
          <h2>{selected.operation.summary}</h2>
          <span className="muted">{selected.method.toUpperCase()}</span>
        </div>
        {selected.operation.description ? (
          <details className="operation-description">
            <summary>About this action</summary>
            <p>{selected.operation.description}</p>
          </details>
        ) : null}
        {selected.operation.parameters?.length ? (
          <SchemaFields
            contract={contract}
            schema={parameterSchema(selected.operation)}
            value={params}
            onChange={setParams}
            prefix="parameters"
          />
        ) : null}
        {selected.operation.requestBody ? (
          <SchemaFields
            contract={contract}
            schema={bodySchema(selected.operation)}
            value={body}
            onChange={setBody}
            prefix={
              bodySchema(selected.operation).$ref?.split("/").pop() || "body"
            }
          />
        ) : null}
        <div className="operation-actions">
          <button
            className={`primary-button${busy ? " is-busy" : ""}`}
            type="submit"
            disabled={busy}
          >
            {busy
              ? "Running…"
              : selected.method === "get"
                ? "Load"
                : selected.method === "delete"
                  ? "Review deletion"
                  : "Run action"}
          </button>
          {busy ? (
            <button
              className="secondary-button"
              type="button"
              onClick={() => {
                abort.current?.abort();
                setBusy(false);
              }}
            >
              Stop waiting
            </button>
          ) : null}
        </div>
        <p className="field-default">
          Stopping a connection does not cancel work already submitted to the
          server.
        </p>
      </form>
      {error ? (
        <p role="alert" className="panel-state panel-state--error">
          {error}
        </p>
      ) : null}
      {download ? (
        <a
          className="secondary-button"
          download={download.name}
          href={download.url}
        >
          <Icon name="download" />
          Download {download.name}
        </a>
      ) : null}
      {result !== undefined ? (
        <section className="results-panel" aria-live="polite">
          <div className="results-panel__header">
            <h2>Result</h2>
          </div>
          <DataView value={result} onView={onView} />
          <details className="trace-view">
            <summary>View JSON</summary>
            <pre>{JSON.stringify(result, null, 2)}</pre>
          </details>
        </section>
      ) : null}
      {confirm ? (
        <ConfirmDialog
          title={
            selected.method === "delete"
              ? "Delete this item?"
              : "Apply this operation?"
          }
          onCancel={() => setConfirm(false)}
          onConfirm={() => run()}
        >
          <p>
            {selected.method === "delete"
              ? "This action may permanently remove data. Review the selected identifiers before confirming."
              : "This will change the running service or replace its saved baseline."}
          </p>
          <DataView value={params} />
        </ConfirmDialog>
      ) : null}
    </div>
  );
}
