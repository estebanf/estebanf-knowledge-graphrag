import { useEffect, useRef, useState } from "react";
import { authFetch, getSource, type SourceDetail } from "../lib/api";
import { responseError } from "../lib/interface";
import Icon from "./Icon";
import FieldHelp from "./FieldHelp";
import { sourceTitle } from "../lib/sourceDisplay";

type Row = { id: number; key: string; value: string; type: "text" | "json" };
export default function MetadataEditor({
  source,
  onSaved,
  onDirty,
}: {
  source: SourceDetail;
  onSaved: (source: SourceDetail) => void;
  onDirty: (dirty: boolean) => void;
}) {
  const rowsFor = (metadata: SourceDetail["metadata"]) =>
    Object.entries({ title: "", ...metadata }).map(([key, value], id) => ({
      id,
      key,
      value: typeof value === "string" ? value : JSON.stringify(value, null, 2),
      type: typeof value === "string" ? ("text" as const) : ("json" as const),
    }));
  const initial = () => rowsFor(source.metadata);
  const [rows, setRows] = useState<Row[]>(initial);
  const [name, setName] = useState(source.name || "");
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);
  const [changed, setChanged] = useState(false);
  useEffect(() => {
    const guard = (event: BeforeUnloadEvent) => {
      if (changed) event.preventDefault();
    };
    window.addEventListener("beforeunload", guard);
    return () => window.removeEventListener("beforeunload", guard);
  }, [changed]);
  function update(next: Row[]) {
    setRows(next);
    setChanged(true);
    onDirty(true);
    setSaved(false);
    setError("");
  }
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    const metadata: Record<string, unknown> = Object.create(null);
    try {
      for (const row of rows) {
        if (row.key === "title" && row.value === "") continue;
        if (!row.key.trim() || row.key !== row.key.trim())
          throw new Error(
            "Field names must be nonempty and have no leading or trailing spaces.",
          );
        if (row.key in metadata) throw new Error(`Duplicate field: ${row.key}`);
        metadata[row.key] =
          row.type === "json" ? JSON.parse(row.value) : row.value;
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Check metadata values");
      return;
    }
    setBusy(true);
    try {
      const response = await authFetch(
        `/api/sources/${source.source_id}/metadata`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            metadata,
            expected_metadata: source.metadata,
            ...(name !== (source.name || "")
              ? { name, expected_name: source.name ?? null }
              : {}),
          }),
        },
      );
      if (!response.ok) throw await responseError(response);
      const updated = await response.json();
      onSaved(updated);
      if (!mounted.current) return;
      onDirty(false);
      setSaved(true);
      setChanged(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to save metadata");
    } finally {
      if (mounted.current) setBusy(false);
    }
  }
  async function reload() {
    if (
      changed &&
      !window.confirm("Discard your edits and load the latest metadata?")
    )
      return;
    setBusy(true);
    try {
      const latest = await getSource(source.source_id);
      onSaved(latest);
      if (!mounted.current) return;
      setRows(rowsFor(latest.metadata));
      setName(latest.name || "");
      onDirty(false);
      setChanged(false);
      setError("");
      setSaved(false);
    } catch (e) {
      if (mounted.current)
        setError(e instanceof Error ? e.message : "Unable to reload metadata");
    } finally {
      if (mounted.current) setBusy(false);
    }
  }
  return (
    <form className="metadata-editor" onSubmit={submit}>
      <fieldset className="metadata-edit-fields" disabled={busy}>
        <p className="metadata-intro">
          Edit source details or add your own fields. Changes apply to filtering
          and future searches.
        </p>
        <label className="source-name-field">
          Source name
          <input
            aria-label="Source name"
            value={name}
            maxLength={500}
            onChange={(e) => {
              setName(e.target.value);
              update(rows);
            }}
          />
          <span className="field-default">
            Stored source name. The title below controls the display heading.
          </span>
        </label>
        {rows.map((row) => (
          <div className="metadata-row" key={row.id}>
            <div className="metadata-row__key">
              <label>
                {row.key === "title" ? "Field name (title)" : "Field name"}
                <input
                  value={row.key}
                  aria-label={`Field name ${row.id + 1}`}
                  required
                  maxLength={128}
                  readOnly={row.key === "title"}
                  onChange={(e) =>
                    update(
                      rows.map((r) =>
                        r.id === row.id ? { ...r, key: e.target.value } : r,
                      ),
                    )
                  }
                />
              </label>
              <button
                type="button"
                className="icon-button"
                aria-label={
                  row.key === "title"
                    ? "Clear title"
                    : `Remove ${row.key || "field"}`
                }
                disabled={busy}
                onClick={() =>
                  update(
                    row.key === "title"
                      ? rows.map((r) =>
                          r.id === row.id
                            ? { ...r, value: "", type: "text" }
                            : r,
                        )
                      : rows.filter((r) => r.id !== row.id),
                  )
                }
              >
                <Icon name="trash" />
              </button>
            </div>
            <div className="metadata-row__value">
              <label>
                {row.key === "title" ? "Title" : "Value"}
                {row.type === "json" ? (
                  <textarea
                    aria-label={`Value for ${row.key}`}
                    placeholder={
                      row.key === "title" ? sourceTitle(source) : undefined
                    }
                    rows={3}
                    value={row.value}
                    onChange={(e) =>
                      update(
                        rows.map((r) =>
                          r.id === row.id ? { ...r, value: e.target.value } : r,
                        ),
                      )
                    }
                  />
                ) : (
                  <input
                    aria-label={`Value for ${row.key}`}
                    placeholder={
                      row.key === "title" ? sourceTitle(source) : undefined
                    }
                    value={row.value}
                    onChange={(e) =>
                      update(
                        rows.map((r) =>
                          r.id === row.id ? { ...r, value: e.target.value } : r,
                        ),
                      )
                    }
                  />
                )}
                {row.key === "title" ? (
                  <span className="field-default">
                    Leave empty to display the source name.
                  </span>
                ) : null}
              </label>
              <label>
                Type
                <select
                  aria-label={`Value type for ${row.key}`}
                  value={row.type}
                  onChange={(e) =>
                    update(
                      rows.map((r) =>
                        r.id === row.id
                          ? { ...r, type: e.target.value as Row["type"] }
                          : r,
                      ),
                    )
                  }
                >
                  <option value="text">Text</option>
                  <option value="json">JSON</option>
                </select>
              </label>
              <FieldHelp text="Text is used for ordinary metadata and filters. JSON preserves arrays, numbers, booleans, and nested values. The date field must be a valid YYYY-MM-DD string." />
            </div>
          </div>
        ))}
        <button
          className="ghost-button"
          type="button"
          disabled={busy}
          onClick={() =>
            update([
              ...rows,
              {
                id: Math.max(-1, ...rows.map((r) => r.id)) + 1,
                key: "",
                value: "",
                type: "text",
              },
            ])
          }
        >
          <Icon name="plus" />
          Add metadata
        </button>
        {error ? (
          <p role="alert" className="panel-state--error">
            {error}
          </p>
        ) : null}
        <div className="metadata-actions">
          <button
            className={`primary-button${busy ? " is-busy" : ""}`}
            disabled={busy}
            type="submit"
          >
            {busy ? (
              "Saving…"
            ) : saved ? (
              <>
                <Icon name="check" />
                Saved
              </>
            ) : (
              "Save changes"
            )}
          </button>
          <button
            type="button"
            className="secondary-button"
            disabled={busy}
            onClick={() => {
              setRows(initial());
              setName(source.name || "");
              setChanged(false);
              onDirty(false);
              setError("");
              setSaved(false);
            }}
          >
            Reset
          </button>
          <button
            type="button"
            className="ghost-button"
            disabled={busy}
            onClick={() => void reload()}
          >
            Reload latest
          </button>
        </div>
        {saved ? (
          <p role="status" className="feedback-message">
            Metadata saved
          </p>
        ) : null}
      </fieldset>
    </form>
  );
}
