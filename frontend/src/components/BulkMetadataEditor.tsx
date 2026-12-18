import { useEffect, useId, useRef, useState } from "react";
import { authFetch } from "../lib/api";
import { responseError } from "../lib/interface";
import Icon from "./Icon";

type Change = {
  id: number;
  key: string;
  action: "set" | "remove";
  type: "text" | "json";
  value: string;
};
export default function BulkMetadataEditor({
  sourceIds,
  onClose,
  onSaved,
}: {
  sourceIds: string[];
  onClose: () => void;
  onSaved: () => void;
}) {
  // Snapshot the explicit selection for the lifetime of this editing session.
  const [ids] = useState(() => [...sourceIds]);
  const [changes, setChanges] = useState<Change[]>([
    { id: 0, key: "", action: "set", type: "text", value: "" },
  ]);
  const [review, setReview] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const fieldsId = useId();
  const [fields, setFields] = useState<string[]>([]);
  const [fieldsError, setFieldsError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    authFetch("/api/sources/metadata-fields", { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw await responseError(response);
        return response.json();
      })
      .then((data) => {
        if (!controller.signal.aborted) setFields(data.fields || []);
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setFieldsError(
            "Field suggestions unavailable. You can still enter a field name.",
          );
      });
    return () => controller.abort();
  }, []);
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    dialog.current?.showModal();
    return () => {
      dialog.current?.close();
      if (previous?.isConnected) previous.focus();
    };
  }, []);
  function update(id: number, patch: Partial<Change>) {
    setChanges((rows) =>
      rows.map((row) => (row.id === id ? { ...row, ...patch } : row)),
    );
    setError("");
  }
  function payload() {
    const metadata: Record<string, unknown> = Object.create(null);
    const remove_keys: string[] = [];
    const keys = new Set<string>();
    for (const row of changes) {
      if (!row.key.trim() || row.key !== row.key.trim())
        throw new Error(
          "Enter a field name without leading or trailing spaces.",
        );
      if (keys.has(row.key)) throw new Error(`Duplicate field: ${row.key}`);
      keys.add(row.key);
      if (row.action === "remove") remove_keys.push(row.key);
      else
        metadata[row.key] =
          row.type === "json" ? JSON.parse(row.value) : row.value;
    }
    if (!keys.size) throw new Error("Add a field to change.");
    return { source_ids: ids, metadata, remove_keys };
  }
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    try {
      const body = payload();
      if (!review) {
        setReview(true);
        return;
      }
      setBusy(true);
      const r = await authFetch("/api/sources/metadata", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!r.ok) throw await responseError(r);
      setSaved(true);
      onSaved();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to update sources");
    } finally {
      setBusy(false);
    }
  }
  return (
    <dialog
      ref={dialog}
      className="bulk-metadata-dialog"
      aria-labelledby={titleId}
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) onClose();
      }}
    >
      <h2 id={titleId}>Edit metadata for {ids.length} sources</h2>
      {saved ? (
        <>
          <p role="status">Metadata updated for {ids.length} sources.</p>
          <button className="primary-button" onClick={onClose}>
            Done
          </button>
        </>
      ) : (
        <form onSubmit={submit}>
          <p>
            Set or remove fields on every selected source. All other metadata
            stays unchanged.
          </p>
          <fieldset disabled={busy} className="metadata-edit-fields">
            <datalist id={fieldsId}>
              {fields.map((field) => (
                <option key={field} value={field} />
              ))}
            </datalist>
            {fieldsError ? (
              <p role="status" className="field-default">
                {fieldsError}
              </p>
            ) : null}
            {review ? (
              <div className="bulk-review">
                <p>Apply these changes to all {ids.length} selected sources?</p>
                <ul>
                  {changes.map((row) => (
                    <li key={row.id}>
                      <strong>{row.key}</strong>:{" "}
                      {row.action === "remove" ? (
                        "Remove field"
                      ) : (
                        <>
                          Set to <code>{row.value || '""'}</code>
                          {row.type === "json" ? " (JSON)" : ""}
                        </>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
            ) : (
              changes.map((row) => (
                <div className="bulk-change" key={row.id}>
                  <label>
                    Field name
                    <input
                      aria-label={`Bulk field ${row.id + 1}`}
                      required
                      maxLength={128}
                      value={row.key}
                      list={fieldsId}
                      onChange={(e) => update(row.id, { key: e.target.value })}
                    />
                  </label>
                  <label>
                    Action
                    <select
                      aria-label={`Bulk action ${row.id + 1}`}
                      value={row.action}
                      onChange={(e) =>
                        update(row.id, {
                          action: e.target.value as Change["action"],
                        })
                      }
                    >
                      <option value="set">Set value</option>
                      <option value="remove">Remove field</option>
                    </select>
                  </label>
                  {row.action === "set" ? (
                    <>
                      <label>
                        Value type
                        <select
                          aria-label={`Bulk type ${row.id + 1}`}
                          value={row.type}
                          onChange={(e) =>
                            update(row.id, {
                              type: e.target.value as Change["type"],
                            })
                          }
                        >
                          <option value="text">Text</option>
                          <option value="json">JSON</option>
                        </select>
                      </label>
                      <label className="bulk-change__value">
                        Value
                        <textarea
                          aria-label={`Bulk value ${row.id + 1}`}
                          value={row.value}
                          rows={2}
                          onChange={(e) =>
                            update(row.id, { value: e.target.value })
                          }
                        />
                      </label>
                    </>
                  ) : null}
                  <button
                    type="button"
                    className="icon-button"
                    aria-label={`Remove change ${row.id + 1}`}
                    onClick={() =>
                      setChanges((rows) => rows.filter((r) => r.id !== row.id))
                    }
                  >
                    <Icon name="trash" />
                  </button>
                </div>
              ))
            )}
            {!review ? (
              <button
                type="button"
                className="ghost-button"
                onClick={() =>
                  setChanges((rows) => [
                    ...rows,
                    {
                      id: Math.max(-1, ...rows.map((r) => r.id)) + 1,
                      key: "",
                      value: "",
                      type: "text",
                      action: "set",
                    },
                  ])
                }
              >
                <Icon name="plus" />
                Add field
              </button>
            ) : null}
            {error ? (
              <p role="alert" className="panel-state--error">
                {error}
              </p>
            ) : null}
            <div className="dialog-actions">
              <button
                type="button"
                className="secondary-button"
                onClick={
                  review
                    ? () => {
                        setReview(false);
                        setError("");
                      }
                    : onClose
                }
              >
                {review ? "Back to editing" : "Cancel"}
              </button>
              <button className="primary-button" type="submit">
                {busy
                  ? "Applying…"
                  : review
                    ? `Apply to ${ids.length} sources`
                    : "Review changes"}
              </button>
            </div>
          </fieldset>
        </form>
      )}
    </dialog>
  );
}
