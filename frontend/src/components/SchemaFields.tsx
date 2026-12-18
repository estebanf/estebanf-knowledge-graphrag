import { useEffect, useId, useRef, useState } from "react";
import {
  defaultsFor,
  resolveSchema,
  titleCase,
  type Contract,
  type Schema,
  type Values,
} from "../lib/interface";
import FieldHelp from "./FieldHelp";
import Icon from "./Icon";
import { authFetch } from "../lib/api";
import MetadataValueInput from "./MetadataValueInput";

const descriptions: Record<string, string> = {
  n: "Number of supervised workers to launch (1–32). Each worker polls pending ingestion jobs.",
  all: "Include stopped and crashed workers in addition to active workers.",
  username: "Account username used to sign in to the web application.",
  password:
    "Password for the selected account, used to establish a session. There is no default.",
  file: "Markdown or plain-text file to ingest (.md, .markdown, or .txt). Prepare binary documents with the CLI before uploading.",
  metadata:
    "Source metadata as a JSON object. Supplied values override extracted metadata during ingestion.",
  working_set_id:
    "Identifier of the saved working set whose sources define this operation's scope.",
  run_id: "Identifier of the community run to load or inspect.",
  worker_id: "Identifier of the supervised worker to stop or read logs from.",
  job_id: "Identifier of the ingestion job to inspect, retry, or cancel.",
  source_id: "Source identifier used to read, update, or delete this source.",
  ws_id: "Identifier of the saved working set to read, update, or delete.",
  answer_id: "Identifier of the saved answer to read or delete.",
  report_id: "Identifier of the theme report to read or regenerate.",

  limit:
    "Maximum items returned on this page. For search, this limit applies separately to chunks and insights.",
  offset: "Number of matching items to skip before this page.",
  q: "Search source metadata, name and filename. Use key:value to search one metadata key.",
  hard: "Permanently delete the source and its stored artifacts. Leave off to mark it deleted without removing its artifacts.",
  follow:
    "Keep the log stream open and receive new lines as workers write them. Use Stop to disconnect.",
  days: "Look back this many days when computing completed-job stage statistics. Allowed range: 1–365.",
  status:
    "Only jobs matching this status. failed and processing include their stage-specific variants.",
  from_stage:
    "Pipeline stage to retry from. Leave empty to let the server choose the retry stage.",
  rrf_k:
    "Reciprocal Rank Fusion constant. Higher values flatten differences between rank positions when combining ranked result lists.",
  scope_mode:
    "Choose explicit source IDs, a search query, retrieval criteria, or a saved working set to define the source scope.",
  name: "Display name for this item.",
  content: "Markdown or plain text to ingest as a source.",
  original_md5:
    "Hash of the original binary for prepared submissions. Omit for ordinary text; the server computes the hash.",
  file_name:
    "Original filename to retain as provenance for a prepared document.",
  file_type:
    "Original file type to retain as provenance for a prepared document.",
};

function valueType(value: unknown): string {
  return typeof value === "string" || value == null ? "text" : "json";
}

/** Free metadata is edited as typed rows; JSON preserves nested or numeric values. */
export function ObjectRows({
  value,
  onChange,
  label = "Metadata",
}: {
  value: Values;
  onChange: (value: Values) => void;
  label?: string;
}) {
  const entries = Object.entries(value);
  const filters = label === "Filters";
  const [fields, setFields] = useState<string[]>([]);
  const [fieldsError, setFieldsError] = useState("");
  useEffect(() => {
    if (!filters) return;
    const controller = new AbortController();
    const load = () =>
      authFetch("/api/sources/metadata-fields", { signal: controller.signal })
        .then(async (r) => {
          if (!r.ok) throw new Error();
          return r.json();
        })
        .then((data) => {
          if (!controller.signal.aborted) {
            setFields(data.fields || []);
            setFieldsError("");
          }
        })
        .catch(() => {
          if (!controller.signal.aborted)
            setFieldsError("Unable to load metadata fields.");
        });
    void load();
    window.addEventListener("source-metadata-updated", load);
    return () => {
      controller.abort();
      window.removeEventListener("source-metadata-updated", load);
    };
  }, [filters]);
  function rename(index: number, next: string) {
    const pairs = [...entries];
    pairs[index] = [next, pairs[index][1]];
    onChange(Object.fromEntries(pairs));
  }
  return (
    <div className="object-rows">
      {fieldsError ? <p role="alert">{fieldsError}</p> : null}
      {entries.map(([key, val], index) => (
        <div className="object-row" key={index}>
          <label>
            Field name
            {filters ? (
              <select
                aria-label={`${label} field ${index + 1}`}
                required
                value={key}
                onChange={(e) => rename(index, e.target.value)}
              >
                <option value="">Choose a metadata field…</option>
                {[
                  ...new Set([
                    ...fields,
                    "date_from",
                    "date_to",
                    ...(key ? [key] : []),
                  ]),
                ]
                  .sort()
                  .map((field) => (
                    <option
                      key={field}
                      value={field}
                      disabled={field !== key && field in value}
                    >
                      {field}
                    </option>
                  ))}
              </select>
            ) : (
              <input
                aria-label={`${label} field ${index + 1}`}
                value={key}
                required
                onChange={(e) => {
                  const pairs = [...entries];
                  if (
                    pairs.some(
                      ([other], i) => i !== index && other === e.target.value,
                    )
                  ) {
                    e.target.setCustomValidity(
                      "A field with this name already exists.",
                    );
                    e.target.reportValidity();
                    return;
                  }
                  e.target.setCustomValidity("");
                  pairs[index] = [e.target.value, val];
                  onChange(Object.fromEntries(pairs));
                }}
              />
            )}
          </label>
          <label>
            Value type
            <select
              aria-label={`${label} type ${index + 1}`}
              value={filters && Array.isArray(val) ? "list" : valueType(val)}
              onChange={(e) =>
                onChange({
                  ...value,
                  [key]:
                    e.target.value === "json" || e.target.value === "list"
                      ? filters
                        ? [""]
                        : []
                      : typeof val === "string"
                        ? val
                        : JSON.stringify(val),
                })
              }
            >
              <option value="text">{filters ? "Exact match" : "Text"}</option>
              {filters ? (
                <option value="list">Any of these values</option>
              ) : (
                <option value="json">JSON value</option>
              )}
            </select>
          </label>
          <div className="object-value">
            <span>Value</span>
            {filters && Array.isArray(val) ? (
              <span className="filter-values">
                {val.map((item, i) => (
                  <span className="filter-value" key={i}>
                    <MetadataValueInput
                      field={key}
                      label={`${label} value ${index + 1}.${i + 1}`}
                      value={String(item)}
                      required
                      onChange={(next) =>
                        onChange({
                          ...value,
                          [key]: val.map((v, j) => (i === j ? next : v)),
                        })
                      }
                    />
                    <button
                      type="button"
                      className="icon-button"
                      aria-label={`Remove value ${i + 1}`}
                      onClick={() =>
                        onChange({
                          ...value,
                          [key]: val.filter((_, j) => j !== i),
                        })
                      }
                    >
                      <Icon name="trash" />
                    </button>
                  </span>
                ))}
                <button
                  type="button"
                  className="ghost-button"
                  onClick={() => onChange({ ...value, [key]: [...val, ""] })}
                >
                  Add value
                </button>
              </span>
            ) : filters ? (
              <MetadataValueInput
                field={key}
                label={`${label} value ${index + 1}`}
                value={String(val ?? "")}
                onChange={(next) => onChange({ ...value, [key]: next })}
              />
            ) : valueType(val) === "text" ? (
              <input
                aria-label={`${label} value ${index + 1}`}
                value={String(val ?? "")}
                onChange={(e) => onChange({ ...value, [key]: e.target.value })}
              />
            ) : (
              <JsonValue
                value={val}
                onChange={(v) => onChange({ ...value, [key]: v })}
                label={`${label} value ${index + 1}`}
              />
            )}
          </div>
          <button
            type="button"
            className="icon-button"
            aria-label={`Remove ${key || "field"}`}
            onClick={() =>
              onChange(
                Object.fromEntries(entries.filter((_, i) => i !== index)),
              )
            }
          >
            <Icon name="trash" />
          </button>
        </div>
      ))}
      <button
        className="ghost-button"
        type="button"
        onClick={() => {
          let key = filters ? "" : "new_field";
          if (filters && key in value) return;
          while (key in value) key += "_";
          onChange({ ...value, [key]: "" });
        }}
      >
        <Icon name="plus" />
        Add field
      </button>
    </div>
  );
}

function JsonValue({
  value,
  onChange,
  label,
}: {
  value: unknown;
  onChange: (v: unknown) => void;
  label: string;
}) {
  // An uncontrolled editing buffer allows temporarily incomplete JSON without
  // corrupting the last valid value. Native validity blocks form submission.
  return (
    <textarea
      aria-label={label}
      defaultValue={JSON.stringify(value, null, 2)}
      onChange={(e) => {
        try {
          const v = JSON.parse(e.target.value);
          e.target.setCustomValidity("");
          onChange(v);
        } catch {
          e.target.setCustomValidity("Enter valid JSON.");
        }
      }}
      rows={3}
    />
  );
}

function ArrayInput({
  id,
  label,
  value,
  required,
  onChange,
}: {
  id: string;
  label?: string;
  value: unknown;
  required: boolean;
  onChange: (value: string[]) => void;
}) {
  const [raw, setRaw] = useState(Array.isArray(value) ? value.join("\n") : "");
  const last = useRef(value);
  useEffect(() => {
    if (last.current !== value) {
      setRaw(Array.isArray(value) ? value.join("\n") : "");
      last.current = value;
    }
  }, [value]);
  return (
    <textarea
      id={id}
      aria-label={label}
      rows={2}
      required={required}
      placeholder="One value per line"
      value={raw}
      onChange={(e) => {
        setRaw(e.target.value);
        const next = e.target.value
          .split("\n")
          .map((x) => x.trim())
          .filter(Boolean);
        last.current = next;
        onChange(next);
      }}
    />
  );
}

export default function SchemaFields({
  schema,
  contract,
  value,
  onChange,
  prefix = "options",
  omit = [],
}: {
  schema: Schema;
  contract: Contract;
  value: Values;
  onChange: (value: Values) => void;
  prefix?: string;
  omit?: string[];
}) {
  const id = useId();
  const resolved = resolveSchema(schema, contract);
  const defaults = defaultsFor(schema, contract);
  return (
    <div className="schema-fields">
      {Object.entries(resolved.properties || {})
        .filter(([key]) => !omit.includes(key))
        .map(([key, field]) => {
          const s = resolveSchema(field, contract);
          const v = value[key];
          const required = resolved.required?.includes(key) || false;
          const fieldId = `${id}-${prefix}-${key}`;
          const label =
            key === "limit" && prefix.startsWith("Search")
              ? "Results per type"
              : titleCase(key);
          const help =
            key === "rrf_k"
              ? descriptions.rrf_k
              : s.description ||
                descriptions[key] ||
                (key.endsWith("_id")
                  ? `Identifier of the ${key.replace(/_id$/, "").replace(/_/g, " ")} to use.`
                  : `Value of ${label.toLowerCase()} sent with this operation.`);
          const def = defaults[key];
          const displayDefault =
            def == null
              ? required
                ? "Required"
                : "Default: omitted"
              : `Default: ${typeof def === "object" ? JSON.stringify(def) : String(def)}`;
          const set = (next: unknown) => {
            const values = { ...value };
            if (next === undefined || next === "") delete values[key];
            else values[key] = next;
            onChange(values);
          };
          if (s.properties)
            return (
              <fieldset className="schema-group" key={key}>
                <legend>
                  {label} <FieldHelp text={help} />
                </legend>
                <SchemaFields
                  schema={field}
                  contract={contract}
                  value={(v || {}) as Values}
                  onChange={set}
                  prefix={`${prefix}-${key}`}
                />
              </fieldset>
            );
          if (s.type === "object" || s.additionalProperties)
            return (
              <fieldset className="schema-group" key={key}>
                <legend>
                  {label} <FieldHelp text={help} />
                </legend>
                <ObjectRows
                  value={(v || {}) as Values}
                  onChange={set}
                  label={label}
                />
                <span className="field-default">{displayDefault}</span>
              </fieldset>
            );
          if (
            s.type === "array" &&
            resolveSchema(s.items || {}, contract).type === "object"
          ) {
            const items = (v || []) as Values[];
            return (
              <fieldset className="schema-group" key={key}>
                <legend>
                  {label} <FieldHelp text={help} />
                </legend>
                {items.map((item, i) => (
                  <div className="array-item" key={i}>
                    <SchemaFields
                      schema={s.items!}
                      contract={contract}
                      value={item}
                      onChange={(next) =>
                        set(items.map((x, j) => (j === i ? next : x)))
                      }
                      prefix={`${prefix}-${key}-${i}`}
                    />
                    <button
                      type="button"
                      className="ghost-button"
                      onClick={() => set(items.filter((_, j) => j !== i))}
                    >
                      Remove item
                    </button>
                  </div>
                ))}
                <button
                  type="button"
                  className="ghost-button"
                  onClick={() => set([...items, {}])}
                >
                  <Icon name="plus" />
                  Add item
                </button>
                <span className="field-default">{displayDefault}</span>
              </fieldset>
            );
          }
          const numeric = s.type === "integer" || s.type === "number";
          const enumValues =
            s.enum ||
            (key === "scope_mode"
              ? ["ids", "search", "retrieve", "working_set"]
              : null);
          return (
            <div
              className={`schema-field${key === "content" || key === "answer" ? " schema-field--wide" : ""}`}
              key={key}
            >
              <div className="schema-field__label">
                <label htmlFor={fieldId}>
                  {label}
                  {required ? <span aria-label="required"> *</span> : null}
                </label>
                <FieldHelp text={help} />
              </div>
              {s.format === "binary" ? (
                <input
                  id={fieldId}
                  type="file"
                  required={required}
                  onChange={(e) => set(e.target.files?.[0])}
                />
              ) : s.type === "boolean" ? (
                <label className="switch">
                  <input
                    id={fieldId}
                    type="checkbox"
                    checked={Boolean(v ?? def ?? false)}
                    onChange={(e) => set(e.target.checked)}
                  />
                  <span>{(v ?? def) ? "On" : "Off"}</span>
                </label>
              ) : key === "model" &&
                contract.models.length &&
                prefix.startsWith("Answer") ? (
                <select
                  id={fieldId}
                  value={String(v || "")}
                  required={required}
                  onChange={(e) => set(e.target.value)}
                >
                  {contract.models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              ) : enumValues ? (
                <select
                  id={fieldId}
                  value={String(v ?? "")}
                  required={required}
                  onChange={(e) => set(e.target.value)}
                >
                  <option value="">Choose…</option>
                  {enumValues.map((x) => (
                    <option key={String(x)} value={String(x)}>
                      {s.enumLabels?.[String(x)] || String(x)}
                    </option>
                  ))}
                </select>
              ) : s.type === "array" ? (
                <ArrayInput
                  id={fieldId}
                  required={required}
                  value={v}
                  onChange={set}
                />
              ) : ["content", "answer", "image_base64"].includes(key) ? (
                <textarea
                  id={fieldId}
                  required={required}
                  rows={6}
                  value={String(v ?? "")}
                  onChange={(e) => set(e.target.value)}
                />
              ) : (
                <input
                  id={fieldId}
                  type={
                    numeric
                      ? "number"
                      : key === "password"
                        ? "password"
                        : key === "date_from" || key === "date_to"
                          ? "date"
                          : "text"
                  }
                  required={required}
                  value={
                    typeof v === "string" || typeof v === "number" ? v : ""
                  }
                  placeholder={def != null ? String(def) : undefined}
                  min={
                    s.minimum ??
                    (s.exclusiveMinimum == null
                      ? undefined
                      : s.exclusiveMinimum +
                        (s.type === "integer" ? 1 : 0.000001))
                  }
                  max={
                    s.maximum ??
                    (s.exclusiveMaximum == null
                      ? undefined
                      : s.exclusiveMaximum - 0.000001)
                  }
                  step={
                    numeric ? (s.type === "integer" ? 1 : "any") : undefined
                  }
                  minLength={s.minLength}
                  maxLength={s.maxLength}
                  pattern={s.pattern}
                  onChange={(e) =>
                    set(
                      numeric
                        ? e.target.value === ""
                          ? undefined
                          : Number(e.target.value)
                        : e.target.value,
                    )
                  }
                />
              )}
              <span className="field-default">
                {displayDefault}
                {s.type === "array" ? " · One value per line" : ""}
              </span>
            </div>
          );
        })}
    </div>
  );
}
