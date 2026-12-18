import { titleCase } from "../lib/interface";

export default function DataView({
  value,
  onView,
  depth = 0,
}: {
  value: unknown;
  onView?: (id: string) => void;
  depth?: number;
}) {
  if (value == null) return <span className="muted">None</span>;
  if (typeof value !== "object")
    return <span className="data-scalar">{String(value)}</span>;
  if (Array.isArray(value))
    return value.length ? (
      <div className="data-list">
        {value.map((item, i) => (
          <div className="data-item" key={i}>
            <DataView value={item} onView={onView} depth={depth + 1} />
          </div>
        ))}
      </div>
    ) : (
      <p className="panel-state">No items</p>
    );
  return (
    <dl className="data-record">
      {Object.entries(value).map(([key, v]) => (
        <div key={key}>
          <dt>{titleCase(key)}</dt>
          <dd>
            {key === "source_id" && typeof v === "string" && onView ? (
              <button className="ghost-button" onClick={() => onView(v)}>
                {v}
              </button>
            ) : v && typeof v === "object" && depth > 0 ? (
              <details>
                <summary>
                  {Array.isArray(v) ? `${v.length} items` : "Details"}
                </summary>
                <DataView value={v} onView={onView} depth={depth + 1} />
              </details>
            ) : (
              <DataView value={v} onView={onView} depth={depth + 1} />
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}
