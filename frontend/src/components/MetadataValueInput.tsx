import { useEffect, useId, useState } from "react";
import { authFetch } from "../lib/api";
import { responseError } from "../lib/interface";

/** Native suggestions retain ordinary text entry and keyboard/mobile support. */
export default function MetadataValueInput({
  field,
  value,
  onChange,
  label,
  required = false,
}: {
  field: string;
  value: string;
  onChange: (value: string) => void;
  label: string;
  required?: boolean;
}) {
  const id = useId();
  const [values, setValues] = useState<string[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    setValues([]);
    setError("");
    if (!field || field === "date_from" || field === "date_to") return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const params = new URLSearchParams({ key: field, q: value });
        const r = await authFetch(`/api/sources/metadata-values?${params}`, {
          signal: controller.signal,
        });
        if (!r.ok) throw await responseError(r);
        const data = await r.json();
        if (!controller.signal.aborted)
          setValues((data.values || []).map((v: { value: string }) => v.value));
      } catch {
        if (!controller.signal.aborted)
          setError("Suggestions unavailable. You can still enter a value.");
      }
    }, 200);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [field, value]);
  return (
    <>
      <input
        aria-label={label}
        value={value}
        required={required}
        list={id}
        type={field === "date_from" || field === "date_to" ? "date" : "text"}
        onChange={(e) => onChange(e.target.value)}
        aria-describedby={error ? `${id}-error` : undefined}
      />
      <datalist id={id}>
        {values.map((v) => (
          <option value={v} key={v} />
        ))}
      </datalist>
      {error ? <small id={`${id}-error`}>{error}</small> : null}
    </>
  );
}
