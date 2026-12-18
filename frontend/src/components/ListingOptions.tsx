import { useEffect, useState } from "react";
import { useInterface } from "./InterfaceContext";
import SchemaFields from "./SchemaFields";
import { parameterSchema, type Values } from "../lib/interface";

/** Draft page controls separately so clearing a number never triggers a request. */
export default function ListingOptions({
  path,
  limit,
  offset,
  onApply,
}: {
  path: string;
  limit: number;
  offset: number;
  onApply: (limit: number, offset: number) => void;
}) {
  const contract = useInterface();
  const [draft, setDraft] = useState<Values>({ limit, offset });
  useEffect(() => setDraft({ limit, offset }), [limit, offset]);
  const operation = contract?.schema.paths[path]?.get;
  if (!contract || !operation) return null;
  return (
    <details className="listing-options">
      <summary>List options</summary>
      <form
        className="query-panel"
        onSubmit={(e) => {
          e.preventDefault();
          onApply(Number(draft.limit ?? 20), Number(draft.offset ?? 0));
        }}
      >
        <SchemaFields
          schema={parameterSchema(operation)}
          contract={contract}
          value={draft}
          onChange={setDraft}
        />
        <button className="secondary-button" type="submit">
          Apply list options
        </button>
      </form>
    </details>
  );
}
