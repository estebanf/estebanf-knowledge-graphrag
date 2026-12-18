import { authFetch } from "./api";

export type Value = unknown;
export type Values = Record<string, Value>;
export type Schema = {
  $ref?: string;
  modelName?: string;
  type?: string;
  title?: string;
  description?: string;
  default?: unknown;
  enum?: unknown[];
  enumLabels?: Record<string, string>;
  anyOf?: Schema[];
  allOf?: Schema[];
  properties?: Record<string, Schema>;
  required?: string[];
  items?: Schema;
  additionalProperties?: Schema | boolean;
  format?: string;
  pattern?: string;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  exclusiveMaximum?: number;
  minLength?: number;
  maxLength?: number;
};
export type Parameter = {
  name: string;
  in: "path" | "query" | "header" | "cookie";
  required?: boolean;
  description?: string;
  schema: Schema;
};
export type Operation = {
  summary?: string;
  description?: string;
  operationId?: string;
  tags?: string[];
  parameters?: Parameter[];
  requestBody?: {
    required?: boolean;
    content: Record<string, { schema: Schema }>;
  };
};
export type Contract = {
  schema: {
    paths: Record<string, Record<string, Operation>>;
    components: { schemas: Record<string, Schema> };
  };
  defaults: Record<string, Values>;
  models: { id: string; label: string; default: boolean }[];
};

export function resolveSchema(schema: Schema, contract: Contract): Schema {
  if (schema.$ref)
    return {
      ...resolveSchema(
        contract.schema.components.schemas[schema.$ref.split("/").pop()!] || {},
        contract,
      ),
      modelName: schema.$ref.split("/").pop(),
      ...Object.fromEntries(
        Object.entries(schema).filter(([k]) => k !== "$ref"),
      ),
    };
  if (schema.anyOf)
    return {
      ...resolveSchema(
        schema.anyOf.find((s) => s.type !== "null") || {},
        contract,
      ),
      ...Object.fromEntries(
        Object.entries(schema).filter(([k]) => k !== "anyOf"),
      ),
    };
  if (schema.allOf)
    return Object.assign(
      {},
      ...schema.allOf.map((s) => resolveSchema(s, contract)),
      schema,
    );
  return schema;
}

export function defaultsFor(schema: Schema, contract: Contract): Values {
  const name = schema.$ref?.split("/").pop() || schema.modelName;
  const s = resolveSchema(schema, contract);
  const values: Values = {};
  for (const [key, field] of Object.entries(s.properties || {})) {
    const resolved = resolveSchema(field, contract);
    if (resolved.default != null) values[key] = resolved.default;
    else if (resolved.properties) values[key] = defaultsFor(field, contract);
    else if (resolved.type === "array" && !(s.required || []).includes(key))
      values[key] = [];
  }
  return { ...values, ...(name ? contract.defaults[name] : {}) };
}

export function titleCase(name: string): string {
  const labels: Record<string, string> = {
    rrf_k: "RRF constant",
    q: "Search text",
    n: "Worker count",
    all: "Include stopped workers",
    source_ids: "Source IDs",
    source_id: "Source ID",
    min_score: "Minimum score",
    limit: "Results per page",
    max_chars: "Maximum content characters",
    expected_metadata: "Previously loaded metadata",
  };
  return (
    labels[name] ||
    name.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase())
  );
}

export async function responseError(response: Response): Promise<Error> {
  const payload = await response.json().catch(() => null);
  const detail = payload?.detail;
  return new Error(
    typeof detail === "string"
      ? detail
      : Array.isArray(detail)
        ? detail
            .map(
              (e: { loc?: string[]; msg: string }) =>
                `${e.loc?.slice(1).join(" / ")}: ${e.msg}`,
            )
            .join("; ")
        : `Request failed (${response.status})`,
  );
}

export async function loadContract(): Promise<Contract> {
  const response = await authFetch("/api/interface");
  if (!response.ok) throw await responseError(response);
  const payload = await response.json();
  if (
    !payload.schema?.paths ||
    !payload.schema?.components?.schemas ||
    !payload.defaults ||
    !Array.isArray(payload.models)
  ) {
    throw new Error("The server returned an invalid interface configuration.");
  }
  return payload;
}

export function bodySchema(operation: Operation): Schema {
  return (
    Object.values(operation.requestBody?.content || {})[0]?.schema || {
      type: "object",
      properties: {},
    }
  );
}

export function parameterSchema(operation: Operation): Schema {
  return {
    type: "object",
    properties: Object.fromEntries(
      (operation.parameters || []).map((p) => [
        p.name,
        { ...p.schema, description: p.description || p.schema.description },
      ]),
    ),
    required: (operation.parameters || [])
      .filter((p) => p.required)
      .map((p) => p.name),
  };
}

export function operationList(contract: Contract) {
  return Object.entries(contract.schema.paths).flatMap(([path, methods]) =>
    Object.entries(methods)
      .filter(([method]) =>
        ["get", "post", "patch", "delete", "put"].includes(method),
      )
      .filter(() => path.startsWith("/api/") && path !== "/api/interface")
      .map(([method, operation]) => ({
        path,
        method,
        operation,
        key: `${method} ${path}`,
      })),
  );
}

export async function executeOperation(
  path: string,
  method: string,
  operation: Operation,
  params: Values,
  body: Values,
  signal?: AbortSignal,
): Promise<Response> {
  const query = new URLSearchParams();
  const headers: Record<string, string> = {};
  for (const p of operation.parameters || []) {
    const value = params[p.name];
    if (value == null || value === "") continue;
    if (p.in === "path")
      path = path.replace(`{${p.name}}`, encodeURIComponent(String(value)));
    else if (p.in === "header") headers[p.name] = String(value);
    else if (p.in === "query")
      (Array.isArray(value) ? value : [value]).forEach((v) =>
        query.append(p.name, String(v)),
      );
  }
  if (/\{[^}]+\}/.test(path))
    throw new Error("Fill in all required identifiers.");
  const multipart = Boolean(
    operation.requestBody?.content["multipart/form-data"],
  );
  const form = new FormData();
  if (multipart)
    for (const [key, value] of Object.entries(body)) {
      if (value == null || value === "") continue;
      form.append(
        key,
        value instanceof File
          ? value
          : typeof value === "object"
            ? JSON.stringify(value)
            : String(value),
      );
    }
  const hasBody = method !== "get" && Boolean(operation.requestBody);
  const response = await authFetch(`${path}${query.size ? `?${query}` : ""}`, {
    method: method.toUpperCase(),
    signal,
    headers,
    ...(hasBody
      ? {
          body: multipart ? form : JSON.stringify(body),
          headers: multipart
            ? headers
            : { ...headers, "Content-Type": "application/json" },
        }
      : {}),
  });
  if (!response.ok) throw await responseError(response);
  return response;
}

export type StreamEvent = { event: string; data: unknown };
export async function readEvents(
  response: Response,
  receive: (event: StreamEvent) => void,
): Promise<void> {
  if (!response.body)
    throw new Error("The server did not return a response stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  function consume(block: string) {
    const lines = block.split(/\r?\n/);
    const event =
      lines
        .find((l) => l.startsWith("event:"))
        ?.slice(6)
        .trim() || "message";
    const raw = lines
      .filter((l) => l.startsWith("data:"))
      .map((l) => l.slice(5).trimStart())
      .join("\n");
    if (!raw) return;
    let data: unknown;
    try {
      data = JSON.parse(raw);
    } catch {
      data = raw;
    }
    receive({ event, data });
  }
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += done
        ? decoder.decode()
        : decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || "";
      blocks.forEach(consume);
      if (done) {
        if (buffer.trim()) consume(buffer);
        break;
      }
    }
  } finally {
    reader.releaseLock();
  }
}
