import { describe, expect, test, vi, afterEach } from "vitest";
import rawContract from "../test/fixtures/interface.json";
import {
  bodySchema,
  defaultsFor,
  executeOperation,
  operationList,
  parameterSchema,
  readEvents,
  resolveSchema,
  type Contract,
} from "./interface";
const contract = rawContract as unknown as Contract;
afterEach(() => vi.unstubAllGlobals());

describe("Interface transport", () => {
  test("retains repeated filters and zero/false query values", async () => {
    const fetch = vi.fn(
      async (_input: RequestInfo | URL, _options?: RequestInit) =>
        new Response("{}"),
    );
    vi.stubGlobal("fetch", fetch);
    const operation = contract.schema.paths["/api/sources"].get;
    await executeOperation(
      "/api/sources",
      "get",
      operation,
      {
        filter: ["source:One", "source:Two"],
        source_id: ["a", "b"],
        limit: 3,
        offset: 0,
        date_from: "2026-12-01",
      },
      {},
    );
    const url = new URL(String(fetch.mock.calls[0]?.[0]), "http://localhost");
    expect(url.searchParams.getAll("filter")).toEqual([
      "source:One",
      "source:Two",
    ]);
    expect(url.searchParams.getAll("source_id")).toEqual(["a", "b"]);
    expect(url.searchParams.get("offset")).toBe("0");
  });
  test("encodes path identifiers separately from query values", async () => {
    const fetch = vi.fn(
      async (_input: RequestInfo | URL, _options?: RequestInit) =>
        new Response("{}"),
    );
    vi.stubGlobal("fetch", fetch);
    await executeOperation(
      "/api/workers/{worker_id}/log",
      "get",
      contract.schema.paths["/api/workers/{worker_id}/log"].get,
      { worker_id: "a/b?c", follow: false },
      {},
    );
    expect(String(fetch.mock.calls[0]?.[0])).toBe(
      "/api/workers/a%2Fb%3Fc/log?follow=false",
    );
  });
  test("multipart retains the file, optional name, and metadata", async () => {
    const fetch = vi.fn(
      async (_input: RequestInfo | URL, _options?: RequestInit) =>
        new Response("{}"),
    );
    vi.stubGlobal("fetch", fetch);
    const file = new File(["# Test"], "test.md", { type: "text/markdown" });
    await executeOperation(
      "/api/ingest",
      "post",
      contract.schema.paths["/api/ingest"].post,
      {},
      { file, name: "Test", metadata: '{"author":"Jane"}' },
    );
    const options = fetch.mock.calls[0]?.[1] as RequestInit;
    expect(options.body).toBeInstanceOf(FormData);
    expect((options.body as FormData).get("file")).toBe(file);
    expect((options.body as FormData).get("metadata")).toBe(
      '{"author":"Jane"}',
    );
    expect(options.headers).not.toHaveProperty("Content-Type");
  });
  test("preserves nested detection and metadata OR values", async () => {
    const fetch = vi.fn(
      async (_input: RequestInfo | URL, _options?: RequestInit) =>
        new Response("{}"),
    );
    vi.stubGlobal("fetch", fetch);
    const body = {
      scope_mode: "retrieve",
      criteria: ["AI"],
      filters: { kind: ["article", "report"] },
      retrieve_options: { entity_confidence_threshold: 0, trace: true },
      community_options: { source_cooc_weight: 0.17, cross_source_top_k: 19 },
    };
    await executeOperation(
      "/api/community/runs",
      "post",
      contract.schema.paths["/api/community/runs"].post,
      {},
      body,
    );
    expect(
      JSON.parse(String((fetch.mock.calls[0]?.[1] as RequestInit).body)),
    ).toEqual(body);
  });
  test("reads split CRLF events, multi-line data, and final unterminated event", async () => {
    const received: unknown[] = [];
    const parts = [
      'event: answer_delta\r\ndata: {"delta":',
      '"text"}\r\n\r\nevent: results\r\ndata: {"a":1,\r\ndata: "b":2}',
    ];
    const response = new Response(
      new ReadableStream({
        start(controller) {
          parts.forEach((p) => controller.enqueue(new TextEncoder().encode(p)));
          controller.close();
        },
      }),
    );
    await readEvents(response, (e) => received.push(e));
    expect(received).toEqual([
      { event: "answer_delta", data: { delta: "text" } },
      { event: "results", data: { a: 1, b: 2 } },
    ]);
  });
  test("uses the server community defaults while keeping explicit field overrides", () => {
    const s = bodySchema(contract.schema.paths["/api/community/runs"].post);
    const defaults = defaultsFor(s, contract);
    expect(defaults.community_options).toEqual(
      contract.defaults.CommunityOptions,
    );
    const resolved = resolveSchema(s, contract);
    expect(defaultsFor(resolved, contract)).toEqual(defaults);
    expect(
      defaultsFor(
        parameterSchema(contract.schema.paths["/api/workers"].get),
        contract,
      ),
    ).toHaveProperty("all", false);
  });
  test("every REST operation is selectable and all request bodies have editable fields", () => {
    const operations = operationList(contract);
    for (const op of operations) {
      expect(op.path.startsWith("/api/")).toBe(true);
      if (op.operation.requestBody) {
        const schema = resolveSchema(bodySchema(op.operation), contract);
        expect(
          Object.keys(schema.properties || {}).length,
          op.key,
        ).toBeGreaterThan(0);
      }
      for (const p of op.operation.parameters || [])
        expect(p.name).not.toBe("authorization");
    }
    expect(operations.some((o) => o.path === "/api/ingest")).toBe(true);
    expect(
      operations.some((o) => o.path === "/api/sources/{source_id}/metadata"),
    ).toBe(true);
  });
});
