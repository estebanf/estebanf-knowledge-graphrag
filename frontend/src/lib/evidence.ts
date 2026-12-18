import type {
  EvidenceItem,
  RetrieveResponse,
  SearchResult,
  InsightResult,
} from "./api";

/** Preserve the evidence actually supplied to the answer, including expansions. */
export function evidenceSnapshot(
  data: Partial<RetrieveResponse>,
): EvidenceItem[] {
  const items: EvidenceItem[] = [];
  const addChunk = (chunk: SearchResult) =>
    items.push({
      source_id: chunk.source_id,
      source_name: String(chunk.source_metadata.title || chunk.source_path),
      text: chunk.chunk,
    });
  const addInsight = (insight: InsightResult) =>
    insight.sources?.forEach((source) =>
      items.push({
        source_id: source.source_id,
        source_name: String(source.source_metadata.title || source.source_path),
        text: insight.insight,
      }),
    );
  for (const root of data.retrieval_results || []) {
    addChunk(root);
    for (const group of root.related || []) {
      group.chunks.forEach(addChunk);
      group.second_level_related?.forEach((second) =>
        second.chunks.forEach(addChunk),
      );
    }
  }
  for (const root of data.insights || []) {
    addInsight(root);
    root.related?.forEach((group) => group.insights.forEach(addInsight));
  }
  return [
    ...new Map(
      items.map((item) => [`${item.source_id}\u0000${item.text}`, item]),
    ).values(),
  ];
}
