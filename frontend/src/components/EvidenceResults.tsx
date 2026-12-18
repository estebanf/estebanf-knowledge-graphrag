import type {
  RetrieveResponse,
  SearchResponse,
  InsightResult,
  SearchResult,
  RetrieveRelated,
} from "../lib/api";
import InsightCard from "./InsightCard";
import ResultCard from "./ResultCard";

type Props = {
  data: Partial<RetrieveResponse> & Partial<SearchResponse>;
  onView: (id: string) => void;
  onCopy: (text: string) => Promise<void>;
};
export default function EvidenceResults({ data, onView, onCopy }: Props) {
  const insights = data.insights || data.results?.insights || [];
  const chunks = data.retrieval_results || data.results?.chunks || [];
  return (
    <div className="results-stack">
      {insights.length > 0 ? (
        <section className="results-section">
          <h3 className="results-section__heading">
            Insights <span>{insights.length}</span>
          </h3>
          {insights.map((seed) => (
            <div className="retrieve-group" key={seed.insight_id}>
              <InsightCard result={seed} onView={onView} onCopy={onCopy} />
              {"related" in seed &&
              Array.isArray(seed.related) &&
              seed.related.length > 0 ? (
                <details className="evidence-disclosure">
                  <summary>Related insight evidence</summary>
                  {seed.related.map((group, i) => (
                    <details
                      className="related-group"
                      key={i}
                      open={group.type === "first_hop"}
                    >
                      <summary className="related-group__label">
                        {group.type === "first_hop"
                          ? "First hop"
                          : "Second hop"}
                        {group.sub_query ? `: ${group.sub_query}` : ""}
                      </summary>
                      <div className="related-group__stack">
                        {group.insights.map((insight: InsightResult) => (
                          <InsightCard
                            key={insight.insight_id}
                            result={insight}
                            onView={onView}
                            onCopy={onCopy}
                          />
                        ))}
                      </div>
                    </details>
                  ))}
                </details>
              ) : null}
            </div>
          ))}
        </section>
      ) : null}
      {chunks.length > 0 ? (
        <section className="results-section">
          <h3 className="results-section__heading">
            Chunks <span>{chunks.length}</span>
          </h3>
          {chunks.map((seed) => (
            <div className="retrieve-group" key={seed.chunk_id}>
              <ResultCard result={seed} onView={onView} onCopyChunk={onCopy} />
              {"related" in seed &&
              Array.isArray(seed.related) &&
              seed.related.length > 0 ? (
                <details className="evidence-disclosure">
                  <summary>Related chunk evidence</summary>
                  {seed.related.map((group, i) => (
                    <details className="related-group" key={i} open>
                      <summary className="related-group__label">
                        {group.entity}
                      </summary>
                      <div className="related-group__stack">
                        {group.chunks.map((chunk: SearchResult) => (
                          <ResultCard
                            compact
                            key={chunk.chunk_id}
                            result={chunk}
                            onView={onView}
                            onCopyChunk={onCopy}
                          />
                        ))}
                        {group.second_level_related?.map(
                          (
                            second: RetrieveRelated["second_level_related"][number],
                            j: number,
                          ) => (
                            <details className="related-group" key={j}>
                              <summary>
                                {second.entity}{" "}
                                <span className="muted">
                                  {second.relationship.label}
                                </span>
                              </summary>
                              {Object.keys(second.relationship.metadata || {})
                                .length > 0 ? (
                                <details>
                                  <summary>Relationship details</summary>
                                  <pre>
                                    {JSON.stringify(
                                      second.relationship.metadata,
                                      null,
                                      2,
                                    )}
                                  </pre>
                                </details>
                              ) : null}
                              {second.chunks.map((chunk: SearchResult) => (
                                <ResultCard
                                  compact
                                  key={chunk.chunk_id}
                                  result={chunk}
                                  onView={onView}
                                  onCopyChunk={onCopy}
                                />
                              ))}
                            </details>
                          ),
                        )}
                      </div>
                    </details>
                  ))}
                </details>
              ) : null}
            </div>
          ))}
        </section>
      ) : null}
    </div>
  );
}
