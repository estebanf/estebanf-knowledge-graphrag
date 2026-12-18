import { useState } from "react";
import AddToWorkingSetControl from "./AddToWorkingSetControl";
import Markdown from "./Markdown";
import Icon from "./Icon";
import type { SearchResult } from "../lib/api";

type Props = {
  result: SearchResult;
  compact?: boolean;
  onView: (id: string) => void;
  onCopyChunk: (text: string) => Promise<void>;
};
export default function ResultCard({
  result,
  compact = false,
  onView,
  onCopyChunk,
}: Props) {
  const [feedback, setFeedback] = useState("");
  const [expanded, setExpanded] = useState(false);
  async function copy() {
    try {
      await onCopyChunk(result.chunk);
      setFeedback("Chunk copied");
    } catch (e) {
      setFeedback(e instanceof Error ? e.message : "Unable to copy");
    }
  }
  return (
    <article className={`result-card${compact ? " result-card--compact" : ""}`}>
      <div className="result-card__header">
        <div>
          <div className="result-card__meta">
            <Icon name="source" />
            <span>
              {String(result.source_metadata.kind || "Source passage")}
            </span>
            <span>
              {String(
                result.source_metadata.source ||
                  result.source_metadata.author ||
                  "",
              )}
            </span>
          </div>
          {result.source_metadata.title ? (
            <h4 className="result-card__title">
              {String(result.source_metadata.title)}
            </h4>
          ) : null}
          <div className="result-card__chunk-row">
            <div
              className={`result-card__text${!expanded && result.chunk.length > 1000 ? " result-card__excerpt" : ""}`}
            >
              <Markdown>{result.chunk}</Markdown>
            </div>
            <button
              aria-label="Copy chunk"
              className="icon-button"
              onClick={() => void copy()}
            >
              <Icon name={feedback === "Chunk copied" ? "check" : "copy"} />
            </button>
          </div>
        </div>
        <span className="score-chip">Score {result.score.toFixed(3)}</span>
      </div>
      {result.chunk.length > 1000 ? (
        <button
          className="ghost-button"
          aria-expanded={expanded}
          onClick={() => setExpanded(!expanded)}
        >
          {expanded ? "Collapse passage" : "Read full passage"}
        </button>
      ) : null}
      <div className="result-card__actions">
        <button
          className="ghost-button"
          onClick={() => onView(result.source_id)}
        >
          View source
        </button>
        <AddToWorkingSetControl sourceId={result.source_id} />
        <a
          className="ghost-button"
          href={`/api/sources/${result.source_id}/download`}
        >
          <Icon name="download" />
          Download
        </a>
      </div>
      {feedback ? (
        <p className="feedback-message" role="status">
          {feedback}
        </p>
      ) : null}
    </article>
  );
}
