import { useState } from "react";
import AddToWorkingSetControl from "./AddToWorkingSetControl";
import Markdown from "./Markdown";
import Icon from "./Icon";
import type { InsightResult } from "../lib/api";

type Props = {
  result: InsightResult;
  onView: (id: string) => void;
  onCopy: (text: string) => Promise<void>;
};
export default function InsightCard({ result, onView, onCopy }: Props) {
  const [feedback, setFeedback] = useState("");
  const primary = result.sources?.[0];
  async function copy() {
    try {
      await onCopy(result.insight);
      setFeedback("Insight copied");
    } catch (e) {
      setFeedback(e instanceof Error ? e.message : "Unable to copy");
    }
  }
  return (
    <article className="result-card">
      <div className="result-card__header">
        <div>
          <div className="result-card__meta">
            <Icon name="answer" />
            <span>Insight</span>
            <span>
              {String(
                primary?.source_metadata.source ||
                  primary?.source_metadata.author ||
                  "",
              )}
            </span>
          </div>
          <div className="result-card__chunk-row">
            <div className="result-card__text">
              <Markdown>{result.insight}</Markdown>
            </div>
            <button
              aria-label="Copy insight"
              className="icon-button"
              onClick={() => void copy()}
            >
              <Icon name={feedback === "Insight copied" ? "check" : "copy"} />
            </button>
          </div>
          {result.topics?.length ? (
            <p className="result-card__topics">
              Topics: {result.topics.join(", ")}
            </p>
          ) : null}
        </div>
        <span className="score-chip">Score {result.score.toFixed(3)}</span>
      </div>
      {primary ? (
        <div className="result-card__actions">
          <button
            className="ghost-button"
            onClick={() => onView(primary.source_id)}
          >
            View source
          </button>
          <AddToWorkingSetControl sourceId={primary.source_id} />
        </div>
      ) : null}
      {result.sources && result.sources.length > 1 ? (
        <details>
          <summary>All supporting sources ({result.sources.length})</summary>
          {result.sources.map((s) => (
            <div key={s.source_id}>
              <button
                className="ghost-button"
                onClick={() => onView(s.source_id)}
              >
                <Icon name="source" />
                {String(
                  s.source_metadata.title ||
                    s.source_metadata.source ||
                    s.source_path,
                )}
              </button>
            </div>
          ))}
        </details>
      ) : null}
      {feedback ? (
        <p className="feedback-message" role="status">
          {feedback}
        </p>
      ) : null}
    </article>
  );
}
