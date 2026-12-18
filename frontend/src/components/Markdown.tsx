import { useRef } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export default function Markdown({ children }: { children: string }) {
  const container = useRef<HTMLDivElement>(null);
  return (
    <div className="markdown" ref={container}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children, ...props }) => (
            <a
              {...props}
              href={href}
              target={href?.startsWith("http") ? "_blank" : undefined}
              rel={href?.startsWith("http") ? "noopener noreferrer" : undefined}
              onClick={(event) => {
                if (!href?.startsWith("#")) return;
                event.preventDefault();
                let slug: string;
                try {
                  slug = decodeURIComponent(href.slice(1));
                } catch {
                  return;
                }
                const heading = Array.from(
                  container.current?.querySelectorAll<HTMLElement>(
                    "h1,h2,h3,h4,h5,h6",
                  ) || [],
                ).find(
                  (h) =>
                    (h.textContent || "")
                      .toLowerCase()
                      .replace(/[^\p{L}\p{N}\s-]/gu, "")
                      .trim()
                      .replace(/\s+/g, "-") === slug,
                );
                heading?.scrollIntoView({ block: "start" });
              }}
            >
              {children}
            </a>
          ),
          img: (props) => (
            <img {...props} loading="lazy" referrerPolicy="no-referrer" />
          ),
        }}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}
