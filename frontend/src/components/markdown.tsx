"use client";

import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";

/** Styled Markdown for assistant replies. Raw HTML is never rendered (react-markdown escapes it by default). */
const components: Components = {
  p: (props) => <p className="my-2 first:mt-0 last:mb-0" {...props} />,
  ul: (props) => <ul className="my-2 list-disc space-y-1 pl-5" {...props} />,
  ol: (props) => <ol className="my-2 list-decimal space-y-1 pl-5" {...props} />,
  h1: (props) => <h3 className="mt-4 mb-1 text-base font-semibold" {...props} />,
  h2: (props) => <h3 className="mt-4 mb-1 text-base font-semibold" {...props} />,
  h3: (props) => <h4 className="mt-3 mb-1 font-semibold" {...props} />,
  a: (props) => <a className="text-brand-700 underline" target="_blank" rel="noopener noreferrer" {...props} />,
  code: (props) => <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[0.85em]" {...props} />,
  pre: (props) => <pre className="my-2 overflow-x-auto rounded-lg bg-slate-100 p-3 font-mono text-xs" {...props} />,
  blockquote: (props) => <blockquote className="my-2 border-l-2 border-slate-300 pl-3 text-slate-600" {...props} />,
  table: (props) => (
    <div className="my-2 overflow-x-auto">
      <table className="w-full border-collapse text-left text-xs" {...props} />
    </div>
  ),
  th: (props) => <th className="border-b border-slate-300 px-2 py-1 font-semibold" {...props} />,
  td: (props) => <td className="border-b border-slate-200 px-2 py-1" {...props} />,
};

export function Markdown({ children }: { children: string }) {
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
      {children}
    </ReactMarkdown>
  );
}
