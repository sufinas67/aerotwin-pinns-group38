import { useEffect, useState } from "react";
import { Maximize2, X } from "lucide-react";

export default function PlotViewer({ src, alt, title, caption }) {
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    if (!expanded) return;
    const onKeyDown = (e) => {
      if (e.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [expanded]);

  return (
    <>
      <figure className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="mb-3 flex items-center justify-between gap-3">
          {title ? <h3 className="text-sm font-semibold text-slate-900">{title}</h3> : <span />}
          <button
            type="button"
            onClick={() => setExpanded(true)}
            aria-label={`Expand ${title || "plot"}`}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-600 transition-colors hover:border-blue-200 hover:bg-blue-50 hover:text-blue-600 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/60"
          >
            <Maximize2 className="h-3.5 w-3.5" />
            Expand
          </button>
        </div>
        <button
          type="button"
          onClick={() => setExpanded(true)}
          className="group block w-full overflow-hidden rounded-lg border border-slate-100 bg-slate-50 text-left cursor-zoom-in focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/60"
        >
          <img
            src={src}
            alt={alt}
            className="block h-auto w-full transition-transform duration-200 group-hover:scale-[1.005]"
            loading="lazy"
          />
        </button>
        {caption ? <figcaption className="mt-3 text-xs text-slate-500">{caption}</figcaption> : null}
      </figure>

      {expanded ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={title || alt}
          onClick={() => setExpanded(false)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/70 p-4 sm:p-8 backdrop-blur-xs"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="relative max-h-[92vh] w-full max-w-6xl overflow-auto rounded-2xl border border-slate-200 bg-white p-5 shadow-2xl"
          >
            <div className="mb-3 flex items-center justify-between gap-4 border-b border-slate-100 pb-3">
              <h3 className="text-sm font-semibold text-slate-900">{title || alt}</h3>
              <button
                type="button"
                onClick={() => setExpanded(false)}
                aria-label="Close expanded plot"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-100 hover:text-slate-900 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/60"
              >
                <X className="h-4 w-4" />
                Close
              </button>
            </div>
            <img src={src} alt={alt} className="block h-auto w-full rounded-lg" />
            {caption ? <p className="mt-3 text-xs text-slate-500">{caption}</p> : null}
          </div>
        </div>
      ) : null}
    </>
  );
}
