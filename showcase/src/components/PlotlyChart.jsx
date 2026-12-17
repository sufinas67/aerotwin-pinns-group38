import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

export default function PlotlyChart({ data, layout, config, className = "" }) {
  const containerRef = useRef(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout = {
      autosize: true,
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#f8fafc",
      font: { family: "Inter, Segoe UI, system-ui, sans-serif", color: "#0f172a", size: 12 },
      margin: { t: 36, r: 16, b: 48, l: 54 },
      ...layout,
    };
    const mergedConfig = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d"],
      ...config,
    };

    Plotly.react(el, data, mergedLayout, mergedConfig);

    const observer = new ResizeObserver(() => {
      if (el) Plotly.Plots.resize(el);
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      Plotly.purge(el);
    };
  }, [data, layout, config]);

  return <div ref={containerRef} className={`w-full min-w-0 overflow-hidden ${className}`} />;
}
