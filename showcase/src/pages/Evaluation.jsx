import { useState } from "react";
import { AlertCircle, CheckCircle2, FileSpreadsheet } from "lucide-react";
import MetricCard from "../components/MetricCard";
import PlotlyChart from "../components/PlotlyChart";
import { exportEvaluationMetricsCsv } from "../utils/exportMetricsCsv";

export default function Evaluation({ data }) {
  const { snapshots, meanErrors, tests } = data;
  const [csvState, setCsvState] = useState("idle"); // "idle" | "success" | "error"
  const [csvError, setCsvError] = useState("");

  function handleDownloadCsv() {
    setCsvError("");
    try {
      exportEvaluationMetricsCsv(data);
      setCsvState("success");
    } catch (err) {
      setCsvState("error");
      setCsvError(err instanceof Error ? err.message : "Failed to export CSV.");
    }
  }

  const meanBarData = [
    {
      name: "Adam (5,000 epochs)",
      x: ["u-velocity", "v-velocity", "Pressure (centered)"],
      y: [meanErrors.adam.relL2U, meanErrors.adam.relL2V, meanErrors.adam.relL2P],
      type: "bar",
      marker: { color: "#94a3b8" },
      text: [
        meanErrors.adam.relL2U.toFixed(4),
        meanErrors.adam.relL2V.toFixed(4),
        meanErrors.adam.relL2P.toFixed(4),
      ],
      textposition: "auto",
    },
    {
      name: "L-BFGS (Chunked Full-Dataset)",
      x: ["u-velocity", "v-velocity", "Pressure (centered)"],
      y: [meanErrors.lbfgs.relL2U, meanErrors.lbfgs.relL2V, meanErrors.lbfgs.relL2P],
      type: "bar",
      marker: { color: "#2563eb" },
      text: [
        meanErrors.lbfgs.relL2U.toFixed(4),
        meanErrors.lbfgs.relL2V.toFixed(4),
        meanErrors.lbfgs.relL2P.toFixed(4),
      ],
      textposition: "auto",
    },
  ];

  const xSnaps = snapshots.map((s) => `t=${s.time.toFixed(1)} (#${s.index})`);
  const snapshotLineData = [
    {
      name: "u (L-BFGS)",
      x: xSnaps,
      y: snapshots.map((s) => s.lbfgs.relL2U),
      type: "scatter",
      mode: "lines+markers",
      line: { color: "#2563eb", width: 2.5 },
    },
    {
      name: "v (L-BFGS)",
      x: xSnaps,
      y: snapshots.map((s) => s.lbfgs.relL2V),
      type: "scatter",
      mode: "lines+markers",
      line: { color: "#0284c7", width: 2.5 },
    },
    {
      name: "p centered (L-BFGS)",
      x: xSnaps,
      y: snapshots.map((s) => s.lbfgs.relL2P),
      type: "scatter",
      mode: "lines+markers",
      line: { color: "#64748b", width: 2.5, dash: "dot" },
    },
  ];

  return (
    <div className="space-y-6">
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Mean Relative L2 (u)"
          value={`${meanErrors.lbfgs.relL2U.toFixed(4)}`}
          subtext={`Adam: ${meanErrors.adam.relL2U.toFixed(4)} → L-BFGS: ${meanErrors.lbfgs.relL2U.toFixed(4)}`}
          accent
        />
        <MetricCard
          label="Mean Relative L2 (v)"
          value={`${meanErrors.lbfgs.relL2V.toFixed(4)}`}
          subtext={`Adam: ${meanErrors.adam.relL2V.toFixed(4)} → L-BFGS: ${meanErrors.lbfgs.relL2V.toFixed(4)}`}
          accent
        />
        <MetricCard
          label="Mean Relative L2 (p)"
          value={`${meanErrors.lbfgs.relL2P.toFixed(4)}`}
          subtext={`Adam: ${meanErrors.adam.relL2P.toFixed(4)} → L-BFGS: ${meanErrors.lbfgs.relL2P.toFixed(4)}`}
          accent
        />
        <MetricCard
          label="Verification Suite"
          value={`${tests.passed} Passed`}
          subtext={`Leakage-free split (0% overlap)`}
        />
      </section>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="mb-2 text-sm font-semibold text-slate-900">
            Mean Relative L2 Error: Adam vs. L-BFGS
          </h3>
          <PlotlyChart
            data={meanBarData}
            layout={{
              barmode: "group",
              height: 340,
              yaxis: { title: "Mean Relative L2 Error" },
              legend: { orientation: "h", y: -0.2 },
            }}
          />
        </div>
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="mb-2 text-sm font-semibold text-slate-900">
            L-BFGS Error Across Reserved Snapshots (0, 50, 100, 150, 199)
          </h3>
          <PlotlyChart
            data={snapshotLineData}
            layout={{
              height: 340,
              yaxis: { title: "Relative L2 Error" },
              legend: { orientation: "h", y: -0.2 },
            }}
          />
        </div>
      </section>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-semibold text-slate-900">
            Reserved Five-Snapshot Evaluation Table (Zero Temporal Overlap)
          </h3>
          <div className="flex flex-col items-start gap-1 sm:items-end">
            <button
              type="button"
              onClick={handleDownloadCsv}
              className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs transition-colors hover:bg-blue-700 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/60"
            >
              <FileSpreadsheet className="h-4 w-4" />
              Download CSV
            </button>
            {csvState === "success" ? (
              <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700">
                <CheckCircle2 className="h-3.5 w-3.5" />
                CSV downloaded
              </span>
            ) : null}
            {csvState === "error" ? (
              <span className="inline-flex items-center gap-1 text-xs font-medium text-red-600">
                <AlertCircle className="h-3.5 w-3.5" />
                {csvError}
              </span>
            ) : null}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-sm tabular-nums">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-semibold uppercase tracking-wide text-slate-500">
                <th className="py-2.5 pr-4">Snapshot</th>
                <th className="py-2.5 pr-4">Time (t)</th>
                <th className="py-2.5 pr-4">rel_l2_u (Adam → L-BFGS)</th>
                <th className="py-2.5 pr-4">rel_l2_v (Adam → L-BFGS)</th>
                <th className="py-2.5">rel_l2_p_centered (Adam → L-BFGS)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {snapshots.map((s) => (
                <tr key={s.index}>
                  <td className="py-2.5 pr-4 font-medium text-slate-900">#{s.index}</td>
                  <td className="py-2.5 pr-4 text-slate-600">{s.time.toFixed(1)}</td>
                  <td className="py-2.5 pr-4">
                    {s.adam.relL2U.toFixed(4)} → <strong className="text-blue-600">{s.lbfgs.relL2U.toFixed(4)}</strong>
                  </td>
                  <td className="py-2.5 pr-4">
                    {s.adam.relL2V.toFixed(4)} → <strong className="text-blue-600">{s.lbfgs.relL2V.toFixed(4)}</strong>
                  </td>
                  <td className="py-2.5">
                    {s.adam.relL2P.toFixed(4)} → <strong className="text-blue-600">{s.lbfgs.relL2P.toFixed(4)}</strong>
                  </td>
                </tr>
              ))}
              <tr className="bg-blue-50/50 font-semibold">
                <td className="py-2.5 pr-4 text-slate-900">Mean</td>
                <td className="py-2.5 pr-4 text-slate-500">—</td>
                <td className="py-2.5 pr-4">
                  {meanErrors.adam.relL2U.toFixed(4)} → <span className="text-blue-600">{meanErrors.lbfgs.relL2U.toFixed(4)}</span>
                </td>
                <td className="py-2.5 pr-4">
                  {meanErrors.adam.relL2V.toFixed(4)} → <span className="text-blue-600">{meanErrors.lbfgs.relL2V.toFixed(4)}</span>
                </td>
                <td className="py-2.5">
                  {meanErrors.adam.relL2P.toFixed(4)} → <span className="text-blue-600">{meanErrors.lbfgs.relL2P.toFixed(4)}</span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
