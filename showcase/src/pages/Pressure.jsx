import { useState } from "react";
import { Info } from "lucide-react";
import MetricCard from "../components/MetricCard";
import PlotViewer from "../components/PlotViewer";
import PlotlyChart from "../components/PlotlyChart";

export default function Pressure({ data }) {
  const [selectedIdx, setSelectedIdx] = useState(2);
  const snap = data.snapshots[selectedIdx];

  const pressureChartData = [
    {
      name: "Adam (Mean-Centered)",
      x: data.snapshots.map((s) => `t=${s.time.toFixed(1)} (#${s.index})`),
      y: data.snapshots.map((s) => s.adam.relL2P),
      type: "bar",
      marker: { color: "#94a3b8" },
    },
    {
      name: "L-BFGS (Mean-Centered)",
      x: data.snapshots.map((s) => `t=${s.time.toFixed(1)} (#${s.index})`),
      y: data.snapshots.map((s) => s.lbfgs.relL2P),
      type: "bar",
      marker: { color: "#2563eb" },
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-slate-50/70 p-5">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Unsupervised Mean-Centered Pressure Reconstruction
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Pressure p is inferred solely from ∇p in the Navier–Stokes momentum equations (no pressure data loss).
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {data.snapshots.map((s, idx) => {
            const tag = s.index === 0 ? "Start" : s.index === 199 ? "End" : s.index === 100 ? "Mid" : "Interior";
            return (
              <button
                key={s.index}
                type="button"
                onClick={() => setSelectedIdx(idx)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/60 ${
                  idx === selectedIdx
                    ? "bg-blue-600 text-white shadow-xs"
                    : "border border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
                }`}
              >
                t={s.time.toFixed(1)} · {tag} (#{s.index})
              </button>
            );
          })}
        </div>
      </div>

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <MetricCard
          label="L-BFGS rel_l2_p (Mean-Centered)"
          value={snap.lbfgs.relL2P.toFixed(4)}
          subtext={`Snapshot ${snap.index} (t=${snap.time.toFixed(1)})`}
          accent
        />
        <MetricCard
          label="Adam rel_l2_p (Mean-Centered)"
          value={snap.adam.relL2P.toFixed(4)}
          subtext="Before L-BFGS fine-tuning"
        />
        <MetricCard
          label="Mean L-BFGS rel_l2_p (Mean-Centered)"
          value={data.meanErrors.lbfgs.relL2P.toFixed(4)}
          subtext={`Adam mean: ${data.meanErrors.adam.relL2P.toFixed(4)}`}
        />
      </section>

      <div className="flex items-start gap-3 rounded-xl border border-blue-100 bg-blue-50/60 p-4 text-sm text-slate-700">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
        <p>
          <strong>Mean-Centered Pressure Gauge:</strong> In incompressible Navier–Stokes, pressure is defined
          only up to an additive constant. Both predicted and ground-truth pressure fields are mean-centered
          independently per snapshot before computing <code className="font-mono text-xs">rel_l2_p_centered</code>.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <PlotViewer
          src={snap.plot}
          alt={`Mean-centered pressure comparison at snapshot ${snap.index}`}
          title={`Mean-Centered Pressure (Right Column) — Snapshot ${snap.index} (t = ${snap.time.toFixed(1)})`}
          caption="Right column compares Ground Truth p (centered), Predicted p (centered), and |Error| p (centered)."
        />
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="mb-2 text-sm font-semibold text-slate-900">
            Mean-Centered Pressure Error Across Reserved Snapshots
          </h3>
          <PlotlyChart
            data={pressureChartData}
            layout={{
              barmode: "group",
              height: 360,
              yaxis: { title: "Relative L2 Error (Mean-Centered p)" },
              legend: { orientation: "h", y: -0.2 },
            }}
          />
        </div>
      </div>
    </div>
  );
}
