import { useState } from "react";
import MetricCard from "../components/MetricCard";
import PlotViewer from "../components/PlotViewer";
import PlotlyChart from "../components/PlotlyChart";

export default function Velocity({ data }) {
  const [selectedIdx, setSelectedIdx] = useState(2); // Default: snapshot 100 (t=10.0)
  const snap = data.snapshots[selectedIdx];
  const probes = data.temporalProbes.probes;

  const probeChartData = [
    {
      name: "Ground Truth std_t(v)",
      x: probes.map((p) => p.label),
      y: probes.map((p) => p.vTrueStd),
      type: "bar",
      marker: { color: "#94a3b8" },
    },
    {
      name: "Predicted std_t(v)",
      x: probes.map((p) => p.label),
      y: probes.map((p) => p.vPredStd),
      type: "bar",
      marker: { color: "#2563eb" },
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-slate-50/70 p-5">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Velocity Field Reconstruction (u, v)
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Ground Truth, L-BFGS Prediction, and |Error| across reserved evaluation snapshots.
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

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="L-BFGS rel_l2_u"
          value={snap.lbfgs.relL2U.toFixed(4)}
          subtext={`Adam: ${snap.adam.relL2U.toFixed(4)}`}
          accent
        />
        <MetricCard
          label="L-BFGS rel_l2_v"
          value={snap.lbfgs.relL2V.toFixed(4)}
          subtext={`Adam: ${snap.adam.relL2V.toFixed(4)}`}
          accent
        />
        <MetricCard
          label="Mid-Wake std_t(u)"
          value={probes[1].uPredStd.toFixed(4)}
          subtext={`Ground truth: ${probes[1].uTrueStd.toFixed(4)}`}
        />
        <MetricCard
          label="Mid-Wake std_t(v)"
          value={probes[1].vPredStd.toFixed(4)}
          subtext={`Ground truth: ${probes[1].vTrueStd.toFixed(4)}`}
        />
      </section>

      <PlotViewer
        src={snap.plot}
        alt={`Velocity and pressure comparison at snapshot ${snap.index}`}
        title={`2D Wake Comparison — Snapshot ${snap.index} (t = ${snap.time.toFixed(1)})`}
        caption="Columns: u-velocity, v-velocity, and mean-centered pressure p. Rows: Ground Truth, L-BFGS Prediction, and Absolute Error."
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <PlotViewer
          src={data.temporalProbes.plot}
          alt="Temporal velocity probes at near, mid, and far wake"
          title="Temporal Velocity Probes (200 Snapshots)"
          caption={data.temporalProbes.note}
        />
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="mb-2 text-sm font-semibold text-slate-900">
            Transverse Velocity Temporal Variation std_t(v)
          </h3>
          <PlotlyChart
            data={probeChartData}
            layout={{
              barmode: "group",
              height: 320,
              yaxis: { title: "std_t(v)" },
              legend: { orientation: "h", y: -0.22 },
            }}
          />
        </div>
      </div>
    </div>
  );
}
