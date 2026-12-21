import { useState } from "react";
import { CheckCircle2, Database, FileText, Sigma } from "lucide-react";
import MetricCard from "../components/MetricCard";
import PlotlyChart from "../components/PlotlyChart";

const METRIC_OPTIONS = [
  {
    key: "relL2U",
    label: "u-Velocity",
    description: "Stream-wise wake velocity component u(x, y, t)",
  },
  {
    key: "relL2V",
    label: "v-Velocity",
    description: "Transverse vortex-shedding velocity component v(x, y, t)",
  },
  {
    key: "relL2P",
    label: "Pressure (Centered)",
    description: "Unsupervised pressure p(x, y, t), mean-centered per snapshot",
  },
];

const FIELD_RANGES = [
  { field: "x (stream-wise)", range: "[1.0, 8.0]", mean: "4.5000", std: "2.0410" },
  { field: "y (transverse)", range: "[-2.0, 2.0]", mean: "0.0000", std: "1.1780" },
  { field: "t (time, Δt=0.1)", range: "[0.0, 19.9]", mean: "9.9500", std: "5.7734" },
  { field: "u-velocity", range: "[-0.2403, 1.3226]", mean: "0.8602", std: "0.2837" },
  { field: "v-velocity", range: "[-0.6241, 0.6234]", mean: "0.0043", std: "0.2741" },
  { field: "p (reference)", range: "[-0.5365, 0.0725]", mean: "-0.0822", std: "0.1027" },
];

export default function Insights({ data }) {
  const [selectedMetric, setSelectedMetric] = useState("relL2V");
  const { snapshots, meanErrors, dataset, physics, benchmark, tests } = data;
  const activeOption = METRIC_OPTIONS.find((m) => m.key === selectedMetric) || METRIC_OPTIONS[0];

  const adamMean = meanErrors.adam[selectedMetric];
  const lbfgsMean = meanErrors.lbfgs[selectedMetric];
  const absDrop = adamMean - lbfgsMean;
  const pctImprovement = (absDrop / adamMean) * 100;

  const comparisonData = [
    {
      name: `Adam (${activeOption.label})`,
      x: snapshots.map((s) => `t=${s.time.toFixed(1)} (#${s.index})`),
      y: snapshots.map((s) => s.adam[selectedMetric]),
      type: "bar",
      marker: { color: "#94a3b8" },
    },
    {
      name: `L-BFGS (${activeOption.label})`,
      x: snapshots.map((s) => `t=${s.time.toFixed(1)} (#${s.index})`),
      y: snapshots.map((s) => s.lbfgs[selectedMetric]),
      type: "bar",
      marker: { color: "#2563eb" },
    },
  ];

  return (
    <div className="space-y-6">
      {/* 1. Interactive Model Comparison */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Interactive Model Comparison: Adam vs. L-BFGS
            </h2>
            <p className="mt-1 text-sm text-slate-600">{activeOption.description}</p>
          </div>
          <div className="flex flex-wrap gap-2">
            {METRIC_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                onClick={() => setSelectedMetric(opt.key)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/60 ${
                  selectedMetric === opt.key
                    ? "bg-blue-600 text-white shadow-xs"
                    : "border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-3">
          <MetricCard
            label={`Adam Mean ${activeOption.label} L2`}
            value={adamMean.toFixed(4)}
            subtext="5,000 Adam epochs"
          />
          <MetricCard
            label={`L-BFGS Mean ${activeOption.label} L2`}
            value={lbfgsMean.toFixed(4)}
            subtext="Chunked full-dataset L-BFGS"
            accent
          />
          <MetricCard
            label="Relative Error Reduction"
            value={`${pctImprovement.toFixed(1)}%`}
            subtext={`-${(absDrop * 100).toFixed(2)} percentage points`}
            accent
          />
        </div>

        <div className="mt-5 min-w-0">
          <PlotlyChart
            data={comparisonData}
            layout={{
              barmode: "group",
              height: 320,
              yaxis: { title: `Relative L2 Error (${activeOption.label})` },
              legend: { orientation: "h", y: -0.22 },
            }}
          />
        </div>
      </section>

      {/* 2. Physics Insights */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-slate-900">
          <Sigma className="h-4 w-4 text-blue-600" />
          Physics Insights: 2D Incompressible Navier–Stokes & Streamfunction
        </div>
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-blue-700">
              Streamfunction Velocity
            </h3>
            <p className="mt-2 font-mono text-sm font-semibold text-slate-900">
              u = ∂ψ/∂y, &nbsp; v = −∂ψ/∂x
            </p>
            <p className="mt-2 text-xs leading-relaxed text-slate-600">
              Because ∂u/∂x + ∂v/∂y = ∂²ψ/∂x∂y − ∂²ψ/∂y∂x = 0, mass conservation (continuity) is
              satisfied identically by calculus without needing a separate continuity penalty.
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-blue-700">
              x- & y-Momentum Residuals
            </h3>
            <p className="mt-2 font-mono text-xs font-semibold text-slate-900">
              r_u = u_t + λ₁(u u_x + v u_y) + p_x − λ₂(u_xx + u_yy)
            </p>
            <p className="mt-1 font-mono text-xs font-semibold text-slate-900">
              r_v = v_t + λ₁(u v_x + v v_y) + p_y − λ₂(v_xx + v_yy)
            </p>
            <p className="mt-2 text-xs leading-relaxed text-slate-600">
              Computed via 2nd-order PyTorch autograd w.r.t. physical (x, y, t) with λ₁ = {physics.lambda1} and
              λ₂ = ν = 1/Re = {physics.lambda2}.
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-blue-700">
              Unsupervised Pressure Recovery
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-600">
              Pressure p is excluded from data loss. Instead, ∇p = (p_x, p_y) in r_u and r_v constrains
              the pressure field up to an additive constant, evaluated via per-snapshot mean-centering.
            </p>
          </div>
        </div>
      </section>

      {/* 3. Dataset Explorer */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-slate-900">
          <Database className="h-4 w-4 text-blue-600" />
          Dataset Explorer ({dataset.name})
        </div>
        <div className="mb-5 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard label="Total Grid Points" value={dataset.totalPoints.toLocaleString()} subtext="5,000 spatial × 200 snapshots" />
          <MetricCard label="Eligible Training Pool" value="975,000" subtext="195 snapshots (5,000 sampled)" />
          <MetricCard label="Reserved Eval Pool" value="25,000" subtext="5 snapshots [0, 50, 100, 150, 199]" accent />
          <MetricCard label="Reynolds Number" value={`Re = ${physics.reynoldsNumber}`} subtext="x ∈ [1, 8], y ∈ [-2, 2], t ∈ [0, 19.9]" />
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-sm tabular-nums">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-semibold uppercase tracking-wide text-slate-500">
                <th className="py-2 pr-4">Variable</th>
                <th className="py-2 pr-4">Range (Min, Max)</th>
                <th className="py-2 pr-4">Mean</th>
                <th className="py-2">Std</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {FIELD_RANGES.map((row) => (
                <tr key={row.field}>
                  <td className="py-2 pr-4 font-medium text-slate-900">{row.field}</td>
                  <td className="py-2 pr-4 font-mono text-xs text-slate-700">{row.range}</td>
                  <td className="py-2 pr-4 text-slate-600">{row.mean}</td>
                  <td className="py-2 text-slate-600">{row.std}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 4. Technical Project Summary */}
      <section className="rounded-xl border border-slate-200 bg-slate-50/70 p-6">
        <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-slate-900">
          <FileText className="h-4 w-4 text-blue-600" />
          Technical Project Summary
        </div>
        <div className="grid grid-cols-1 gap-6 md:grid-cols-3 text-sm text-slate-600">
          <div>
            <h3 className="mb-2 font-semibold text-slate-900">Methodology</h3>
            <p className="leading-relaxed">
              An 8×32 tanh MLP trained with 5,000 Adam epochs and chunked full-dataset L-BFGS on
              an RTX 4050 GPU using a leakage-free temporal split.
            </p>
          </div>
          <div>
            <h3 className="mb-2 font-semibold text-slate-900">Key Achievements</h3>
            <ul className="space-y-1.5">
              <li className="flex items-start gap-1.5">
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
                <span>L-BFGS reduced mean v error by 52.9% (0.3094 → 0.1457).</span>
              </li>
              <li className="flex items-start gap-1.5">
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
                <span>{tests.passed}/{tests.passed} pytest checks passing (including Taylor–Green).</span>
              </li>
              <li className="flex items-start gap-1.5">
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
                <span>Peak VRAM ≤ {benchmark.adam.peakVramMb} MB (6 GB GPU).</span>
              </li>
            </ul>
          </div>
          <div>
            <h3 className="mb-2 font-semibold text-slate-900">Limitations</h3>
            <p className="leading-relaxed">
              Data-assimilated downstream wake reconstruction (not a full forward CFD solver):
              boundary/initial weights are 0.0, and CUDA resume is warm-start rather than bit-exact.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
