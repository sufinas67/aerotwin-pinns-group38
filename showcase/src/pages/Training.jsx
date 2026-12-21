import MetricCard from "../components/MetricCard";
import PlotlyChart from "../components/PlotlyChart";

export default function Training({ data }) {
  const { adam, lbfgs, adamLossMilestones } = data.benchmark;

  const lossProgressionData = [
    {
      name: "Total Loss",
      x: adamLossMilestones.map((m) => m.epoch),
      y: adamLossMilestones.map((m) => m.total),
      type: "scatter",
      mode: "lines+markers",
      line: { color: "#2563eb", width: 2.5 },
    },
    {
      name: "Data Loss (u, v)",
      x: adamLossMilestones.map((m) => m.epoch),
      y: adamLossMilestones.map((m) => m.data),
      type: "scatter",
      mode: "lines+markers",
      line: { color: "#0284c7", width: 2, dash: "dot" },
    },
    {
      name: "PDE Residual Loss",
      x: adamLossMilestones.map((m) => m.epoch),
      y: adamLossMilestones.map((m) => m.pde),
      type: "scatter",
      mode: "lines+markers",
      line: { color: "#64748b", width: 2 },
    },
  ];

  const runtimeData = [
    {
      x: ["Adam (5,000 epochs)", "Chunked L-BFGS (max_iter=500)"],
      y: [adam.runtimeSec, lbfgs.runtimeSec],
      type: "bar",
      marker: { color: ["#64748b", "#2563eb"] },
      text: [`${adam.runtimeSec}s`, `${lbfgs.runtimeSec}s`],
      textposition: "auto",
    },
  ];

  const vramData = [
    {
      x: ["Adam (5,000 epochs)", "Chunked L-BFGS (max_iter=500)"],
      y: [adam.peakVramMb, lbfgs.peakVramMb],
      type: "bar",
      marker: { color: ["#64748b", "#2563eb"] },
      text: [`${adam.peakVramMb} MB`, `${lbfgs.peakVramMb} MB`],
      textposition: "auto",
    },
  ];

  return (
    <div className="space-y-6">
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Adam Runtime"
          value={`${adam.runtimeSec}s`}
          subtext={`${adam.epochs.toLocaleString()} epochs (12m 14s)`}
        />
        <MetricCard
          label="L-BFGS Runtime"
          value={`${lbfgs.runtimeSec}s`}
          subtext={`max_iter=${lbfgs.maxIter} (2m 06s)`}
          accent
        />
        <MetricCard
          label="Adam Peak GPU VRAM"
          value={`${adam.peakVramMb} MB`}
          subtext="Out of 6,140.5 MB (RTX 4050)"
        />
        <MetricCard
          label="L-BFGS Peak GPU VRAM"
          value={`${lbfgs.peakVramMb} MB`}
          subtext="Chunked full-dataset (batch=2,500)"
          accent
        />
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Adam Loss Progression (Recorded 5,000-Epoch Milestones, Log Scale)
          </h3>
          <span className="text-xs text-slate-500">
            Plateau broken between epochs 3,000 and 3,500 as vortex shedding emerged
          </span>
        </div>
        <PlotlyChart
          data={lossProgressionData}
          layout={{
            height: 320,
            xaxis: { title: "Adam Epoch" },
            yaxis: { title: "MSE Loss (Log Scale)", type: "log" },
            legend: { orientation: "h", y: -0.22 },
          }}
        />
      </section>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="mb-2 text-sm font-semibold text-slate-900">
            Training Duration Comparison (Seconds)
          </h3>
          <PlotlyChart
            data={runtimeData}
            layout={{ height: 300, yaxis: { title: "Duration (s)" } }}
          />
        </div>
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="mb-2 text-sm font-semibold text-slate-900">
            Peak GPU Memory Usage (MB)
          </h3>
          <PlotlyChart
            data={vramData}
            layout={{ height: 300, yaxis: { title: "Peak Allocated VRAM (MB)", range: [0, 650] } }}
          />
        </div>
      </section>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <h3 className="mb-3 text-sm font-semibold text-slate-900">Stage 1: Adam Optimization</h3>
          <dl className="divide-y divide-slate-100 text-sm">
            <div className="flex justify-between gap-4 py-2">
              <dt className="text-slate-500">Epochs / Learning Rate</dt>
              <dd className="font-medium text-slate-900">{adam.epochs.toLocaleString()} / {adam.lr}</dd>
            </div>
            <div className="flex justify-between gap-4 py-2">
              <dt className="text-slate-500">Mini-Batch Size</dt>
              <dd className="font-medium text-slate-900">{adam.batchSize.toLocaleString()}</dd>
            </div>
            <div className="flex justify-between gap-4 py-2">
              <dt className="text-slate-500">Lowest Mini-Batch Loss</dt>
              <dd className="font-medium text-slate-900">{adam.lowestTrainLoss.toFixed(6)} (epoch {adam.lowestTrainLossEpoch})</dd>
            </div>
            <div className="flex justify-between gap-4 py-2">
              <dt className="text-slate-500">Final Epoch 5000 Loss</dt>
              <dd className="font-medium text-slate-900">{adam.finalMiniBatchLoss.toFixed(6)}</dd>
            </div>
          </dl>
        </div>

        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <h3 className="mb-3 text-sm font-semibold text-slate-900">Stage 2: Chunked Full-Dataset L-BFGS</h3>
          <dl className="divide-y divide-slate-100 text-sm">
            <div className="flex justify-between gap-4 py-2">
              <dt className="text-slate-500">Line Search / History</dt>
              <dd className="font-medium text-slate-900">{lbfgs.lineSearch} / {lbfgs.historySize}</dd>
            </div>
            <div className="flex justify-between gap-4 py-2">
              <dt className="text-slate-500">Objective Scope</dt>
              <dd className="font-medium text-slate-900">{lbfgs.dataset}</dd>
            </div>
            <div className="flex justify-between gap-4 py-2">
              <dt className="text-slate-500">Final Full-Dataset Loss</dt>
              <dd className="font-medium text-blue-600">{lbfgs.finalFullDatasetLoss.toFixed(6)}</dd>
            </div>
            <div className="flex flex-col gap-1 py-2 sm:flex-row sm:justify-between sm:gap-4">
              <dt className="shrink-0 text-slate-500">Saved Checkpoint</dt>
              <dd className="break-all font-mono text-xs text-slate-700 sm:text-right">{lbfgs.checkpoint}</dd>
            </div>
          </dl>
        </div>
      </section>
    </div>
  );
}
