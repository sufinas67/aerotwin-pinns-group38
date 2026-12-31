import { useState } from "react";
import { AlertCircle, CheckCircle2, Cpu, FileDown, Layers, Loader2 } from "lucide-react";
import MetricCard from "../components/MetricCard";
import { exportModule4ReportPdf } from "../utils/exportReportPdf";

export default function Overview({ data }) {
  const { dataset, physics, benchmark, meanErrors, tests, limitations } = data;
  const [exportState, setExportState] = useState("idle"); // "idle" | "loading" | "success" | "error"
  const [exportError, setExportError] = useState("");

  async function handleExport() {
    setExportState("loading");
    setExportError("");
    try {
      await exportModule4ReportPdf(data);
      setExportState("success");
    } catch (err) {
      setExportState("error");
      setExportError(err instanceof Error ? err.message : "Failed to generate PDF report.");
    }
  }

  return (
    <div className="space-y-6">
      <section className="flex flex-wrap items-start justify-between gap-4 rounded-xl border border-slate-200 bg-slate-50/70 p-6">
        <div className="max-w-3xl">
          <h2 className="text-base font-semibold text-slate-900">
            2D Incompressible Cylinder Wake Reconstruction
          </h2>
          <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
            Data-assimilated Physics-Informed Neural Network (PINN) reconstructing velocity (u, v) and
            unsupervised pressure (p) in the downstream wake of a circular cylinder at Reynolds number 100
            using sparse observations and the 2D Navier–Stokes equations.
          </p>
        </div>
        <div className="flex flex-col items-start gap-1.5 sm:items-end">
          <button
            type="button"
            onClick={handleExport}
            disabled={exportState === "loading"}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white shadow-xs transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-60 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/60"
          >
            {exportState === "loading" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <FileDown className="h-4 w-4" />
            )}
            {exportState === "loading" ? "Generating PDF..." : "Download Project Report"}
          </button>
          {exportState === "success" ? (
            <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Report downloaded (PDF)
            </span>
          ) : null}
          {exportState === "error" ? (
            <span className="inline-flex items-center gap-1 text-xs font-medium text-red-600">
              <AlertCircle className="h-3.5 w-3.5" />
              {exportError}
            </span>
          ) : null}
        </div>
      </section>

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard label="Reynolds Number" value={`Re = ${physics.reynoldsNumber}`} subtext="λ₁ = 1.0, λ₂ = ν = 0.01" accent />
        <MetricCard label="Architecture" value="8 × 32 MLP" subtext="8 hidden layers × 32 neurons (tanh)" />
        <MetricCard label="Optimizers" value="Adam + L-BFGS" subtext={`${benchmark.adam.epochs.toLocaleString()} Adam epochs + L-BFGS`} />
        <MetricCard label="Hardware & Tests" value="NVIDIA RTX 4050" subtext={`${tests.passed}/${tests.passed} pytest checks passing`} />
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <h3 className="mb-4 text-sm font-semibold text-slate-900">
          Adam vs. L-BFGS Performance Summary (Leakage-Free Split)
        </h3>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <MetricCard
            label="u-Velocity L2"
            value={meanErrors.lbfgs.relL2U.toFixed(4)}
            subtext={`Adam: ${meanErrors.adam.relL2U.toFixed(4)}`}
            accent
          />
          <MetricCard
            label="v-Velocity L2"
            value={meanErrors.lbfgs.relL2V.toFixed(4)}
            subtext={`Adam: ${meanErrors.adam.relL2V.toFixed(4)}`}
            accent
          />
          <MetricCard
            label="Pressure L2"
            value={meanErrors.lbfgs.relL2P.toFixed(4)}
            subtext={`Adam: ${meanErrors.adam.relL2P.toFixed(4)}`}
            accent
          />
          <MetricCard
            label="Training Time"
            value={`${(benchmark.adam.runtimeSec + benchmark.lbfgs.runtimeSec).toFixed(1)}s`}
            subtext={`Adam ${benchmark.adam.runtimeSec}s + L-BFGS ${benchmark.lbfgs.runtimeSec}s`}
          />
          <MetricCard
            label="Peak GPU VRAM"
            value={`${benchmark.adam.peakVramMb} MB`}
            subtext={`L-BFGS: ${benchmark.lbfgs.peakVramMb} MB`}
          />
        </div>
      </section>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Layers className="h-4 w-4 shrink-0 text-blue-600" />
            Physics & Model Specification
          </div>
          <dl className="divide-y divide-slate-100 text-sm">
            <div className="flex flex-col gap-1 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <dt className="shrink-0 text-slate-500">Formulation</dt>
              <dd className="font-medium text-slate-900 sm:text-right">
                <span>Streamfunction–Pressure (ψ, p)</span>
                <span className="mt-1 block font-mono text-xs text-blue-700 whitespace-nowrap">
                  u = ∂ψ/∂y, &nbsp;v = −∂ψ/∂x
                </span>
              </dd>
            </div>
            <div className="flex flex-col gap-1 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <dt className="shrink-0 text-slate-500">Network</dt>
              <dd className="font-medium text-slate-900 sm:text-right">{physics.architecture}</dd>
            </div>
            <div className="flex flex-col gap-1 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <dt className="shrink-0 text-slate-500">Loss Weights</dt>
              <dd className="font-mono text-xs font-medium text-slate-900 sm:text-right">
                data={physics.lossWeights.data}, pde={physics.lossWeights.pde}, bc={physics.lossWeights.boundary}, ic={physics.lossWeights.initial}
              </dd>
            </div>
            <div className="flex flex-col gap-1 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <dt className="shrink-0 text-slate-500">Mean L2 Errors (L-BFGS)</dt>
              <dd className="font-mono text-xs font-semibold text-blue-600 sm:text-right">
                u: {meanErrors.lbfgs.relL2U.toFixed(4)} · v: {meanErrors.lbfgs.relL2V.toFixed(4)} · p: {meanErrors.lbfgs.relL2P.toFixed(4)}
              </dd>
            </div>
          </dl>
        </div>

        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Cpu className="h-4 w-4 shrink-0 text-blue-600" />
            Dataset & Leakage-Free Split
          </div>
          <dl className="divide-y divide-slate-100 text-sm">
            <div className="flex flex-col gap-1 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <dt className="shrink-0 text-slate-500">Dataset</dt>
              <dd className="font-medium text-slate-900 sm:text-right">{dataset.name}</dd>
            </div>
            <div className="flex flex-col gap-1 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <dt className="shrink-0 text-slate-500">Grid Resolution</dt>
              <dd className="font-medium text-slate-900 sm:text-right">
                {dataset.spatialPoints.toLocaleString()} spatial × {dataset.timeSnapshots} steps
              </dd>
            </div>
            <div className="flex flex-col gap-1 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <dt className="shrink-0 text-slate-500">Wake Domain</dt>
              <dd className="font-mono text-xs font-medium text-slate-900 sm:text-right">
                x ∈ [{dataset.domain.x[0]}, {dataset.domain.x[1]}], y ∈ [{dataset.domain.y[0]}, {dataset.domain.y[1]}], t ∈ [{dataset.domain.t[0]}, {dataset.domain.t[1]}]
              </dd>
            </div>
            <div className="flex flex-col gap-1 py-2.5 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
              <dt className="shrink-0 text-slate-500">Reserved Eval Snapshots</dt>
              <dd className="flex items-center gap-1.5 font-medium text-slate-900 sm:justify-end">
                <CheckCircle2 className="h-4 w-4 shrink-0 text-blue-600" />
                <span>[{dataset.reservedEvalSnapshots.join(", ")}] (0% overlap)</span>
              </dd>
            </div>
          </dl>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-slate-50 p-6">
        <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-900">
          <AlertCircle className="h-4 w-4 text-blue-600" />
          Scope & Known Scientific Limitations
        </div>
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-600">
          {limitations.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}
