import { useMemo, useState } from "react";
import MetricCard from "../components/MetricCard";
import PlotlyChart from "../components/PlotlyChart";
import vorticityData from "../data/vorticityData.json";

export default function WakeDynamics() {
  const [selectedIdx, setSelectedIdx] = useState(2); // Default: snapshot 100 (t=10.0)
  const snap = vorticityData.snapshots[selectedIdx];
  const { x, y, nx, ny } = vorticityData.grid;

  const { omegaLimit, diffZ } = useMemo(() => {
    let maxVal = 0;
    const diff = snap.omegaRef.map((row, j) =>
      row.map((val, i) => {
        const pVal = snap.omegaPinn[j][i];
        const absRef = Math.abs(val);
        const absPinn = Math.abs(pVal);
        if (absRef > maxVal) maxVal = absRef;
        if (absPinn > maxVal) maxVal = absPinn;
        return Math.abs(val - pVal);
      })
    );
    return { omegaLimit: maxVal || 1, diffZ: diff };
  }, [snap]);

  const heatmapLayoutBase = {
    xaxis: { title: "x (streamwise)", constrain: "domain" },
    yaxis: { title: "y (cross-stream)", scaleanchor: "x", scaleratio: 1 },
    margin: { t: 40, r: 24, b: 48, l: 56 },
    height: 300,
  };

  const refHeatmapData = [
    {
      x,
      y,
      z: snap.omegaRef,
      type: "heatmap",
      colorscale: "RdBu",
      reversescale: true,
      zmin: -omegaLimit,
      zmax: omegaLimit,
      colorbar: { title: "ω_z", thickness: 14 },
      hovertemplate: "x: %{x:.2f}<br>y: %{y:.2f}<br>ω_z (Ref): %{z:.4f}<extra></extra>",
    },
  ];

  const pinnHeatmapData = [
    {
      x,
      y,
      z: snap.omegaPinn,
      type: "heatmap",
      colorscale: "RdBu",
      reversescale: true,
      zmin: -omegaLimit,
      zmax: omegaLimit,
      colorbar: { title: "ω_z", thickness: 14 },
      hovertemplate: "x: %{x:.2f}<br>y: %{y:.2f}<br>ω_z (PINN): %{z:.4f}<extra></extra>",
    },
  ];

  const errorHeatmapData = [
    {
      x,
      y,
      z: diffZ,
      type: "heatmap",
      colorscale: "YlOrRd",
      zmin: 0,
      colorbar: { title: "|Δω_z|", thickness: 14 },
      hovertemplate: "x: %{x:.2f}<br>y: %{y:.2f}<br>|Δω_z|: %{z:.4f}<extra></extra>",
    },
  ];

  const trendChartData = [
    {
      name: "Reference CFD (Nektar++)",
      x: vorticityData.temporalTrend.map((pt) => `t=${pt.time.toFixed(1)} (#${pt.index})`),
      y: vorticityData.temporalTrend.map((pt) => pt.maxAbsOmegaRef),
      type: "scatter",
      mode: "lines+markers",
      line: { color: "#64748b", width: 2.5 },
      marker: { size: 8, color: "#64748b" },
    },
    {
      name: "PINN Prediction (L-BFGS)",
      x: vorticityData.temporalTrend.map((pt) => `t=${pt.time.toFixed(1)} (#${pt.index})`),
      y: vorticityData.temporalTrend.map((pt) => pt.maxAbsOmegaPinn),
      type: "scatter",
      mode: "lines+markers",
      line: { color: "#2563eb", width: 2.5 },
      marker: { size: 8, color: "#2563eb" },
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-slate-50/70 p-5">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Wake Dynamics &amp; Vorticity Explorer (ω_z)
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Interactive 2D spanwise vorticity comparison between Reference Nektar++ CFD and the
            L-BFGS fine-tuned PINN across reserved evaluation snapshots.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {vorticityData.snapshots.map((s, idx) => {
            const tag =
              s.index === 0
                ? "Start"
                : s.index === 199
                ? "End"
                : s.index === 100
                ? "Mid"
                : "Interior";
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
          label="Reference Max |ω_z|"
          value={snap.maxAbsOmegaRef.toFixed(4)}
          subtext={`Snapshot #${snap.index} (Nektar++ CFD)`}
        />
        <MetricCard
          label="PINN Max |ω_z|"
          value={snap.maxAbsOmegaPinn.toFixed(4)}
          subtext={`Checkpoint: ${vorticityData.checkpoint}`}
          accent
        />
        <MetricCard
          label="Vorticity Rel. L2 Error"
          value={snap.relL2Omega.toFixed(4)}
          subtext="||ω_PINN - ω_Ref||_2 / ||ω_Ref||_2"
          accent
        />
        <MetricCard
          label="Verified Wake Grid"
          value={`${nx} × ${ny}`}
          subtext={`x ∈ [${x[0].toFixed(1)}, ${x[x.length - 1].toFixed(1)}], y ∈ [${y[0].toFixed(1)}, ${y[y.length - 1].toFixed(1)}]`}
        />
      </section>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-900">
              Reference CFD Vorticity — Snapshot #{snap.index} (t = {snap.time.toFixed(1)})
            </h3>
            <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
              Ground Truth (Nektar++)
            </span>
          </div>
          <PlotlyChart
            data={refHeatmapData}
            layout={{
              ...heatmapLayoutBase,
              title: { text: "Reference ω_z = ∂v/∂x − ∂u/∂y", font: { size: 13 } },
            }}
          />
        </div>

        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-900">
              PINN Predicted Vorticity — Snapshot #{snap.index} (t = {snap.time.toFixed(1)})
            </h3>
            <span className="rounded-full bg-blue-50 px-2.5 py-0.5 text-xs font-medium text-blue-700">
              PINN Autograd (L-BFGS)
            </span>
          </div>
          <PlotlyChart
            data={pinnHeatmapData}
            layout={{
              ...heatmapLayoutBase,
              title: { text: "PINN ω_z = ∂v/∂x − ∂u/∂y", font: { size: 13 } },
            }}
          />
        </div>
      </section>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="mb-2 text-sm font-semibold text-slate-900">
            Absolute Vorticity Error |ω_Ref − ω_PINN| — Snapshot #{snap.index}
          </h3>
          <PlotlyChart
            data={errorHeatmapData}
            layout={{
              ...heatmapLayoutBase,
              title: { text: "Pointwise Absolute Error |Δω_z|", font: { size: 13 } },
            }}
          />
        </div>

        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="mb-2 text-sm font-semibold text-slate-900">
            Peak Vorticity Magnitude Across Reserved Snapshots
          </h3>
          <PlotlyChart
            data={trendChartData}
            layout={{
              height: 300,
              margin: { t: 36, r: 16, b: 64, l: 56 },
              yaxis: { title: "Max |ω_z|" },
              xaxis: { title: "Reserved Evaluation Snapshot" },
              legend: { orientation: "h", y: 1.14, x: 0 },
            }}
          />
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="text-sm font-semibold text-slate-900">
          Vortex Shedding &amp; Vorticity Formulation
        </h3>
        <div className="mt-3 grid grid-cols-1 gap-4 text-sm text-slate-600 md:grid-cols-2">
          <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-4">
            <p className="font-semibold text-slate-800">Spanwise Vorticity Equation</p>
            <p className="mt-1.5 font-mono text-xs text-blue-700">
              ω_z(x, y, t) = ∂v/∂x − ∂u/∂y
            </p>
            <p className="mt-2 leading-relaxed">
              Vorticity measures local fluid rotation. Positive values (red) indicate
              counter-clockwise rotation, while negative values (blue) indicate clockwise
              rotation in the wake behind the cylinder.
            </p>
          </div>
          <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-4">
            <p className="font-semibold text-slate-800">Kármán Vortex Street (Re = 100)</p>
            <p className="mt-1.5 leading-relaxed">
              At Reynolds number 100, alternating counter-rotating vortices shed periodically
              into the downstream wake (x ∈ [1, 8], y ∈ [−2, 2]). Reference vorticity is
              computed via second-order finite differences on the verified {nx} × {ny}{" "}
              Cartesian grid, whereas PINN vorticity is evaluated using exact PyTorch
              automatic differentiation from the streamfunction network.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
