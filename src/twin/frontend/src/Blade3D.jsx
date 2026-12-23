import React, { useEffect, useMemo, useRef, useState } from "react";
import Plotly from "plotly.js-dist-min";

const API_BASE = "http://127.0.0.1:8000";
const VIEW_CAMERAS = {
  Iso: { eye: { x: 1.7, y: 1.7, z: 1.25 } },
  Top: { eye: { x: 0.05, y: 0.05, z: 2.8 } },
  Side: { eye: { x: 2.8, y: 0.05, z: 0.15 } },
};

export default function Blade3D() {
  const plot = useRef(null);
  const [mesh, setMesh] = useState(null);
  const [error, setError] = useState("");
  const [predictionError, setPredictionError] = useState("");
  const [temperatures, setTemperatures] = useState([]);
  const [time, setTime] = useState(5.5);
  const [playing, setPlaying] = useState(false);
  const [view, setView] = useState("Iso");
  const [loadingPrediction, setLoadingPrediction] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetch("/blade.json")
      .then((response) => {
        if (!response.ok) throw new Error("Could not load blade.json");
        return response.json();
      })
      .then((data) => { if (!cancelled) setMesh(data); })
      .catch(() => {
        if (!cancelled) setError("blade.json not found. Check frontend/public/blade.json.");
      });
    return () => { cancelled = true; };
  }, []);

  // Request actual trained PINN predictions for every mesh vertex at selected time.
  useEffect(() => {
    if (!mesh?.vertices?.length) return undefined;
    let cancelled = false;
    setLoadingPrediction(true);
    setPredictionError("");
    const points = mesh.vertices.map(([x, y, z]) => [x, y, z, time]);
    fetch(`${API_BASE}/api/pinn/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ points }),
    })
      .then(async (response) => {
        const body = await response.json();
        if (!response.ok) throw new Error(body.detail || "PINN prediction request failed");
        return body;
      })
      .then((body) => {
        if (!cancelled) setTemperatures(body.predictions_c || []);
      })
      .catch((err) => {
        if (!cancelled) {
          setTemperatures([]);
          setPredictionError(`${err.message}. Train the model with python train_pinn.py.`);
        }
      })
      .finally(() => { if (!cancelled) setLoadingPrediction(false); });
    return () => { cancelled = true; };
  }, [mesh, time]);

  const temperatureStats = useMemo(() => {
    if (!temperatures.length || temperatures.length !== mesh?.vertices?.length) return null;
    const max = Math.max(...temperatures);
    const min = Math.min(...temperatures);
    const average = temperatures.reduce((sum, value) => sum + value, 0) / temperatures.length;
    return { max: max.toFixed(1), min: min.toFixed(1), average: average.toFixed(1) };
  }, [mesh, temperatures]);

  useEffect(() => {
    if (!playing) return undefined;
    const timer = window.setInterval(() => {
      setTime((current) => current >= 10 ? 0 : Math.min(10, current + 0.25));
    }, 250);
    return () => window.clearInterval(timer);
  }, [playing]);

  useEffect(() => {
    if (!mesh || !plot.current || temperatures.length !== mesh.vertices.length) return;
    const column = (rows, index) => rows.map((row) => row[index]);
    const camera = VIEW_CAMERAS[view];
    const min = Math.min(...temperatures);
    const max = Math.max(...temperatures);
    Plotly.react(
      plot.current,
      [{
        type: "mesh3d",
        x: column(mesh.vertices, 0), y: column(mesh.vertices, 1), z: column(mesh.vertices, 2),
        i: column(mesh.faces, 0), j: column(mesh.faces, 1), k: column(mesh.faces, 2),
        intensity: temperatures, intensitymode: "vertex",
        colorscale: [[0,"#1e40af"],[0.25,"#06b6d4"],[0.5,"#34d399"],[0.7,"#facc15"],[0.85,"#f97316"],[1,"#dc2626"]],
        cmin: min, cmax: max === min ? min + 1 : max,
        colorbar: { title: { text: "°C", font: { color: "#aebbd0", size: 11 } }, tickfont: { color: "#aebbd0", size: 10 }, thickness: 12, len: 0.78, outlinewidth: 0 },
        flatshading: false,
        lighting: { ambient: 0.55, diffuse: 0.8, specular: 0.25, roughness: 0.65, fresnel: 0.15 },
        lightposition: { x: 100, y: 200, z: 300 },
        hovertemplate: "x: %{x:.3f}<br>y: %{y:.3f}<br>z: %{z:.3f}<br>PINN temperature: %{intensity:.1f} °C<extra></extra>",
        name: "PINN temperature prediction",
      }],
      {
        autosize: true, height: 385, margin: { l: 0, r: 8, t: 4, b: 0 },
        paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
        font: { color: "#aebbd0", family: "Inter, sans-serif" }, showlegend: false,
        scene: {
          bgcolor: "rgba(0,0,0,0)", aspectmode: "data",
          camera: { ...camera, up: { x: 0, y: 0, z: 1 } },
          xaxis: { title: "", color: "#75849c", gridcolor: "#26354b", zerolinecolor: "#26354b", showbackground: false },
          yaxis: { title: "", color: "#75849c", gridcolor: "#26354b", zerolinecolor: "#26354b", showbackground: false },
          zaxis: { title: "", color: "#75849c", gridcolor: "#26354b", zerolinecolor: "#26354b", showbackground: false },
        },
        uirevision: "aerotwin-blade-camera",
      },
      { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso3d","select3d","toImage"] }
    );
  }, [mesh, temperatures, view]);

  useEffect(() => {
    const node = plot.current;
    const resize = () => { if (node) Plotly.Plots.resize(node); };
    window.addEventListener("resize", resize);
    return () => { window.removeEventListener("resize", resize); if (node) Plotly.purge(node); };
  }, []);

  return (
    <section className="blade-widget">
      <div className="blade-widget-heading">
        <div>
          <h2>Turbine blade PINN heatmap</h2>
          <p>Trained model temperature prediction · {mesh?.vertices?.length?.toLocaleString?.() || "—"} mesh vertices</p>
        </div>
        <div className="blade-view-switch" aria-label="Turbine camera view">
          {Object.keys(VIEW_CAMERAS).map((name) => (
            <button key={name} className={view === name ? "active" : ""} onClick={() => setView(name)}>{name}</button>
          ))}
        </div>
      </div>
      {error ? <div className="blade-empty-state"><span>3D mesh unavailable</span><p>{error}</p></div>
      : !mesh ? <div className="blade-empty-state"><span className="loading-pulse" /> Loading turbine mesh…</div>
      : predictionError ? <div className="blade-empty-state"><span>PINN predictions unavailable</span><p>{predictionError}</p></div>
      : loadingPrediction || temperatures.length !== mesh.vertices.length
        ? <div className="blade-empty-state"><span className="loading-pulse" /> Requesting trained PINN predictions…</div>
        : <>
          <div className="blade-plot-wrap">
            <div ref={plot} className="blade-plot" />
            {temperatureStats && <div className="blade-hotspot"><span className="hotspot-ring" /><span>Peak temperature {temperatureStats.max} °C</span></div>}
          </div>
          <div className="blade-timeline">
            <button className="blade-play-button" onClick={() => setPlaying((value) => !value)} aria-label={playing ? "Pause simulation" : "Play simulation"}>{playing ? "Ⅱ" : "▶"}</button>
            <label htmlFor="blade-time">Time</label>
            <input id="blade-time" type="range" min="0" max="10" step="0.1" value={time} onChange={(event) => setTime(Number(event.target.value))}/>
            <strong>t = {time.toFixed(1)} s</strong>
          </div>
          <div className="blade-stats-strip">
            <div><span>Maximum</span><strong className="blade-stat-hot">{temperatureStats?.max} °C</strong></div>
            <div><span>Minimum</span><strong>{temperatureStats?.min} °C</strong></div>
            <div><span>Average</span><strong>{temperatureStats?.average} °C</strong></div>
            <div><span>Data source</span><strong className="blade-demo-label">Trained PINN</strong></div>
          </div>
        </>}
    </section>
  );
}
