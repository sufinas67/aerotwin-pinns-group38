import React, { useEffect, useRef, useState } from "react";
import Plotly from "plotly.js-dist-min";

// DEMO temperature field, to be replaced by PINN predictions.
// Hotter towards the tip and leading edge, warming over time.
function demoTemperature([x, y, z], t) {
  return 400 + 450 * (z / 3) * (1 - Math.exp(-t / 4)) + 60 * Math.max(0, -x);
}

export default function Blade3D() {
  const plot = useRef(null);
  const [mesh, setMesh] = useState(null);
  const [error, setError] = useState("");
  const [time, setTime] = useState(10);

  useEffect(() => {
    fetch("/blade.json")
      .then((r) => r.json())
      .then(setMesh)
      .catch(() => setError("blade.json not found. Run collocation.py first."));
  }, []);

  useEffect(() => {
    if (!mesh) return;
    const column = (rows, k) => rows.map((row) => row[k]);
    Plotly.react(
      plot.current,
      [{
        type: "mesh3d",
        x: column(mesh.vertices, 0),
        y: column(mesh.vertices, 1),
        z: column(mesh.vertices, 2),
        i: column(mesh.faces, 0),
        j: column(mesh.faces, 1),
        k: column(mesh.faces, 2),
        intensity: mesh.vertices.map((v) => demoTemperature(v, time)),
        colorscale: "Jet",
        cmin: 400,
        cmax: 900,
        colorbar: { title: { text: "°C (demo)" } },
      }],
      {
        height: 520,
        margin: { l: 0, r: 0, t: 0, b: 0 },
        paper_bgcolor: "transparent",
        font: { color: "#cbd5e1" },
        scene: { aspectmode: "data" },
        uirevision: "keep-camera",
      },
      { responsive: true }
    );
  }, [mesh, time]);

  useEffect(() => {
    const node = plot.current;
    return () => Plotly.purge(node);
  }, []);

  return (
    <div>
      <h2>Turbine Blade Heatmap (demo data)</h2>
      {error && <p>{error}</p>}
      <div ref={plot} />
      <label>
        Time: {time.toFixed(1)} s
        <input type="range" min="0" max="10" step="0.5" value={time}
          onChange={(e) => setTime(Number(e.target.value))} />
      </label>
    </div>
  );
}
