
import React, { useEffect, useMemo, useState } from "react";

const API_BASE = "http://127.0.0.1:8000";

const ROTOR_BLADE_COUNT = 24;
const TIMES = Array.from({ length: 21 }, (_, i) => i * 0.5);
const HIGHLIGHTED_BLADE = 6;

const BLADE_PATH =
  "M-9 -52C-30 -95 -22 -140 6 -168L30 -163C8 -128 6 -92 12 -52Z";

// Normalized temperature colour scale.
const COLOR_STOPS = [
  [0, [30, 64, 175]],
  [0.25, [6, 182, 212]],
  [0.5, [52, 211, 153]],
  [0.7, [250, 204, 21]],
  [0.85, [249, 115, 22]],
  [1, [220, 38, 38]],
];

// Convert a normalized temperature (0–1) into an RGB colour.
function temperatureColor(value) {
  const normalized = Math.max(0, Math.min(1, value));

  let next = COLOR_STOPS.findIndex(
    ([position]) => position >= normalized
  );

  if (next === -1) {
    next = COLOR_STOPS.length - 1;
  }

  if (next === 0) {
    return `rgb(${COLOR_STOPS[0][1].join(",")})`;
  }

  const [a, from] = COLOR_STOPS[next - 1];
  const [b, to] = COLOR_STOPS[next];

  const ratio = (normalized - a) / (b - a);

  const rgb = from.map((channel, index) =>
    Math.round(
      channel + (to[index] - channel) * ratio
    )
  );

  return `rgb(${rgb.join(",")})`;
}

// Convert the mesh temperatures into 40 root-to-tip colour bands.
// Mesh Z increases from the blade root towards its tip.
function spanProfile(vertices, temperatures, min = 300, max = 800, slices = 40) {
  if (
    !Array.isArray(vertices) ||
    !Array.isArray(temperatures) ||
    vertices.length !== temperatures.length ||
    vertices.length === 0
  ) return [];

  const valid = [];
  for (let i = 0; i < vertices.length; i += 1) {
    const z = Number(vertices[i]?.[2]);
    const temperature = Number(temperatures[i]);
    if (Number.isFinite(z) && Number.isFinite(temperature)) {
      valid.push({ z, temperature });
    }
  }
  if (!valid.length) return [];

  const zMin = Math.min(...valid.map((p) => p.z));
  const zMax = Math.max(...valid.map((p) => p.z));
  const span = zMax - zMin || 1;
  const sums = Array(slices).fill(0);
  const counts = Array(slices).fill(0);

  valid.forEach(({ z, temperature }) => {
    const index = Math.min(
      slices - 1,
      Math.max(0, Math.floor(((z - zMin) / span) * slices))
    );
    sums[index] += temperature;
    counts[index] += 1;
  });

  const range = max - min || 1;
  const values = sums.map((sum, i) =>
    counts[i] ? sum / counts[i] : null
  );

  // Fill any empty mesh bands from the nearest populated band.
  for (let i = 0; i < slices; i += 1) {
    if (values[i] !== null) continue;
    let nearest = -1;
    for (let distance = 1; distance < slices && nearest === -1; distance += 1) {
      if (i - distance >= 0 && values[i - distance] !== null) nearest = i - distance;
      else if (i + distance < slices && values[i + distance] !== null) nearest = i + distance;
    }
    values[i] = nearest >= 0 ? values[nearest] : min;
  }

  return values.map((temperature) =>
    temperatureColor((temperature - min) / range)
  );
}

function Rotor({ profile, time, peak }) {
  const clipId = `blade-temperature-clip-${String(time).replace(".", "-")}`;

  return (
    <svg
      viewBox="-220 -200 440 400"
      role="img"
      aria-label={`Turbine rotor. Highlighted blade shows predicted temperature, peak ${peak} degrees Celsius`}
      style={{ display: "block", width: "100%", maxHeight: 440 }}
    >
      <style>
        {`
          .rotor-spin { animation: rotor-spin 40s linear infinite; }
          @keyframes rotor-spin { to { transform: rotate(360deg); } }
          @media (prefers-reduced-motion: reduce) {
            .rotor-spin { animation: none; }
          }
        `}
      </style>

      <defs>
        <linearGradient id="rotor-cool" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0" stopColor="#67e8f9" />
          <stop offset="1" stopColor="#14306b" />
        </linearGradient>
        <clipPath id={clipId} clipPathUnits="userSpaceOnUse">
          <path d={BLADE_PATH} />
        </clipPath>
      </defs>

      <circle r="188" fill="none" stroke="#22d3ee" strokeWidth="8" strokeDasharray="2 10" opacity="0.45" />
      <circle r="177" fill="none" stroke="#22d3ee" opacity="0.6" />

      <g className="rotor-spin">
        {Array.from({ length: ROTOR_BLADE_COUNT }, (_, index) => {
          const rotation = (index * 360) / ROTOR_BLADE_COUNT;
          if (index !== HIGHLIGHTED_BLADE) {
            return (
              <path
                key={index}
                d={BLADE_PATH}
                transform={`rotate(${rotation})`}
                fill="url(#rotor-cool)"
                stroke="#67e8f9"
                strokeWidth="0.6"
              />
            );
          }

          const bandCount = 40;
          const bandHeight = 116 / bandCount;
          return (
            <g key={index} transform={`rotate(${rotation})`}>
              {/* Each band is individually coloured, then clipped to the blade. */}
              <g clipPath={`url(#${clipId})`}>
                {Array.from({ length: bandCount }, (_, band) => {
                  const color = profile[band] || "#1e40af";
                  const y = -52 - (band + 1) * bandHeight;
                  return (
                    <rect
                      key={band}
                      x="-40"
                      y={y - 0.25}
                      width="80"
                      height={bandHeight + 0.5}
                      fill={color}
                    />
                  );
                })}
              </g>
              <path
                d={BLADE_PATH}
                fill="none"
                stroke="#e0f2fe"
                strokeWidth="1.8"
              />
            </g>
          );
        })}
      </g>

      <circle r="56" fill="#0b1426" stroke="#22d3ee" strokeWidth="3" />
      <circle r="36" fill="none" stroke="#67e8f9" strokeDasharray="14 6" />
      <circle r="12" fill="#22d3ee" />

      <g fill="#93a7c4" fontSize="12" fontFamily="monospace">
        <text x="-215" y="-182">ROTOR VIEW</text>
        <text x="138" y="-182">{ROTOR_BLADE_COUNT} BLADES</text>
        <text x="-215" y="192">t = {time} s</text>
        <text x="112" y="192" fill="#fb7185">PEAK {peak} °C</text>
      </g>
    </svg>
  );
}

export default function Blade3D() {
  const [mesh, setMesh] = useState(null);
  const [error, setError] = useState("");
  const [predictionError, setPredictionError] = useState("");
  const [frames, setFrames] = useState([]);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);

  const time = TIMES[step];

  const ready = frames.length === TIMES.length;

  const temperatures = ready ? frames[step] : [];

  // Playback controls.
  useEffect(() => {
    if (!playing || !ready) return undefined;

    const timer = window.setInterval(() => {
      setStep((current) => {
        if (current >= TIMES.length - 1) {
          setPlaying(false);
          return current;
        }

        return current + 1;
      });
    }, 500);

    return () => window.clearInterval(timer);
  }, [playing, ready]);

  // Load turbine mesh.
  useEffect(() => {
    let cancelled = false;

    fetch("/blade.json")
      .then((response) => {
        if (!response.ok) {
          throw new Error("Could not load blade.json");
        }

        return response.json();
      })
      .then((data) => {
        if (cancelled) return;

        if (
          !Array.isArray(data.vertices) ||
          data.vertices.length === 0
        ) {
          throw new Error("Invalid blade mesh: vertices are missing");
        }

        setMesh(data);
        setError("");
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            `${err.message}. Check frontend/public/blade.json.`
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  // Request PINN predictions for every mesh vertex and time step.
  useEffect(() => {
    if (!mesh?.vertices?.length) return undefined;

    let cancelled = false;

    setFrames([]);
    setPredictionError("");

    async function loadPredictions() {
      const loadedFrames = [];

      for (const simulationTime of TIMES) {
        const points = mesh.vertices.map(
          ([x, y, z]) => [x, y, z, simulationTime]
        );

        const response = await fetch(
          `${API_BASE}/api/pinn/predict`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
            },
            body: JSON.stringify({ points }),
          }
        );

        const body = await response.json();

        if (!response.ok) {
          throw new Error(
            body.detail || "PINN prediction request failed"
          );
        }

        if (
          !Array.isArray(body.predictions_c) ||
          body.predictions_c.length !== mesh.vertices.length
        ) {
          throw new Error(
            "PINN returned an incomplete prediction"
          );
        }

        const validPredictions = body.predictions_c.every(
          (value) => Number.isFinite(Number(value))
        );

        if (!validPredictions) {
          throw new Error(
            "PINN returned invalid temperature values"
          );
        }

        if (cancelled) return;

        loadedFrames.push(
          body.predictions_c.map(Number)
        );
      }

      if (!cancelled) {
        setFrames(loadedFrames);
        setStep(0);
      }
    }

    loadPredictions().catch((err) => {
      if (!cancelled) {
        setPredictionError(
          `${err.message}. Check the backend and trained model.`
        );
      }
    });

    return () => {
      cancelled = true;
    };
  }, [mesh]);

  // Calculate temperature statistics for the current frame.
  const temperatureStats = useMemo(() => {
    if (
      !temperatures.length ||
      temperatures.length !== mesh?.vertices?.length
    ) {
      return null;
    }

    const max = Math.max(...temperatures);
    const min = Math.min(...temperatures);

    const average =
      temperatures.reduce((sum, value) => sum + value, 0) /
      temperatures.length;

    return {
      max: max.toFixed(1),
      min: min.toFixed(1),
      average: average.toFixed(1),
    };
  }, [mesh, temperatures]);

  // Build 40 explicit colour bands using the fixed physical scale (300–800 °C).
  const profile = useMemo(() => {
    if (!temperatures.length || !mesh?.vertices?.length) return [];
    return spanProfile(mesh.vertices, temperatures, 300, 800, 40);
  }, [mesh, temperatures]);

  // Play from the beginning if the animation has reached its end.
  function handlePlay() {
    if (step >= TIMES.length - 1) {
      setStep(0);
    }

    setPlaying((current) => !current);
  }

  function handleReset() {
    setPlaying(false);
    setStep(0);
  }

  return (
    <section className="blade-widget blade-rotor-only">
      <div className="blade-widget-heading">
        <div>
          <h2>
            24-blade turbine rotor · temperature map
          </h2>

          <p>
            One highlighted blade shows the PINN temperature
            from root to tip; colour follows the 300–800 °C scale.
          </p>
        </div>
      </div>

      {error ? (
        <div className="blade-empty-state">
          <span>3D mesh unavailable</span>
          <p>{error}</p>
        </div>
      ) : !mesh ? (
        <div className="blade-empty-state">
          <span className="loading-pulse" />
          Loading turbine rotor…
        </div>
      ) : predictionError ? (
        <div className="blade-empty-state">
          <span>PINN predictions unavailable</span>
          <p>{predictionError}</p>
        </div>
      ) : !ready ? (
        <div className="blade-empty-state">
          <span className="loading-pulse" />
          Loading PINN temperature map…
        </div>
      ) : (
        <>
          {temperatureStats && (
            <Rotor
              profile={profile}
              time={time.toFixed(1)}
              peak={temperatureStats.max}
            />
          )}

          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 10,
              margin: "8px 0",
              flexWrap: "wrap",
            }}
          >
            <button
              type="button"
              onClick={handlePlay}
              style={{
                minWidth: 84,
                padding: "8px 16px",
                borderRadius: 8,
                border: "1px solid #22d3ee",
                background: playing ? "#22d3ee" : "#12304a",
                color: playing ? "#06121f" : "#a5f3fc",
                font: "inherit",
                fontSize: 14,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              {playing ? "Pause" : "Play"}
            </button>

            <button
              type="button"
              onClick={handleReset}
              style={{
                padding: "8px 13px",
                borderRadius: 8,
                border: "1px solid #31506d",
                background: "#0b1426",
                color: "#c5d5e8",
                font: "inherit",
                fontSize: 14,
                cursor: "pointer",
              }}
            >
              Reset
            </button>

            <div
              style={{
                flex: 1,
                minWidth: 120,
                display: "grid",
                gap: 4,
              }}
            >
              <input
                type="range"
                min="0"
                max={TIMES.length - 1}
                step="1"
                value={step}
                aria-label="Simulation time from 0 to 10 seconds"
                aria-valuetext={`${time.toFixed(1)} seconds`}
                onChange={(event) => {
                  setPlaying(false);
                  setStep(Number(event.target.value));
                }}
                style={{
                  width: "100%",
                  accentColor: "#22d3ee",
                  cursor: "pointer",
                }}
              />

              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  color: "#93a7c4",
                  fontSize: 11,
                }}
              >
                <span>0 s</span>
                <span>10 s</span>
              </div>
            </div>

            <span
              style={{
                minWidth: 64,
                textAlign: "right",
                fontSize: 14,
                color: "#93a7c4",
                fontVariantNumeric: "tabular-nums",
              }}
            >
              t = {time.toFixed(1)} s
            </span>
          </div>

          {temperatureStats && (
            <div
              style={{
                display: "grid",
                gridTemplateColumns:
                  "repeat(3, minmax(0, 1fr))",
                gap: 10,
                marginTop: 12,
              }}
            >
              {[
                [
                  "Minimum",
                  temperatureStats.min,
                  "#60a5fa",
                ],
                [
                  "Average",
                  temperatureStats.average,
                  "#22d3ee",
                ],
                [
                  "Maximum",
                  temperatureStats.max,
                  "#fb7185",
                ],
              ].map(([label, value, color]) => (
                <div
                  key={label}
                  style={{
                    padding: "10px 12px",
                    borderRadius: 10,
                    background: "#0b1426",
                    border: "1px solid #1e4e6e",
                  }}
                >
                  <div
                    style={{
                      fontSize: 12,
                      color: "#93a7c4",
                    }}
                  >
                    {label}
                  </div>

                  <div
                    style={{
                      fontSize: 18,
                      fontWeight: 700,
                      color,
                    }}
                  >
                    {value} °C
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </section>
  );
}
