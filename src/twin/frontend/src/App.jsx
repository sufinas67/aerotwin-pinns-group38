
import React, { useEffect, useRef, useState } from "react";
import {
  LayoutDashboard,
  Brain,
  Activity,
  Bell,
  ChartLine,
  Settings,
  Menu,
  X,
  Plane,
  Thermometer,
  Gauge,
  Waves,
  AlertTriangle,
  CheckCircle,
  Clock,
  ShieldAlert,
} from "lucide-react";
import Blade3D from "./Blade3D";

// FastAPI backend. Keep the backend running at http://127.0.0.1:8000.
const API_BASE_URL = "http://127.0.0.1:8000";

async function apiGet(endpoint) {
  const response = await fetch(`${API_BASE_URL}${endpoint}`);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed: ${response.status}`);
  }
  return data;
}

async function apiPost(endpoint, payload) {
  const response = await fetch(`${API_BASE_URL}${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed: ${response.status}`);
  }
  return data;
}

function findBackendSensor(sensorCollection, sensorName) {
  if (!sensorCollection) return null;
  const key = sensorName.toLowerCase();
  if (Array.isArray(sensorCollection)) {
    return sensorCollection.find(
      (item) => String(item.sensor || item.name || "").toLowerCase() === key
    ) || null;
  }
  return sensorCollection[key] || sensorCollection[sensorName] || null;
}


// ======================================================
// 1. NAVIGATION
// ======================================================

const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Model Comparison", icon: Brain },
  { name: "Sensor Monitoring", icon: Activity },
  { name: "Alarms", icon: Bell },
  { name: "Loss Analysis", icon: ChartLine },
];

// ======================================================
// 2. SENSOR CONFIGURATION
// ======================================================

const sensorConfig = [
  {
    name: "Temperature",
    unit: "°C",
    icon: Thermometer,
    warning: 800,
    critical: 900,
    min: 650,
    max: 950,
    initial: 750,
    color: "#f59e0b",
  },
  {
    name: "Pressure",
    unit: "bar",
    icon: Gauge,
    warning: 15,
    critical: 20,
    min: 8,
    max: 23,
    initial: 12,
    color: "#38bdf8",
  },
  {
    name: "Vibration",
    unit: "mm/s",
    icon: Waves,
    warning: 5,
    critical: 8,
    min: 2,
    max: 10,
    initial: 3.5,
    color: "#a78bfa",
  },
];

// ======================================================
// 3. COMMON FUNCTIONS
// ======================================================

function getStatus(value, warning, critical) {
  if (value >= critical) return "CRITICAL";
  if (value >= warning) return "WARNING";
  return "NORMAL";
}

function calculateTotalLoss(
  dataLoss,
  physicsLoss,
  boundaryLoss,
  dataWeight,
  physicsWeight,
  boundaryWeight
) {
  return Number(
    (
      dataWeight * dataLoss +
      physicsWeight * physicsLoss +
      boundaryWeight * boundaryLoss
    ).toFixed(6)
  );
}

// ======================================================
// 4. SENSOR CHART
// ======================================================

function SensorChart({ values, color, min, max }) {
  const width = 600;
  const height = 150;

  const points = values.map((value, index) => {
    const x =
      (index / Math.max(values.length - 1, 1)) * width;

    const y =
      height - ((value - min) / (max - min)) * height;

    return `${x},${Math.max(5, Math.min(height - 5, y))}`;
  });

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="sensor-chart"
    >
      {[0, 1, 2, 3].map((line) => (
        <line
          key={line}
          x1="0"
          y1={line * 45 + 7}
          x2={width}
          y2={line * 45 + 7}
          stroke="#253247"
          strokeDasharray="5 5"
        />
      ))}

      <polyline
        points={points.join(" ")}
        fill="none"
        stroke={color}
        strokeWidth="3"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
    </svg>
  );
}

// ======================================================
// 5. SENSOR MONITORING PAGE
// ======================================================

function MonitoringPage({ readings, history, lastUpdated, backendMonitoring }) {
  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">
            REAL-TIME SENSOR INTELLIGENCE
          </p>
          <h1>Sensor Monitoring</h1>
          <p>
            Monitor temperature, pressure and vibration sensor readings.
          </p>
        </div>

        <div className="demo-badge">
          <span className="status-dot"></span>
          SIMULATION ACTIVE
        </div>
      </section>

      <div className="monitor-info">
        <div>
          <span className="status-dot"></span>
          Simulated sensor stream running
        </div>
        <span>Last update: {lastUpdated}</span>
      </div>

      <section className="sensor-grid">
        {sensorConfig.map((sensor) => {
          const value = readings[sensor.name];

          const backendSensor = findBackendSensor(
            backendMonitoring?.sensors,
            sensor.name
          );
          const status = String(
            backendSensor?.status ||
            getStatus(value, sensor.warning, sensor.critical)
          ).toUpperCase();

          const Icon = sensor.icon;

          return (
            <article className="sensor-card" key={sensor.name}>
              <div className="sensor-card-heading">
                <div
                  className="sensor-icon"
                  style={{ color: sensor.color }}
                >
                  <Icon size={22} />
                </div>

                <span
                  className={`status-pill ${status.toLowerCase()}`}
                >
                  {status}
                </span>
              </div>

              <p className="sensor-name">{sensor.name}</p>

              <div className="sensor-reading">
                {value.toFixed(1)}
                <span>{sensor.unit}</span>
              </div>

              <div className="sensor-limits">
                Warning: {sensor.warning} {sensor.unit}
                <br />
                Critical: {sensor.critical} {sensor.unit}
              </div>

              <div className="sensor-chart-container">
                <SensorChart
                  values={history[sensor.name]}
                  color={sensor.color}
                  min={sensor.min}
                  max={sensor.max}
                />
              </div>

              <p className="chart-caption">
                Recent sensor readings
              </p>
            </article>
          );
        })}
      </section>

      <section className="monitor-summary">
        <h2>Sensor Health Summary</h2>

        <div className="summary-grid">
          {["NORMAL", "WARNING", "CRITICAL"].map((status) => {
            const count = sensorConfig.filter((sensor) => {
              return (
                getStatus(
                  readings[sensor.name],
                  sensor.warning,
                  sensor.critical
                ) === status
              );
            }).length;

            return (
              <div className="summary-item" key={status}>
                <span
                  className={`summary-dot ${status.toLowerCase()}`}
                />
                <span>{status}</span>
                <strong>{count}</strong>
              </div>
            );
          })}
        </div>
      </section>
    </>
  );
}

// ======================================================
// 6. ALARM PAGE
// ======================================================

function AlarmPage({ readings, alarmHistory, backendAlarms }) {
  const activeAlarms = Array.isArray(backendAlarms?.alarms)
    ? backendAlarms.alarms.map((alarm) => {
        const sensorConfigItem = sensorConfig.find(
          (item) => item.name.toLowerCase() === String(alarm.sensor).toLowerCase()
        );
        const status = String(alarm.level || alarm.status || "WARNING").toUpperCase();
        return {
          sensor: sensorConfigItem?.name || alarm.sensor,
          value: Number(alarm.value),
          unit: alarm.unit || sensorConfigItem?.unit || "",
          status,
          threshold:
            status === "CRITICAL"
              ? sensorConfigItem?.critical
              : sensorConfigItem?.warning,
          message: alarm.message,
        };
      })
    : sensorConfig
        .map((sensor) => {
          const value = readings[sensor.name];
          const status = getStatus(value, sensor.warning, sensor.critical);
          return {
            sensor: sensor.name,
            value,
            unit: sensor.unit,
            status,
            threshold: status === "CRITICAL" ? sensor.critical : sensor.warning,
          };
        })
        .filter((alarm) => alarm.status !== "NORMAL");

  const criticalCount = activeAlarms.filter(
    (alarm) => alarm.status === "CRITICAL"
  ).length;

  const warningCount = activeAlarms.filter(
    (alarm) => alarm.status === "WARNING"
  ).length;

  const normalCount =
    sensorConfig.length - activeAlarms.length;

  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">
            SYSTEM SAFETY & ALERT MANAGEMENT
          </p>
          <h1>Alarm Center</h1>
          <p>
            Monitor sensor threshold violations and alarm history.
          </p>
        </div>

        <div className="demo-badge">
          <span className="status-dot"></span>
          DEMO MODE
        </div>
      </section>

      <section className="alarm-stats">
        <div className="alarm-stat">
          <div className="alarm-stat-icon critical-icon">
            <ShieldAlert size={21} />
          </div>
          <div>
            <span>Critical Alerts</span>
            <h2>{criticalCount}</h2>
          </div>
        </div>

        <div className="alarm-stat">
          <div className="alarm-stat-icon warning-icon">
            <AlertTriangle size={21} />
          </div>
          <div>
            <span>Warnings</span>
            <h2>{warningCount}</h2>
          </div>
        </div>

        <div className="alarm-stat">
          <div className="alarm-stat-icon normal-icon">
            <CheckCircle size={21} />
          </div>
          <div>
            <span>Normal Sensors</span>
            <h2>{normalCount}</h2>
          </div>
        </div>
      </section>

      <section className="alarm-section">
        <div className="section-heading">
          <div>
            <h2>Active Alarms</h2>
            <p>Current sensor threshold violations</p>
          </div>

          <span className="alarm-count">
            {activeAlarms.length} Active
          </span>
        </div>

        {activeAlarms.length === 0 ? (
          <div className="empty-alarms">
            <CheckCircle size={35} />
            <h3>All Sensors Normal</h3>
            <p>No active threshold violations detected.</p>
          </div>
        ) : (
          <div className="alarm-list">
            {activeAlarms.map((alarm) => (
              <div className="alarm-row" key={alarm.sensor}>
                <div
                  className={`alarm-symbol ${alarm.status.toLowerCase()}`}
                >
                  <AlertTriangle size={20} />
                </div>

                <div className="alarm-details">
                  <strong>
                    {alarm.sensor} Threshold Exceeded
                  </strong>

                  <span>
                    Current reading: {alarm.value.toFixed(1)}{" "}
                    {alarm.unit}
                  </span>

                  <span>
                    {alarm.status === "CRITICAL"
                      ? "Critical threshold"
                      : "Warning threshold"}
                    : {alarm.threshold} {alarm.unit}
                  </span>
                </div>

                <span
                  className={`status-pill ${alarm.status.toLowerCase()}`}
                >
                  {alarm.status}
                </span>
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="alarm-section">
        <div className="section-heading">
          <div>
            <h2>Alarm History</h2>
            <p>Recorded sensor status changes during this session</p>
          </div>

          <Clock size={19} color="#94a3b8" />
        </div>

        {alarmHistory.length === 0 ? (
          <div className="empty-alarms">
            <Clock size={30} />
            <h3>No Alarm Events Yet</h3>
            <p>
              Events will appear when a sensor crosses a threshold.
            </p>
          </div>
        ) : (
          <div className="history-table-wrapper">
            <table className="history-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Sensor</th>
                  <th>Reading</th>
                  <th>Event</th>
                </tr>
              </thead>

              <tbody>
                {alarmHistory.map((event) => (
                  <tr key={event.id}>
                    <td>{event.time}</td>
                    <td>{event.sensor}</td>
                    <td>
                      {event.value} {event.unit}
                    </td>
                    <td>
                      <span
                        className={`status-pill ${event.status.toLowerCase()}`}
                      >
                        {event.status === "NORMAL"
                          ? "RESOLVED"
                          : event.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}

// ======================================================
// 7. MODEL COMPARISON PAGE
// ======================================================

function ComparisonPage() {
  const [comparisonData, setComparisonData] = useState(null);
  const [comparisonError, setComparisonError] = useState("");

  useEffect(() => {
    let cancelled = false;
    apiPost("/api/comparison", {
      actual: [100, 120, 140, 160, 180],
      pinn_predictions: [101, 119, 141, 159, 181],
      nn_predictions: [110, 115, 150, 170, 190],
    })
      .then((data) => {
        if (!cancelled) {
          setComparisonData(data);
          setComparisonError("");
        }
      })
      .catch((error) => {
        if (!cancelled) setComparisonError(error.message);
      });
    return () => { cancelled = true; };
  }, []);
  // Values are returned by FastAPI using the sample arrays above.
  const pinn = {
    mae: comparisonData?.PINN?.MAE ?? 1.0,
    rmse: comparisonData?.PINN?.RMSE ?? 1.0,
    r2: comparisonData?.PINN?.R2 ?? 0.9988,
  };

  const plainMetrics = comparisonData?.Plain_NN || {};
  const plain = {
    mae: plainMetrics.MAE ?? 9.0,
    rmse: plainMetrics.RMSE ?? 9.2195,
    r2: plainMetrics.R2 ?? 0.8938,
  };

  const metrics = [
    {
      name: "MAE",
      description: "Mean Absolute Error",
      pinn: pinn.mae,
      plain: plain.mae,
      max: 10,
      better: "Lower is better",
    },
    {
      name: "RMSE",
      description: "Root Mean Squared Error",
      pinn: pinn.rmse,
      plain: plain.rmse,
      max: 10,
      better: "Lower is better",
    },
    {
      name: "R² Score",
      description: "Coefficient of Determination",
      pinn: pinn.r2,
      plain: plain.r2,
      max: 1,
      better: "Closer to 1 is better",
    },
  ];

  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">
            MODEL PERFORMANCE INTELLIGENCE
          </p>
          <h1>PINN vs Neural Network</h1>
          <p>
            Evaluate physics-informed and plain neural network models.
          </p>
        </div>

        <div className="demo-badge">
          ILLUSTRATIVE DEMO
        </div>
      </section>

      {comparisonError ? (
        <p className="monitor-info">Backend unavailable: {comparisonError}. Showing illustrative fallback values.</p>
      ) : (
        <p className="monitor-info">
          {comparisonData ? `Backend result: ${comparisonData.better_model || "received"}` : "Loading comparison from backend..."}
        </p>
      )}

      <section className="comparison-model-grid">
        <div className="comparison-model-card pinn-card">
          <div className="comparison-model-icon">
            <Brain size={24} />
          </div>
          <span>MODEL 01</span>
          <h2>Physics-Informed Neural Network</h2>
          <p>PINN</p>
          <div className="model-result">
            <CheckCircle size={17} />
            Better demo metrics
          </div>
        </div>

        <div className="comparison-model-card plain-card">
          <div className="comparison-model-icon">
            <Activity size={24} />
          </div>
          <span>MODEL 02</span>
          <h2>Plain Neural Network</h2>
          <p>
            Standard neural network without physics constraints
          </p>
          <div className="model-result neutral-result">
            Baseline model
          </div>
        </div>
      </section>

      <section className="comparison-section">
        <div className="section-heading">
          <div>
            <h2>Performance Metrics</h2>
            <p>Side-by-side model evaluation</p>
          </div>
          <ChartLine size={21} color="#60a5fa" />
        </div>

        <div className="comparison-metric-grid">
          {metrics.map((metric) => (
            <div
              className="comparison-metric-card"
              key={metric.name}
            >
              <h3>{metric.name}</h3>
              <p>{metric.description}</p>

              <div className="metric-values">
                <div>
                  <span>PINN</span>
                  <strong>{metric.pinn.toFixed(4)}</strong>
                </div>

                <div>
                  <span>Plain NN</span>
                  <strong>{metric.plain.toFixed(4)}</strong>
                </div>
              </div>

              <div className="metric-bars">
                <div className="metric-bar-row">
                  <span>PINN</span>
                  <div className="metric-bar-track">
                    <div
                      className="metric-bar pinn-bar"
                      style={{
                        width: `${Math.min(
                          100,
                          (metric.pinn / metric.max) * 100
                        )}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="metric-bar-row">
                  <span>Plain</span>
                  <div className="metric-bar-track">
                    <div
                      className="metric-bar plain-bar"
                      style={{
                        width: `${Math.min(
                          100,
                          (metric.plain / metric.max) * 100
                        )}%`,
                      }}
                    />
                  </div>
                </div>
              </div>

              <small>{metric.better}</small>
            </div>
          ))}
        </div>
      </section>

      <section className="comparison-section">
        <div className="section-heading">
          <div>
            <h2>Detailed Comparison</h2>
            <p>Evaluation results for both models</p>
          </div>
        </div>

        <div className="history-table-wrapper">
          <table className="history-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>PINN</th>
                <th>Plain Neural Network</th>
                <th>Preferred</th>
              </tr>
            </thead>

            <tbody>
              <tr>
                <td>MAE</td>
                <td>{pinn.mae.toFixed(4)}</td>
                <td>{plain.mae.toFixed(4)}</td>
                <td>{comparisonData?.better_model || "PINN"}</td>
              </tr>
              <tr>
                <td>RMSE</td>
                <td>{pinn.rmse.toFixed(4)}</td>
                <td>{plain.rmse.toFixed(4)}</td>
                <td>{comparisonData?.better_model || "PINN"}</td>
              </tr>
              <tr>
                <td>R² Score</td>
                <td>{pinn.r2.toFixed(4)}</td>
                <td>{plain.r2.toFixed(4)}</td>
                <td>{comparisonData?.better_model || "PINN"}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="comparison-result">
        <div className="result-icon">
          <CheckCircle size={26} />
        </div>

        <div>
          <p className="eyebrow">DEMO RESULT</p>
          <h2>PINN performs better in this example</h2>
          <p>
            The illustrative PINN results have lower MAE and RMSE
            and a higher R² score. Actual performance must be
            evaluated using trained models and test data.
          </p>
        </div>
      </section>
    </>
  );
}

// ======================================================
// 8. LOSS ANALYSIS PAGE
// ======================================================

function LossAnalysisPage() {
  const [backendExperimentData, setBackendExperimentData] = useState(null);
  const [backendCustomResults, setBackendCustomResults] = useState(null);
  const [lossApiError, setLossApiError] = useState("");
  // Same three demonstration experiments as loss_analysis.py.
  const experiments = [
    {
      name: "Experiment A",
      data_loss: 0.2,
      physics_loss: 0.8,
      boundary_loss: 0.1,
      data_weight: 1.0,
      physics_weight: 1.0,
      boundary_weight: 1.0,
    },
    {
      name: "Experiment B",
      data_loss: 0.15,
      physics_loss: 0.3,
      boundary_loss: 0.08,
      data_weight: 1.0,
      physics_weight: 2.0,
      boundary_weight: 1.0,
    },
    {
      name: "Experiment C",
      data_loss: 0.25,
      physics_loss: 0.2,
      boundary_loss: 0.05,
      data_weight: 1.0,
      physics_weight: 0.5,
      boundary_weight: 1.0,
    },
  ];

  useEffect(() => {
    let cancelled = false;
    apiPost("/api/loss/analyze", { experiments })
      .then((data) => {
        if (!cancelled) {
          setBackendExperimentData(data);
          setLossApiError("");
        }
      })
      .catch((error) => {
        if (!cancelled) setLossApiError(error.message);
      });
    return () => { cancelled = true; };
  }, []);

  const [weights, setWeights] = useState({
    data: 1.0,
    physics: 1.0,
    boundary: 1.0,
  });

  useEffect(() => {
    let cancelled = false;
    Promise.all(
      experiments.map((experiment) =>
        apiPost("/api/loss/calculate", {
          data_loss: experiment.data_loss,
          physics_loss: experiment.physics_loss,
          boundary_loss: experiment.boundary_loss,
          data_weight: weights.data,
          physics_weight: weights.physics,
          boundary_weight: weights.boundary,
        })
      )
    )
      .then((responses) => {
        if (!cancelled) setBackendCustomResults(responses);
      })
      .catch((error) => {
        if (!cancelled) setLossApiError(error.message);
      });
    return () => { cancelled = true; };
  }, [weights]);

  // Original experiment results use their own configured weights.
  const results = experiments.map((experiment, index) => {
    const apiExperiment = backendExperimentData?.experiments?.[index];
    return {
      ...experiment,
      total_loss:
        apiExperiment?.total_loss ??
        calculateTotalLoss(
          experiment.data_loss,
          experiment.physics_loss,
          experiment.boundary_loss,
          experiment.data_weight,
          experiment.physics_weight,
          experiment.boundary_weight
        ),
    };
  });

  const bestExperiment = results.reduce((best, current) =>
    current.total_loss < best.total_loss ? current : best
  );

  // Custom results use the values selected with the sliders.
  const customResults = experiments.map((experiment, index) => ({
    ...experiment,
    total_loss:
      backendCustomResults?.[index]?.total_loss ??
      calculateTotalLoss(
        experiment.data_loss,
        experiment.physics_loss,
        experiment.boundary_loss,
        weights.data,
        weights.physics,
        weights.boundary
      ),
  }));

  const customBest = customResults.reduce((best, current) =>
    current.total_loss < best.total_loss ? current : best
  );

  function updateWeight(name, value) {
    setWeights((previous) => ({
      ...previous,
      [name]: Number(value),
    }));
  }

  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">
            PHYSICS-INFORMED MODEL INTELLIGENCE
          </p>
          <h1>Loss Weighting Analysis</h1>
          <p>
            Explore how data, physics and boundary loss weights
            affect the total PINN loss.
          </p>
        </div>

        <div className="demo-badge">
          ILLUSTRATIVE DEMO
        </div>
      </section>

      <p className="monitor-info">
        {lossApiError
          ? `Backend unavailable: ${lossApiError}. Local fallback calculations are shown.`
          : backendExperimentData
            ? `Backend analysis connected · Best experiment: ${backendExperimentData.best_experiment || "received"}`
            : "Loading loss analysis from backend..."}
      </p>

      {/* LOSS FORMULA */}

      <section className="loss-formula-card">
        <p className="eyebrow">WEIGHTED LOSS FUNCTION</p>

        <h2>
          L<sub>total</sub> = w<sub>d</sub>L<sub>data</sub> +
          w<sub>p</sub>L<sub>physics</sub> +
          w<sub>b</sub>L<sub>boundary</sub>
        </h2>

        <p>
          Each weight controls the contribution of its corresponding
          loss component to the total loss.
        </p>
      </section>

      {/* WEIGHT CONTROLS */}

      <section className="loss-section">
        <div className="section-heading">
          <div>
            <h2>Adjust Loss Weights</h2>
            <p>
              Change the weights to explore different configurations.
            </p>
          </div>
        </div>

        <div className="weight-controls">
          <div className="weight-control">
            <div className="weight-label">
              <label>Data Loss Weight</label>
              <strong>{weights.data.toFixed(1)}</strong>
            </div>

            <input
              type="range"
              min="0"
              max="5"
              step="0.1"
              value={weights.data}
              onChange={(event) =>
                updateWeight("data", event.target.value)
              }
            />

            <small>Controls data-fitting contribution.</small>
          </div>

          <div className="weight-control">
            <div className="weight-label">
              <label>Physics Loss Weight</label>
              <strong>{weights.physics.toFixed(1)}</strong>
            </div>

            <input
              type="range"
              min="0"
              max="5"
              step="0.1"
              value={weights.physics}
              onChange={(event) =>
                updateWeight("physics", event.target.value)
              }
            />

            <small>Controls physics-equation contribution.</small>
          </div>

          <div className="weight-control">
            <div className="weight-label">
              <label>Boundary Loss Weight</label>
              <strong>{weights.boundary.toFixed(1)}</strong>
            </div>

            <input
              type="range"
              min="0"
              max="5"
              step="0.1"
              value={weights.boundary}
              onChange={(event) =>
                updateWeight("boundary", event.target.value)
              }
            />

            <small>Controls boundary-condition contribution.</small>
          </div>
        </div>

        <button
          className="reset-weight-button"
          onClick={() =>
            setWeights({
              data: 1.0,
              physics: 1.0,
              boundary: 1.0,
            })
          }
        >
          Reset weights
        </button>
      </section>

      {/* CUSTOM WEIGHT RESULTS */}

      <section className="loss-section">
        <div className="section-heading">
          <div>
            <h2>Custom Weight Results</h2>
            <p>Calculated using your selected weights.</p>
          </div>
        </div>

        <div className="custom-loss-grid">
          <div className="custom-loss-card">
            <span>Data Weight</span>
            <h2>{weights.data.toFixed(1)}</h2>
          </div>

          <div className="custom-loss-card">
            <span>Physics Weight</span>
            <h2>{weights.physics.toFixed(1)}</h2>
          </div>

          <div className="custom-loss-card">
            <span>Boundary Weight</span>
            <h2>{weights.boundary.toFixed(1)}</h2>
          </div>
        </div>

        <div className="custom-best-card">
          <div>
            <p className="eyebrow">
              LOWEST CUSTOM WEIGHTED LOSS
            </p>

            <h2>{customBest.name}</h2>

            <p>
              Among the three demonstration experiments
            </p>
          </div>

          <div className="custom-best-value">
            {customBest.total_loss.toFixed(6)}
          </div>
        </div>

        <div className="history-table-wrapper">
          <table className="history-table">
            <thead>
              <tr>
                <th>Experiment</th>
                <th>Custom Total Loss</th>
              </tr>
            </thead>

            <tbody>
              {customResults.map((experiment) => (
                <tr key={experiment.name}>
                  <td>{experiment.name}</td>
                  <td>{experiment.total_loss.toFixed(6)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* ORIGINAL EXPERIMENT COMPARISON */}

      <section className="loss-section">
        <div className="section-heading">
          <div>
            <h2>Experiment Comparison</h2>
            <p>
              Original experiment configurations from loss_analysis.py.
            </p>
          </div>
        </div>

        <div className="experiment-grid">
          {results.map((experiment) => (
            <div
              className="experiment-card"
              key={experiment.name}
            >
              <div className="experiment-heading">
                <h3>{experiment.name}</h3>

                {experiment.name === bestExperiment.name && (
                  <span className="best-experiment-badge">
                    Lowest loss
                  </span>
                )}
              </div>

              <div className="experiment-value">
                {experiment.total_loss.toFixed(6)}
              </div>

              <p className="experiment-caption">
                Total weighted loss
              </p>

              <div className="experiment-breakdown">
                <div>
                  <span>Data loss</span>
                  <strong>
                    {experiment.data_loss.toFixed(3)}
                  </strong>
                </div>

                <div>
                  <span>Physics loss</span>
                  <strong>
                    {experiment.physics_loss.toFixed(3)}
                  </strong>
                </div>

                <div>
                  <span>Boundary loss</span>
                  <strong>
                    {experiment.boundary_loss.toFixed(3)}
                  </strong>
                </div>
              </div>

              <div className="experiment-weights">
                <span>Weights:</span>{" "}
                D {experiment.data_weight} ·
                P {experiment.physics_weight} ·
                B {experiment.boundary_weight}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* LOSS CHART */}

      <section className="loss-section">
        <div className="section-heading">
          <div>
            <h2>Weighted Loss Comparison</h2>
            <p>Original experiment total loss values.</p>
          </div>
        </div>

        <div className="loss-chart">
          {results.map((experiment) => (
            <div
              className="loss-chart-row"
              key={experiment.name}
            >
              <span>{experiment.name}</span>

              <div className="loss-chart-track">
                <div
                  className={`loss-chart-bar ${
                    experiment.name === bestExperiment.name
                      ? "best-loss-bar"
                      : ""
                  }`}
                  style={{
                    width: `${
                      (experiment.total_loss /
                        Math.max(
                          ...results.map((item) => item.total_loss),
                          0.001
                        )) *
                      100
                    }%`,
                  }}
                />
              </div>

              <strong>
                {experiment.total_loss.toFixed(4)}
              </strong>
            </div>
          ))}
        </div>
      </section>

      {/* RESULT SUMMARY */}

      <section className="loss-result">
        <CheckCircle size={25} />

        <div>
          <p className="eyebrow">ORIGINAL EXPERIMENT RESULT</p>

          <h2>
            {bestExperiment.name} has the lowest weighted loss
          </h2>

          <p>
            Lowest total loss:{" "}
            {bestExperiment.total_loss.toFixed(6)}.
            This identifies the lowest value under the selected
            weighted-loss objective. It does not by itself prove
            better physical accuracy or generalization.
          </p>
        </div>
      </section>
    </>
  );
}

// ======================================================
// 9. MAIN APPLICATION
// ======================================================

function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [sidebarOpen, setSidebarOpen] = useState(true);

  // Sensor readings
  const [readings, setReadings] = useState({
    Temperature: 750,
    Pressure: 12,
    Vibration: 3.5,
  });

  // Sensor chart history
  const [history, setHistory] = useState({
    Temperature: Array(20).fill(750),
    Pressure: Array(20).fill(12),
    Vibration: Array(20).fill(3.5),
  });

  const [lastUpdated, setLastUpdated] = useState("--");

  // Alarm event history
  const [alarmHistory, setAlarmHistory] = useState([]);

  const [backendStatus, setBackendStatus] = useState("checking");
  const [backendMonitoring, setBackendMonitoring] = useState(null);
  const [backendAlarms, setBackendAlarms] = useState(null);
  const [backendError, setBackendError] = useState("");

  // Track previous sensor status to avoid duplicate events
  const previousStatuses = useRef({
    Temperature: "NORMAL",
    Pressure: "NORMAL",
    Vibration: "NORMAL",
  });

  // ====================================================
  // SENSOR SIMULATION
  // ====================================================

  useEffect(() => {
    const interval = setInterval(() => {
      setReadings((previous) => {
        const next = {
          Temperature: Math.max(
            650,
            Math.min(
              950,
              previous.Temperature +
                (Math.random() - 0.48) * 35
            )
          ),

          Pressure: Math.max(
            8,
            Math.min(
              23,
              previous.Pressure +
                (Math.random() - 0.48) * 1.5
            )
          ),

          Vibration: Math.max(
            2,
            Math.min(
              10,
              previous.Vibration +
                (Math.random() - 0.48) * 0.8
            )
          ),
        };

        setHistory((oldHistory) => ({
          Temperature: [
            ...oldHistory.Temperature.slice(1),
            next.Temperature,
          ],

          Pressure: [
            ...oldHistory.Pressure.slice(1),
            next.Pressure,
          ],

          Vibration: [
            ...oldHistory.Vibration.slice(1),
            next.Vibration,
          ],
        }));

        setLastUpdated(new Date().toLocaleTimeString());

        return next;
      });
    }, 2000);

    return () => clearInterval(interval);
  }, []);

  // ====================================================
  // FASTAPI CONNECTION + SENSOR API UPDATES
  // ====================================================

  useEffect(() => {
    let cancelled = false;
    apiGet("/api/health")
      .then(() => {
        if (!cancelled) {
          setBackendStatus("online");
          setBackendError("");
        }
      })
      .catch((error) => {
        if (!cancelled) {
          setBackendStatus("offline");
          setBackendError(error.message);
        }
      });
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const payload = {
      readings: {
        temperature: readings.Temperature,
        pressure: readings.Pressure,
        vibration: readings.Vibration,
      },
    };

    Promise.all([
      apiPost("/api/monitoring", payload),
      apiPost("/api/alarms", payload),
    ])
      .then(([monitoringData, alarmData]) => {
        if (!cancelled) {
          setBackendMonitoring(monitoringData);
          setBackendAlarms(alarmData);
          setBackendStatus("online");
          setBackendError("");
        }
      })
      .catch((error) => {
        if (!cancelled) {
          setBackendStatus("offline");
          setBackendError(error.message);
        }
      });

    return () => { cancelled = true; };
  }, [readings]);

  // ====================================================
  // AUTOMATIC ALARM DETECTION
  // ====================================================

  useEffect(() => {
    sensorConfig.forEach((sensor) => {
      const value = readings[sensor.name];

      const currentStatus = getStatus(
        value,
        sensor.warning,
        sensor.critical
      );

      const previousStatus =
        previousStatuses.current[sensor.name];

      if (currentStatus !== previousStatus) {
        previousStatuses.current[sensor.name] = currentStatus;

        const event = {
          id: `${Date.now()}-${sensor.name}-${currentStatus}`,
          sensor: sensor.name,
          value: value.toFixed(1),
          unit: sensor.unit,
          status: currentStatus,
          time: new Date().toLocaleTimeString(),
        };

        setAlarmHistory((oldHistory) =>
          [event, ...oldHistory].slice(0, 50)
        );
      }
    });
  }, [readings]);

  // ====================================================
  // PAGE SELECTION
  // ====================================================

  const isLossAnalysis = activePage === "Loss Analysis";
  const isComparison = activePage === "Model Comparison";
  const isMonitoring = activePage === "Sensor Monitoring";
  const isAlarms = activePage === "Alarms";

  // ====================================================
  // MAIN UI
  // ====================================================

  return (
    <div className="app-shell">

      {/* SIDEBAR */}

      <aside
        className={`sidebar ${
          sidebarOpen ? "" : "sidebar-closed"
        }`}
      >
        <div className="sidebar-brand">
          <div className="brand-icon">
            <Plane size={22} />
          </div>

          {sidebarOpen && (
            <div>
              <h2>AeroTwin</h2>
              <span>Digital Twin Platform</span>
            </div>
          )}
        </div>

        <div className="nav-heading">
          {sidebarOpen ? "WORKSPACE" : ""}
        </div>

        <nav className="navigation">
          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.name}
                className={`nav-item ${
                  activePage === item.name ? "active" : ""
                }`}
                onClick={() => setActivePage(item.name)}
                title={item.name}
              >
                <Icon size={19} />
                {sidebarOpen && <span>{item.name}</span>}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <button className="nav-item" title="Settings">
            <Settings size={19} />
            {sidebarOpen && <span>Settings</span>}
          </button>

          {sidebarOpen && (
            <div className="team-label">
              <span className="status-dot"></span>
              Group 38 · Online
            </div>
          )}
        </div>
      </aside>

      {/* MAIN AREA */}

      <main className="main-area">
        <header className="topbar">
          <button
            className="menu-button"
            onClick={() => setSidebarOpen(!sidebarOpen)}
            aria-label="Toggle sidebar"
          >
            {sidebarOpen ? (
              <X size={20} />
            ) : (
              <Menu size={20} />
            )}
          </button>

          <div className="breadcrumb">
            <span>AeroTwin</span>
            <span>/</span>
            <strong>{activePage}</strong>
          </div>

          <div className="system-status" title={backendError}>
            <span className="status-dot"></span>
            Backend {backendStatus === "checking" ? "Checking..." : backendStatus === "online" ? "Connected" : "Offline"}
          </div>
        </header>

        <div className="page-content">

          {/* LOSS ANALYSIS */}

          {isLossAnalysis ? (
            <LossAnalysisPage />

          /* MODEL COMPARISON */

          ) : isComparison ? (
            <ComparisonPage />

          /* SENSOR MONITORING */

          ) : isMonitoring ? (
            <MonitoringPage
              readings={readings}
              history={history}
              lastUpdated={lastUpdated}
              backendMonitoring={backendMonitoring}
            />

          /* ALARMS */

          ) : isAlarms ? (
            <AlarmPage
              readings={readings}
              alarmHistory={alarmHistory}
              backendAlarms={backendAlarms}
            />

          /* OVERVIEW */

          ) : (
            <>
              <section className="page-heading">
                <div>
                  <p className="eyebrow">
                    AEROSPACE INTELLIGENCE PLATFORM
                  </p>

                  <h1>Digital Twin Dashboard</h1>

                  <p>
                    Monitor model performance, sensor health and
                    simulation experiments in one place.
                  </p>
                </div>

                <div className="demo-badge">
                  DEMO MODE
                </div>
              </section>

              <section className="metric-grid">
                <div className="metric-card">
                  <span>Model Status</span>
                  <h2>Ready</h2>
                  <small>PINN / Neural Network</small>
                </div>

                <div className="metric-card">
                  <span>Sensor Channels</span>
                  <h2>03</h2>
                  <small>
                    Temperature, pressure, vibration
                  </small>
                </div>

                <div className="metric-card">
                  <span>Active Alarms</span>
                  <h2>
                    {
                      sensorConfig.filter((sensor) => {
                        return (
                          getStatus(
                            readings[sensor.name],
                            sensor.warning,
                            sensor.critical
                          ) !== "NORMAL"
                        );
                      }).length
                    }
                  </h2>
                  <small>Current threshold violations</small>
                </div>

                <div className="metric-card">
                  <span>Experiments</span>
                  <h2>03</h2>
                  <small>Illustrative loss experiments</small>
                </div>
              </section>

              <section className="welcome-panel">
                <div style={{ width: "100%" }}><Blade3D /></div>
              </section>

              <section className="welcome-panel">
                <div>
                  <p className="eyebrow">
                    DIGITAL TWIN WORKSPACE
                  </p>

                  <h2>Welcome to AeroTwin</h2>

                  <p>
                    Select a module from the sidebar to explore
                    model comparison, sensor monitoring, alarms
                    and loss analysis.
                  </p>
                </div>

                <div className="welcome-symbol">✦</div>
              </section>
            </>
          )}

          <footer>
            AeroTwin · Group 38 · Digital Twin Module
          </footer>
        </div>
      </main>
    </div>
  );
}

export default App;
