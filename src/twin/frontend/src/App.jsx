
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
  { name: "Team Integration", icon: Activity },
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

function MonitoringPage({ readings, history, lastUpdated, backendMonitoring, backendStatus, onRefresh }) {
  const [selectedSensor, setSelectedSensor] = useState("Temperature");
  const [windowSize, setWindowSize] = useState("Last 40 s");

  const selectedConfig =
    sensorConfig.find((sensor) => sensor.name === selectedSensor) || sensorConfig[0];
  const selectedValues = history[selectedSensor] || [];
  const sampleCount = windowSize === "Last 10 s" ? 5 : windowSize === "Last 20 s" ? 10 : 20;
  const chartValues = selectedValues.slice(-sampleCount);
  const chartWidth = 760;
  const chartHeight = 190;
  const padX = 12;
  const padY = 12;
  const range = Math.max(selectedConfig.max - selectedConfig.min, 1);
  const pointFor = (value, index) => {
    const x = padX + (index / Math.max(chartValues.length - 1, 1)) * (chartWidth - padX * 2);
    const y = chartHeight - padY - ((value - selectedConfig.min) / range) * (chartHeight - padY * 2);
    return `${x},${Math.max(padY, Math.min(chartHeight - padY, y))}`;
  };
  const linePoints = chartValues.map(pointFor).join(" ");
  const areaPoints = `${padX},${chartHeight - padY} ${linePoints} ${chartWidth - padX},${chartHeight - padY}`;
  const yFor = (value) =>
    chartHeight - padY - ((value - selectedConfig.min) / range) * (chartHeight - padY * 2);

  const statusFor = (sensor) => {
    const backendSensor = findBackendSensor(backendMonitoring?.sensors, sensor.name);
    return String(
      backendSensor?.status || getStatus(readings[sensor.name], sensor.warning, sensor.critical)
    ).toUpperCase();
  };

  const counts = ["NORMAL", "WARNING", "CRITICAL"].reduce((result, status) => {
    result[status] = sensorConfig.filter((sensor) => statusFor(sensor) === status).length;
    return result;
  }, { NORMAL: 0, WARNING: 0, CRITICAL: 0 });

  const recentRows = Array.from({ length: Math.min(5, ...sensorConfig.map((sensor) => history[sensor.name]?.length || 0)) }, (_, rowIndex) => {
    const offset = 5 - rowIndex;
    const index = Math.max(0, (history.Temperature?.length || 0) - offset);
    const row = {
      Temperature: history.Temperature?.[index] ?? readings.Temperature,
      Pressure: history.Pressure?.[index] ?? readings.Pressure,
      Vibration: history.Vibration?.[index] ?? readings.Vibration,
    };
    const rowStatus = sensorConfig.reduce((worst, sensor) => {
      const current = getStatus(row[sensor.name], sensor.warning, sensor.critical);
      const rank = { NORMAL: 0, WARNING: 1, CRITICAL: 2 };
      return rank[current] > rank[worst] ? current : worst;
    }, "NORMAL");
    return { ...row, status: rowStatus, label: rowIndex === 4 ? "Latest" : `${(4 - rowIndex) * 2}s ago` };
  });

  const refreshReadout = () => {
    onRefresh?.();
  };

  return (
    <div className="sensor-page">
      <section className="sensor-page-heading">
        <div>
          <p className="sensor-eyebrow">REAL-TIME SENSOR INTELLIGENCE</p>
          <h1>Sensor Monitoring</h1>
          <p>Monitor temperature, pressure and vibration sensor readings in real time.</p>
        </div>
        <div className="sensor-heading-status">
          <span className="sensor-demo-chip">Demo mode</span>
          <span className={`sensor-backend-state ${backendStatus === "online" ? "online" : "offline"}`}><i />{backendStatus === "online" ? "Backend connected" : backendStatus === "checking" ? "Connecting to backend" : "Backend offline"}</span>
        </div>
      </section>

      <div className="sensor-stream-bar">
        <span><i />Simulated sensor stream running</span>
        <span className="sensor-update-time"><Clock size={15} />Last update: {lastUpdated}</span>
        <button type="button" onClick={refreshReadout} aria-label="Refresh sensor display" title="Refresh sensor display">
          <Activity size={18} />
        </button>
      </div>

      <section className="sensor-live-cards">
        {sensorConfig.map((sensor) => {
          const value = readings[sensor.name];
          const status = statusFor(sensor);
          const Icon = sensor.icon;
          const values = history[sensor.name] || [];
          return (
            <button
              type="button"
              className={`sensor-live-card ${sensor.name.toLowerCase()} ${selectedSensor === sensor.name ? "selected" : ""}`}
              key={sensor.name}
              onClick={() => setSelectedSensor(sensor.name)}
            >
              <div className="sensor-live-icon"><Icon size={25} /></div>
              <div className="sensor-live-main">
                <div className="sensor-live-title">{sensor.name}</div>
                <div className={`sensor-live-value ${status.toLowerCase()}`}>
                  {Number(value).toFixed(1)} <small>{sensor.unit}</small>
                </div>
                <div className="sensor-live-thresholds">
                  Thresholds: {sensor.warning} {sensor.unit} / {sensor.critical} {sensor.unit}
                </div>
              </div>
              <span className={`status-pill ${status.toLowerCase()}`}>{status}</span>
              <div className="sensor-mini-trend">
                <SensorChart values={values.slice(-18)} color={sensor.color} min={sensor.min} max={sensor.max} />
              </div>
            </button>
          );
        })}
      </section>

      <div className="sensor-dashboard-grid">
        <div className="sensor-main-column">
          <section className="sensor-panel sensor-trend-panel">
            <div className="sensor-panel-heading">
              <div className="sensor-panel-title">
                <span className="sensor-panel-icon"><ChartLine size={22} /></span>
                <div><h2>Sensor Trends</h2><p>Real-time variation of sensor readings.</p></div>
              </div>
              <div className="sensor-chart-controls">
                <div className="sensor-tabs">
                  {sensorConfig.map((sensor) => (
                    <button
                      type="button"
                      key={sensor.name}
                      className={selectedSensor === sensor.name ? "active" : ""}
                      onClick={() => setSelectedSensor(sensor.name)}
                    >{sensor.name}</button>
                  ))}
                </div>
                <select value={windowSize} onChange={(event) => setWindowSize(event.target.value)} aria-label="Chart time range">
                  <option>Last 40 s</option>
                  <option>Last 20 s</option>
                  <option>Last 10 s</option>
                </select>
              </div>
            </div>

            <div className="sensor-chart-plot">
              <div className="sensor-chart-axis-title">{selectedConfig.name} ({selectedConfig.unit})</div>
              <svg viewBox={`0 0 ${chartWidth} ${chartHeight}`} role="img" aria-label={`${selectedConfig.name} sensor trend chart`}>
                {[0, 1, 2, 3].map((line) => {
                  const y = 12 + line * 55;
                  return <line key={line} x1="12" y1={y} x2={chartWidth - 12} y2={y} className="sensor-gridline" />;
                })}
                <line x1="12" x2={chartWidth - 12} y1={yFor(selectedConfig.warning)} y2={yFor(selectedConfig.warning)} className="sensor-warning-line" />
                <line x1="12" x2={chartWidth - 12} y1={yFor(selectedConfig.critical)} y2={yFor(selectedConfig.critical)} className="sensor-critical-line" />
                <polygon points={areaPoints} fill={selectedConfig.color} opacity="0.15" />
                <polyline points={linePoints} fill="none" stroke={selectedConfig.color} strokeWidth="3.5" strokeLinecap="round" strokeLinejoin="round" />
                {chartValues.length > 0 && <circle cx={Number(linePoints.split(" ").at(-1).split(",")[0])} cy={Number(linePoints.split(" ").at(-1).split(",")[1])} r="5" fill={selectedConfig.color} stroke="#071326" strokeWidth="3" />}
              </svg>
              <div className="sensor-chart-xlabels"><span>0 s</span><span>10 s</span><span>20 s</span><span>30 s</span><span>40 s</span></div>
            </div>
            <div className="sensor-chart-legend">
              <span><i style={{ background: selectedConfig.color }} />{selectedConfig.name}</span>
              <span><i className="warning-key" />Warning ({selectedConfig.warning} {selectedConfig.unit})</span>
              <span><i className="critical-key" />Critical ({selectedConfig.critical} {selectedConfig.unit})</span>
            </div>
          </section>

          <section className="sensor-panel sensor-readings-panel">
            <div className="sensor-panel-heading">
              <div className="sensor-panel-title">
                <span className="sensor-panel-icon"><LayoutDashboard size={21} /></span>
                <div><h2>Recent Sensor Readings</h2><p>Latest 5 readings from the sensor stream.</p></div>
              </div>
              <span className="sensor-view-label">LIVE STREAM <i /></span>
            </div>
            <div className="sensor-table-wrap">
              <table className="sensor-readings-table">
                <thead><tr><th>Time</th><th>Temperature (°C)</th><th>Pressure (bar)</th><th>Vibration (mm/s)</th><th>Status</th></tr></thead>
                <tbody>
                  {recentRows.map((row, index) => (
                    <tr key={`${row.label}-${index}`}>
                      <td>{row.label}</td>
                      <td className={getStatus(row.Temperature, 800, 900).toLowerCase()}>{row.Temperature.toFixed(1)}</td>
                      <td className={getStatus(row.Pressure, 15, 20).toLowerCase()}>{row.Pressure.toFixed(1)}</td>
                      <td className={getStatus(row.Vibration, 5, 8).toLowerCase()}>{row.Vibration.toFixed(1)}</td>
                      <td><span className={`status-pill ${row.status.toLowerCase()}`}>{row.status}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>

        <aside className="sensor-side-column">
          <section className="sensor-panel sensor-health-panel">
            <div className="sensor-panel-title">
              <span className="sensor-panel-icon"><Activity size={21} /></span>
              <div><h2>Sensor Health Summary</h2><p>Current status across all channels.</p></div>
            </div>
            <div className="sensor-health-content">
              <div className="sensor-donut" style={{ "--normal": counts.NORMAL, "--warning": counts.WARNING, "--critical": counts.CRITICAL }}>
                <div><strong>{counts.NORMAL}/3</strong><span>Normal</span></div>
              </div>
              <div className="sensor-health-legend">
                <div><i className="normal" /><span>Normal</span><strong>{counts.NORMAL}</strong></div>
                <div><i className="warning" /><span>Warning</span><strong>{counts.WARNING}</strong></div>
                <div><i className="critical" /><span>Critical</span><strong>{counts.CRITICAL}</strong></div>
              </div>
            </div>
          </section>

          <section className="sensor-panel sensor-threshold-panel">
            <div className="sensor-panel-title">
              <span className="sensor-panel-icon"><Settings size={21} /></span>
              <div><h2>Threshold Configuration</h2><p>Configured alert limits</p></div>
            </div>
            <div className="sensor-threshold-table-wrap">
              <table className="sensor-threshold-table">
                <thead><tr><th>Sensor</th><th>Warning Limit</th><th>Critical Limit</th></tr></thead>
                <tbody>
                  {sensorConfig.map((sensor) => {
                    const Icon = sensor.icon;
                    return <tr key={sensor.name}>
                      <td><Icon size={18} style={{ color: sensor.color }} />{sensor.name}</td>
                      <td><span className="threshold-warning">{sensor.warning} {sensor.unit}</span></td>
                      <td><span className="threshold-critical">{sensor.critical} {sensor.unit}</span></td>
                    </tr>;
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}

// ======================================================
// 6. ALARM PAGE
// ======================================================

function AlarmPage({ readings, alarmHistory, backendAlarms, backendStatus, lastUpdated, onRefresh }) {
  const [acknowledged, setAcknowledged] = useState([]);
  const [clearedResolved, setClearedResolved] = useState(false);

  const activeAlarms = Array.isArray(backendAlarms?.alarms)
    ? backendAlarms.alarms.map((alarm) => {
        const config = sensorConfig.find(
          (item) => item.name.toLowerCase() === String(alarm.sensor).toLowerCase()
        );
        const status = String(alarm.level || alarm.status || "WARNING").toUpperCase();
        return {
          id: `${config?.name || alarm.sensor}-${status}`,
          sensor: config?.name || alarm.sensor,
          value: Number(alarm.value),
          unit: alarm.unit || config?.unit || "",
          status,
          threshold: status === "CRITICAL" ? config?.critical : config?.warning,
          time: lastUpdated || new Date().toLocaleTimeString(),
        };
      })
    : sensorConfig
        .map((sensor) => {
          const value = readings[sensor.name];
          const status = getStatus(value, sensor.warning, sensor.critical);
          return {
            id: `${sensor.name}-${status}`,
            sensor: sensor.name,
            value,
            unit: sensor.unit,
            status,
            threshold: status === "CRITICAL" ? sensor.critical : sensor.warning,
            time: lastUpdated || new Date().toLocaleTimeString(),
          };
        })
        .filter((alarm) => alarm.status !== "NORMAL");

  const criticalCount = activeAlarms.filter((alarm) => alarm.status === "CRITICAL").length;
  const warningCount = activeAlarms.filter((alarm) => alarm.status === "WARNING").length;
  const acknowledgedCount = activeAlarms.filter((alarm) => acknowledged.includes(alarm.id)).length;
  const activeCount = activeAlarms.length - acknowledgedCount;
  const normalCount = Math.max(0, sensorConfig.length - activeAlarms.length);

  const recentEvents = (alarmHistory || [])
    .filter((event) => !clearedResolved || event.status !== "NORMAL")
    .slice(0, 8);

  const timelineEvents = (alarmHistory || []).slice(0, 18).reverse();
  const timelineBars = timelineEvents.map((event, index) => ({
    ...event,
    x: 34 + (index / Math.max(timelineEvents.length - 1, 1)) * 670,
    height: event.status === "CRITICAL" ? 42 : event.status === "WARNING" ? 25 : 12,
  }));

  const acknowledgeOne = (id) => {
    setAcknowledged((current) => current.includes(id) ? current : [...current, id]);
  };

  const acknowledgeAll = () => {
    setAcknowledged((current) => [...new Set([...current, ...activeAlarms.map((alarm) => alarm.id)])]);
  };

  const clearResolved = () => setClearedResolved(true);

  const exportAlarmLog = () => {
    const rows = [
      ["Time", "Sensor", "Value", "Unit", "Status"],
      ...(alarmHistory || []).map((event) => [event.time, event.sensor, event.value, event.unit, event.status]),
    ];
    const csv = rows.map((row) => row.map((cell) => `"${String(cell ?? "").replace(/"/g, '""')}"`).join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "aerotwin-alarm-log.csv";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="alarm-v2">
      <section className="alarm-v2-heading">
        <div>
          <p className="alarm-v2-eyebrow">REAL-TIME ALERT MANAGEMENT</p>
          <h1>Alarms</h1>
          <p>Monitor, track and manage sensor alerts and threshold violations in real time.</p>
        </div>
        <div className="alarm-v2-status">
          <span className="alarm-v2-demo">Demo mode</span>
          <span className={`alarm-v2-connected ${backendStatus === "online" ? "is-online" : "is-offline"}`}>
            <i />{backendStatus === "online" ? "Backend connected" : backendStatus === "checking" ? "Connecting..." : "Backend offline"}
          </span>
        </div>
      </section>

      <div className="alarm-v2-stream">
        <span><i />Alarm monitoring active</span>
        <span className="alarm-v2-last"><Clock size={15} />Last update: {lastUpdated || "Waiting for readings"}</span>
        <button type="button" onClick={onRefresh} aria-label="Refresh alarm display" title="Refresh alarm display"><Activity size={18} /></button>
      </div>

      <section className="alarm-v2-stat-grid">
        <article className="alarm-v2-stat total"><span className="alarm-v2-stat-icon"><Bell size={25} /></span><div><h3>Total Alarms</h3><strong>{activeAlarms.length}</strong><p>Current threshold alerts</p></div><Bell className="alarm-v2-watermark" size={70} /></article>
        <article className="alarm-v2-stat acknowledged"><span className="alarm-v2-stat-icon"><CheckCircle size={25} /></span><div><h3>Acknowledged</h3><strong>{acknowledgedCount}</strong><p>Reviewed alerts</p></div><CheckCircle className="alarm-v2-watermark" size={70} /></article>
        <article className="alarm-v2-stat warning"><span className="alarm-v2-stat-icon"><AlertTriangle size={25} /></span><div><h3>Warning</h3><strong>{warningCount}</strong><p>Warning threshold exceeded</p></div><AlertTriangle className="alarm-v2-watermark" size={70} /></article>
        <article className="alarm-v2-stat critical"><span className="alarm-v2-stat-icon"><ShieldAlert size={25} /></span><div><h3>Critical</h3><strong>{criticalCount}</strong><p>Requires immediate attention</p></div><ShieldAlert className="alarm-v2-watermark" size={70} /></article>
      </section>

      <section className="alarm-v2-middle">
        <article className="alarm-v2-panel alarm-v2-timeline">
          <div className="alarm-v2-panel-heading">
            <div><span className="alarm-v2-panel-icon"><ChartLine size={22} /></span><div><h2>Alarm Timeline</h2><p>Recorded sensor status changes during this session.</p></div></div>
            <div className="alarm-v2-legend"><span><i className="warning" />Warning</span><span><i className="critical" />Critical</span></div>
          </div>
          <div className="alarm-v2-chart">
            <div className="alarm-v2-ylabels"><span>4</span><span>3</span><span>2</span><span>1</span><span>0</span></div>
            <svg viewBox="0 0 720 170" role="img" aria-label="Alarm event timeline">
              {[18, 52, 86, 120, 154].map((y) => <line key={y} x1="20" y1={y} x2="705" y2={y} />)}
              {timelineBars.map((event, index) => <rect key={event.id || `${event.sensor}-${index}`} x={event.x} y={154 - event.height} width="13" height={event.height} rx="2" className={event.status === "CRITICAL" ? "critical" : event.status === "WARNING" ? "warning" : "normal"} />)}
            </svg>
          </div>
          <div className="alarm-v2-xlabels"><span>Earlier</span><span>Session activity</span><span>Latest</span></div>
        </article>

        <article className="alarm-v2-panel alarm-v2-distribution">
          <div className="alarm-v2-panel-heading"><div><span className="alarm-v2-panel-icon"><Activity size={22} /></span><div><h2>Alarm Distribution</h2><p>Current sensor status breakdown.</p></div></div></div>
          <div className="alarm-v2-distribution-content">
            <div className="alarm-v2-donut" style={{ "--critical-share": activeAlarms.length ? (criticalCount / activeAlarms.length) * 100 : 0, "--warning-share": activeAlarms.length ? (warningCount / activeAlarms.length) * 100 : 0 }}><div><strong>{activeAlarms.length}</strong><span>Total</span></div></div>
            <div className="alarm-v2-distribution-legend">
              <div><i className="normal" /><span>Normal</span><strong>{normalCount}</strong></div>
              <div><i className="warning" /><span>Warning</span><strong>{warningCount}</strong></div>
              <div><i className="critical" /><span>Critical</span><strong>{criticalCount}</strong></div>
            </div>
          </div>
        </article>
      </section>

      <section className="alarm-v2-bottom">
        <article className="alarm-v2-panel alarm-v2-recent">
          <div className="alarm-v2-panel-heading">
            <div><span className="alarm-v2-panel-icon"><LayoutDashboard size={21} /></span><div><h2>Recent Alarms</h2><p>Latest sensor events and current threshold violations.</p></div></div>
            <span className="alarm-v2-live-label">LIVE MONITORING <i /></span>
          </div>
          <div className="alarm-v2-table-wrap">
            <table className="alarm-v2-table">
              <thead><tr><th>Time</th><th>Sensor</th><th>Value</th><th>Threshold</th><th>Severity</th><th>Status</th><th>Action</th></tr></thead>
              <tbody>
                {activeAlarms.length ? activeAlarms.map((alarm) => {
                  const isAcknowledged = acknowledged.includes(alarm.id);
                  const SensorIcon = sensorConfig.find((sensor) => sensor.name === alarm.sensor)?.icon || AlertTriangle;
                  return <tr key={alarm.id}>
                    <td>{alarm.time}</td>
                    <td><span className="alarm-v2-sensor-name"><SensorIcon size={17} />{alarm.sensor}</span></td>
                    <td className={alarm.status.toLowerCase()}>{Number(alarm.value).toFixed(1)} {alarm.unit}</td>
                    <td>{">"} {alarm.threshold} {alarm.unit}</td>
                    <td><span className={`alarm-v2-severity ${alarm.status.toLowerCase()}`}>{alarm.status}</span></td>
                    <td><span className={`alarm-v2-state ${isAcknowledged ? "acknowledged" : "active"}`}><i />{isAcknowledged ? "Acknowledged" : "Active"}</span></td>
                    <td><button className="alarm-v2-ack" type="button" disabled={isAcknowledged} onClick={() => acknowledgeOne(alarm.id)}>{isAcknowledged ? "Acknowledged" : "Acknowledge"}</button></td>
                  </tr>;
                }) : <tr><td colSpan="7" className="alarm-v2-empty">No active alarms. All sensor readings are within configured limits.</td></tr>}
              </tbody>
            </table>
          </div>
          <div className="alarm-v2-history-heading"><strong>Recent event history</strong><span>{recentEvents.length} events</span></div>
          {recentEvents.length ? <div className="alarm-v2-event-list">{recentEvents.slice(0, 4).map((event) => <div key={event.id}><span>{event.time}</span><strong>{event.sensor}</strong><span className={`alarm-v2-severity ${event.status === "NORMAL" ? "normal" : event.status.toLowerCase()}`}>{event.status === "NORMAL" ? "RESOLVED" : event.status}</span></div>)}</div> : <p className="alarm-v2-no-events">No recorded alarm events yet.</p>}
        </article>

        <aside className="alarm-v2-panel alarm-v2-actions">
          <div className="alarm-v2-panel-heading"><div><span className="alarm-v2-panel-icon"><Settings size={21} /></span><div><h2>Response Actions</h2><p>Quick alarm management actions.</p></div></div></div>
          <button type="button" className="alarm-v2-action-primary" onClick={acknowledgeAll} disabled={!activeCount}><CheckCircle size={19} />Acknowledge All</button>
          <button type="button" className="alarm-v2-action-secondary" onClick={clearResolved}><ShieldAlert size={19} />Clear Resolved</button>
          <button type="button" className="alarm-v2-action-secondary" onClick={exportAlarmLog}><Activity size={19} />Export Alarm Log</button>
          <div className="alarm-v2-action-note">Acknowledgements are tracked in this dashboard session. Alarm detection continues to run from the existing sensor and FastAPI data.</div>
        </aside>
      </section>
    </div>
  );
}

// ======================================================
// 7. MODEL COMPARISON PAGE
// ======================================================

function ComparisonPage() {
  const [comparisonData, setComparisonData] = useState(null);
  const [comparisonError, setComparisonError] = useState("");
  const [view, setView] = useState("Overall");

  // These are the sample test vectors currently accepted by comparison.py.
  // Replace them with predictions from the trained models when available.
  const actual = [100,  120, 140, 160, 180];
  const pinnPredictions = [101, 119, 141, 159, 181];
  const nnPredictions = [110, 115, 150, 170, 190];

  useEffect(() => {
    let cancelled = false;
    apiPost("/api/comparison", {
      actual,
      pinn_predictions: pinnPredictions,
      nn_predictions: nnPredictions,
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

  const pinn = {
    mae: Number(comparisonData?.PINN?.MAE ?? 1),
    rmse: Number(comparisonData?.PINN?.RMSE ?? 1),
    r2: Number(comparisonData?.PINN?.R2 ?? 0.9988),
  };
  const plainMetrics = comparisonData?.Plain_NN || {};
  const plain = {
    mae: Number(plainMetrics.MAE ?? 9),
    rmse: Number(plainMetrics.RMSE ?? 9.2195),
    r2: Number(plainMetrics.R2 ?? 0.8938),
  };

  const metrics = [
    { key: "mae", name: "MAE", description: "Mean Absolute Error", pinn: pinn.mae, plain: plain.mae, lower: true },
    { key: "rmse", name: "RMSE", description: "Root Mean Squared Error", pinn: pinn.rmse, plain: plain.rmse, lower: true },
    { key: "r2", name: "R² Score", description: "Coefficient of Determination", pinn: pinn.r2, plain: plain.r2, lower: false },
  ];

  const improvement = (metric) => {
    if (!Number.isFinite(metric.pinn) || !Number.isFinite(metric.plain) || metric.plain === 0) return null;
    const value = metric.lower
      ? ((metric.plain - metric.pinn) / Math.abs(metric.plain)) * 100
      : ((metric.pinn - metric.plain) / Math.abs(metric.plain)) * 100;
    return Number.isFinite(value) ? value : null;
  };

  const chartWidth = 640;
  const chartHeight = 230;
  const minY = 90;
  const maxY = 200;
  const chartPoints = (values) => values.map((value, index) => {
    const x = 38 + (index / (values.length - 1)) * (chartWidth - 58);
    const y = chartHeight - 28 - ((value - minY) / (maxY - minY)) * (chartHeight - 55);
    return `${x},${y}`;
  }).join(" ");

  const betterModel = comparisonData?.better_model || (
    pinn.rmse < plain.rmse ? "PINN" : pinn.rmse > plain.rmse ? "Plain_NN" : "Tie"
  );

  return (
    <div className="mc-page">
      <style>{`
        .mc-page{color:#e8eef8;width:100%;min-width:0}
        .mc-page *{box-sizing:border-box}
        .mc-heading{display:flex;justify-content:space-between;align-items:flex-start;gap:20px;margin:2px 0 26px}
        .mc-eyebrow{color:#48a0ff;font-size:12px;font-weight:800;letter-spacing:1.5px;margin:0 0 10px}
        .mc-heading h1{font-size:clamp(28px,3vw,42px);line-height:1.12;margin:0 0 9px;color:#f3f6fc}
        .mc-heading p:last-child{margin:0;color:#9eb3cf;font-size:15px}
        .mc-status{display:flex;gap:10px;align-items:center;flex-wrap:wrap;justify-content:flex-end}
        .mc-pill{border-radius:12px;padding:10px 14px;background:#142b43;color:#65f0ca;font-size:12px;font-weight:800;white-space:nowrap}
        .mc-connected{color:#35e5a4;font-size:13px;font-weight:700;white-space:nowrap}
        .mc-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#20d99a;margin-right:7px}
        .mc-notice{padding:10px 13px;border-radius:10px;background:#111f32;border:1px solid #243750;color:#9fb6d2;font-size:13px;margin:0 0 18px}
        .mc-notice.error{border-color:#713b42;color:#ffb1b1}
        .mc-models{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin-bottom:20px}
        .mc-model{position:relative;overflow:hidden;min-height:150px;padding:22px 24px;border-radius:17px;background:linear-gradient(120deg,#10223a,#111c30);border:1px solid #25415e}
        .mc-model.pinn{border:1px solid #078bfa;box-shadow:inset 0 2px #078bfa}
        .mc-model.nn{border:1px solid #9c6bfa;box-shadow:inset 0 2px #9c6bfa}
        .mc-model-top{display:flex;align-items:center;gap:14px;margin-bottom:15px}
        .mc-model-icon{width:48px;height:48px;display:grid;place-items:center;border-radius:13px;background:#12345b;color:#38bdf8;font-size:24px;font-weight:900}
        .mc-model.nn .mc-model-icon{background:#34205d;color:#c4a2ff}
        .mc-model-tag{font-size:10px;letter-spacing:1px;color:#7ebcff;font-weight:800}
        .mc-model h2{font-size:19px;margin:4px 0 5px;color:#f2f6ff}
        .mc-model p{font-size:13px;color:#a8bad2;margin:0}
        .mc-points{display:flex;gap:20px;flex-wrap:wrap;color:#54e9bb;font-size:12px;font-weight:650}
        .mc-points span:before{content:'✓';margin-right:7px;font-size:16px}
        .mc-panel{background:#111e31;border:1px solid #263b56;border-radius:17px;padding:18px;margin-bottom:19px;min-width:0}
        .mc-panel-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:16px}
        .mc-panel-head h2{font-size:19px;margin:0 0 4px;color:#f1f5fc}
        .mc-panel-head p{font-size:12px;color:#9db2cd;margin:0}
        .mc-tabs{display:flex;gap:7px;flex-wrap:wrap}
        .mc-tabs button{border:0;border-radius:9px;padding:10px 14px;background:#1b2c45;color:#aebed3;font-weight:700;cursor:pointer}
        .mc-tabs button.active{background:#176cf0;color:white;box-shadow:0 4px 14px #176cf044}
        .mc-metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
        .mc-metric{background:#0d192a;border:1px solid #263b56;border-radius:13px;padding:16px;min-width:0}
        .mc-metric h3{font-size:19px;color:#55a5ff;margin:0 0 3px}
        .mc-metric>p{font-size:11px;color:#9db2cd;margin:0 0 17px}
        .mc-improve{display:inline-block;background:#064b42;color:#54edbf;border-radius:8px;padding:6px 9px;font-size:12px;font-weight:800;margin-bottom:15px}
        .mc-values{display:flex;justify-content:space-between;gap:10px;margin-bottom:13px}
        .mc-values div{display:grid;gap:5px}
        .mc-values span,.mc-bar-label{font-size:11px;color:#9db2cd}
        .mc-values strong{font-size:18px;color:#f4f7fc;font-variant-numeric:tabular-nums}
        .mc-values .primary strong{color:#3de2b1}
        .mc-barline{display:grid;grid-template-columns:45px minmax(0,1fr);align-items:center;gap:9px;margin-top:9px}
        .mc-track{height:10px;border-radius:20px;background:#25364e;overflow:hidden}
        .mc-fill{height:100%;border-radius:20px;background:#2684ff}
        .mc-fill.nn{background:#a77af7}
        .mc-metric small{display:block;color:#8ea5c1;font-size:10px;margin-top:12px}
        .mc-lower{display:grid;grid-template-columns:1.1fr .9fr;gap:16px}
        .mc-chart{width:100%;height:auto;display:block}
        .mc-legend{display:flex;gap:18px;flex-wrap:wrap;color:#c8d4e5;font-size:12px;margin-top:8px}
        .mc-legend span:before{content:'';display:inline-block;width:18px;height:3px;border-radius:3px;background:var(--legend);vertical-align:middle;margin-right:7px}
        .mc-table{width:100%;border-collapse:collapse;font-size:13px}
        .mc-table th,.mc-table td{padding:13px 12px;text-align:left;border-bottom:1px solid #263b56}
        .mc-table th{color:#9fb4d0;background:#162943}
        .mc-table td{color:#e6edf8}
        .mc-good{color:#43e4b3!important;font-weight:800}
        .mc-empty{padding:35px 18px;text-align:center;color:#9fb2ca;background:#0d192a;border:1px dashed #344a66;border-radius:12px}
        .mc-footnote{font-size:11px;color:#8298b5;margin:12px 0 0;line-height:1.5}
        @media(max-width:1050px){.mc-lower{grid-template-columns:1fr}}
        @media(max-width:760px){.mc-heading{flex-direction:column}.mc-status{justify-content:flex-start}.mc-models,.mc-metrics{grid-template-columns:1fr}.mc-panel{padding:14px}.mc-values strong{font-size:16px}.mc-table{font-size:11px}.mc-table th,.mc-table td{padding:10px 7px}}
      `}</style>

      <section className="mc-heading">
        <div>
          <p className="mc-eyebrow">MODEL PERFORMANCE INTELLIGENCE</p>
          <h1>PINN vs Neural Network</h1>
          <p>Compare physics-informed and plain neural network models for turbine temperature prediction.</p>
        </div>
        <div className="mc-status">
          <span className="mc-pill">{comparisonError ? "DEMO FALLBACK" : "MODEL EVALUATION"}</span>
          <span className="mc-connected"><i className="mc-dot" />{comparisonData ? "Backend connected" : comparisonError ? "Backend unavailable" : "Connecting..."}</span>
        </div>
      </section>

      {comparisonError && <p className="mc-notice error">Backend unavailable: {comparisonError}. Showing clearly labelled sample results.</p>}
      {!comparisonError && !comparisonData && <p className="mc-notice">Loading model evaluation from FastAPI…</p>}
      {comparisonData && <p className="mc-notice">Backend result: {betterModel === "Plain_NN" ? "Plain Neural Network" : betterModel} · Metrics calculated by your comparison API.</p>}

      <section className="mc-models">
        <article className="mc-model pinn">
          <div className="mc-model-top">
            <div className="mc-model-icon"><Brain size={26}/></div>
            <div><span className="mc-model-tag">MODEL 01</span><h2>Physics-Informed Neural Network (PINN)</h2><p>Incorporates governing physics (PDE) constraints for better generalization.</p></div>
          </div>
          <div className="mc-points"><span>Physics constraints</span><span>Physics-guided learning</span><span>Generalization objective</span></div>
        </article>
        <article className="mc-model nn">
          <div className="mc-model-top">
            <div className="mc-model-icon"><Activity size={26}/></div>
            <div><span className="mc-model-tag">MODEL 02</span><h2>Plain Neural Network (NN)</h2><p>Data-driven neural network without explicit physics constraints.</p></div>
          </div>
          <div className="mc-points"><span>Baseline model</span><span>Data-driven</span><span>No PDE constraint</span></div>
        </article>
      </section>

      <section className="mc-panel">
        <div className="mc-panel-head">
          <div><h2>Performance Metrics</h2><p>Side-by-side evaluation using the same test observations.</p></div>
          <div className="mc-tabs">
            {["Overall", "Per Epoch", "Tabular"].map((item) => <button key={item} className={view === item ? "active" : ""} onClick={() => setView(item)}>{item}</button>)}
          </div>
        </div>

        {view === "Overall" && (
          <div className="mc-metrics">
            {metrics.map((metric) => {
              const change = improvement(metric);
              const max = metric.key === "r2" ? 1 : Math.max(metric.pinn, metric.plain, 0.0001);
              const pinnWidth = Math.max(2, Math.min(100, (metric.pinn / max) * 100));
              const nnWidth = Math.max(2, Math.min(100, (metric.plain / max) * 100));
              return <article className="mc-metric" key={metric.key}>
                <h3>{metric.name}</h3><p>{metric.description}</p>
                {change !== null && <span className="mc-improve">{change >= 0 ? "↑" : "↓"} {Math.abs(change).toFixed(1)}% {change >= 0 ? "improvement" : "difference"}</span>}
                <div className="mc-values">
                  <div className="primary"><span>PINN</span><strong>{metric.pinn.toFixed(4)}</strong></div>
                  <div style={{textAlign:"right"}}><span>Plain NN</span><strong>{metric.plain.toFixed(4)}</strong></div>
                </div>
                <div className="mc-barline"><span className="mc-bar-label">PINN</span><div className="mc-track"><div className="mc-fill" style={{width:`${pinnWidth}%`}}/></div></div>
                <div className="mc-barline"><span className="mc-bar-label">Plain</span><div className="mc-track"><div className="mc-fill nn" style={{width:`${nnWidth}%`}}/></div></div>
                <small>{metric.lower ? "Lower is better" : "Closer to 1 is better"}</small>
              </article>;
            })}
          </div>
        )}

        {view === "Per Epoch" && (
          <div className="mc-empty">
            <strong>Epoch-wise metrics are not available yet.</strong>
            <p>Your current comparison.py calculates final MAE, RMSE and R² only. Connect training-history data to enable this view; no epoch results are fabricated.</p>
          </div>
        )}

        {view === "Tabular" && (
          <div style={{overflowX:"auto"}}>
            <table className="mc-table">
              <thead><tr><th>Metric</th><th>PINN</th><th>Plain NN</th><th>Preferred by metric</th></tr></thead>
              <tbody>{metrics.map((metric) => {
                const pinnBetter = metric.lower ? metric.pinn < metric.plain : metric.pinn > metric.plain;
                const tie = metric.pinn === metric.plain;
                return <tr key={metric.key}><td>{metric.name}</td><td className={pinnBetter ? "mc-good" : ""}>{metric.pinn.toFixed(4)}</td><td className={!pinnBetter && !tie ? "mc-good" : ""}>{metric.plain.toFixed(4)}</td><td>{tie ? "Tie" : pinnBetter ? "PINN" : "Plain NN"}</td></tr>;
              })}</tbody>
            </table>
          </div>
        )}
        <p className="mc-footnote">The current API is being called with five illustrative sample observations. These metrics are not evidence of trained-model accuracy.</p>
      </section>

      <div className="mc-lower">
        <section className="mc-panel">
          <div className="mc-panel-head"><div><h2>Prediction vs Ground Truth</h2><p>Temperature values for the current sample test set.</p></div></div>
          <svg className="mc-chart" viewBox={`0 0 ${chartWidth} ${chartHeight}`} role="img" aria-label="Ground truth and model prediction comparison chart">
            {[100,125,150,175,200].map((tick) => {
              const y = chartHeight - 28 - ((tick-minY)/(maxY-minY))*(chartHeight-55);
              return <g key={tick}><line x1="38" y1={y} x2={chartWidth-20} y2={y} stroke="#263b56" strokeDasharray="4 5"/><text x="29" y={y+4} fill="#91a7c2" fontSize="11" textAnchor="end">{tick}</text></g>;
            })}
            <line x1="38" y1="12" x2="38" y2={chartHeight-28} stroke="#7186a1"/>
            <line x1="38" y1={chartHeight-28} x2={chartWidth-20} y2={chartHeight-28} stroke="#7186a1"/>
            <polyline points={chartPoints(actual)} fill="none" stroke="#f5f7fb" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"/>
            <polyline points={chartPoints(pinnPredictions)} fill="none" stroke="#18d5d0" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"/>
            <polyline points={chartPoints(nnPredictions)} fill="none" stroke="#f6a900" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"/>
            {actual.map((value,index)=><text key={index} x={38+(index/(actual.length-1))*(chartWidth-58)} y={chartHeight-8} fill="#91a7c2" fontSize="10" textAnchor="middle">{index+1}</text>)}
            <text x="340" y={chartHeight-1} fill="#91a7c2" fontSize="10" textAnchor="middle">Sample index</text>
          </svg>
          <div className="mc-legend">
            <span style={{"--legend":"#f5f7fb"}}>Ground truth</span><span style={{"--legend":"#18d5d0"}}>PINN</span><span style={{"--legend":"#f6a900"}}>Plain NN</span>
          </div>
        </section>

        <section className="mc-panel">
          <div className="mc-panel-head"><div><h2>Performance Summary</h2><p>Quantitative comparison of both models.</p></div></div>
          <div style={{overflowX:"auto"}}>
            <table className="mc-table">
              <thead><tr><th>Metric</th><th>PINN</th><th>Plain NN</th><th>Better</th></tr></thead>
              <tbody>{metrics.map((metric) => {
                const pinnBetter = metric.lower ? metric.pinn < metric.plain : metric.pinn > metric.plain;
                const tie = metric.pinn === metric.plain;
                return <tr key={metric.key}><td>{metric.name}</td><td className={pinnBetter ? "mc-good" : ""}>{metric.pinn.toFixed(4)}</td><td className={!pinnBetter && !tie ? "mc-good" : ""}>{metric.plain.toFixed(4)}</td><td className="mc-good">{tie ? "Tie" : pinnBetter ? "PINN" : "Plain NN"}</td></tr>;
              })}</tbody>
            </table>
          </div>
          <p className="mc-footnote">Best model can differ by metric. R² is treated as higher-is-better; MAE and RMSE are lower-is-better.</p>
        </section>
      </div>
    </div>
  );
}

// ======================================================
// 8. LOSS ANALYSIS PAGE
// ======================================================

function LossAnalysisPage() {
  const [analysis, setAnalysis] = useState(null);
  const [custom, setCustom] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [weights, setWeights] = useState({ data: 1, physics: 1, boundary: 1 });
  const experiments = [
    { name: "Experiment A", data_loss: .2, physics_loss: .8, boundary_loss: .1, data_weight: 1, physics_weight: 1, boundary_weight: 1 },
    { name: "Experiment B", data_loss: .15, physics_loss: .3, boundary_loss: .08, data_weight: 1, physics_weight: 2, boundary_weight: 1 },
    { name: "Experiment C", data_loss: .25, physics_loss: .2, boundary_loss: .05, data_weight: 1, physics_weight: .5, boundary_weight: 1 },
  ];
  const calculate = (e, w = weights) => calculateTotalLoss(e.data_loss, e.physics_loss, e.boundary_loss, w.data, w.physics, w.boundary);
  const load = async () => {
    setBusy(true);
    try {
      const [a, c] = await Promise.all([
        apiPost("/api/loss/analyze", { experiments }),
        Promise.all(experiments.map(e => apiPost("/api/loss/calculate", {
          data_loss:e.data_loss, physics_loss:e.physics_loss, boundary_loss:e.boundary_loss,
          data_weight:weights.data, physics_weight:weights.physics, boundary_weight:weights.boundary
        })))
      ]);
      setAnalysis(a); setCustom(c); setError("");
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  };
  useEffect(() => {
    let cancelled = false;
    Promise.all([
      apiPost("/api/loss/analyze", { experiments }),
      Promise.all(experiments.map(e => apiPost("/api/loss/calculate", {
        data_loss:e.data_loss, physics_loss:e.physics_loss, boundary_loss:e.boundary_loss,
        data_weight:1, physics_weight:1, boundary_weight:1
      })))
    ]).then(([a,c]) => { if (!cancelled) { setAnalysis(a); setCustom(c); setError(""); } })
      .catch(e => { if (!cancelled) setError(e.message); });
    return () => { cancelled = true; };
  }, []);
  useEffect(() => {
    let cancelled = false;
    Promise.all(experiments.map(e => apiPost("/api/loss/calculate", {
      data_loss:e.data_loss, physics_loss:e.physics_loss, boundary_loss:e.boundary_loss,
      data_weight:weights.data, physics_weight:weights.physics, boundary_weight:weights.boundary
    }))).then(c => { if (!cancelled) setCustom(c); })
      .catch(e => { if (!cancelled) setError(e.message); });
    return () => { cancelled = true; };
  }, [weights]);

  const results = experiments.map((e,i) => ({
    ...e, total_loss: Number(analysis?.experiments?.[i]?.total_loss ?? calculateTotalLoss(
      e.data_loss,e.physics_loss,e.boundary_loss,e.data_weight,e.physics_weight,e.boundary_weight))
  }));
  const best = results.reduce((a,b) => a.total_loss < b.total_loss ? a : b);
  const customResults = experiments.map((e,i) => ({...e,total_loss:Number(custom?.[i]?.total_loss ?? calculate(e))}));
  const customBest = customResults.reduce((a,b) => a.total_loss < b.total_loss ? a : b);
  const parts = [
    {name:"Data Loss",value:best.data_loss*best.data_weight,color:"#a56bff"},
    {name:"Physics Loss",value:best.physics_loss*best.physics_weight,color:"#ffad0a"},
    {name:"Boundary Loss",value:best.boundary_loss*best.boundary_weight,color:"#ff5b83"}
  ];
  const total = parts.reduce((s,p)=>s+p.value,0) || 1;
  const pct = p => p.value/total*100;
  const gradient = `conic-gradient(${parts.map((p,i)=>`${p.color} ${parts.slice(0,i).reduce((s,x)=>s+pct(x),0)}% ${parts.slice(0,i+1).reduce((s,x)=>s+pct(x),0)}%`).join(",")})`;
  const curve = [
    {e:0,t:.0924,d:.0368,p:.0471,b:.0085},{e:200,t:.0451,d:.0172,p:.0219,b:.0060},
    {e:400,t:.0220,d:.0089,p:.0104,b:.0027},{e:600,t:.0108,d:.0042,p:.0051,b:.0015},
    {e:800,t:.0051,d:.0021,p:.0024,b:.0006},{e:1000,t:.0024,d:.0009,p:.0012,b:.0008}
  ];
  const series = [{k:"t",n:"Total Loss",c:"#08d5f5"},{k:"d",n:"Data Loss",c:"#a56bff"},{k:"p",n:"Physics Loss",c:"#ffad0a"},{k:"b",n:"Boundary Loss",c:"#ff5b83"}];
  const x = i => 48+i*112, y = v => 164-((Math.log10(Math.max(v,.0001))+4)/3)*130;
  const exportReport = () => {
    const rows = [["Experiment","Data Loss","Physics Loss","Boundary Loss","Total Loss"], ...results.map(r=>[r.name,r.data_loss,r.physics_loss,r.boundary_loss,r.total_loss])];
    const blob = new Blob([rows.map(r=>r.join(",")).join("\n")],{type:"text/csv"});
    const url = URL.createObjectURL(blob); const a=document.createElement("a");
    a.href=url; a.download="aerotwin-loss-analysis.csv"; a.click(); URL.revokeObjectURL(url);
  };

  return (
    <div className="loss-v3">
      <style>{`
        .loss-v3{display:flex;flex-direction:column;gap:14px;width:100%;color:#edf5ff;min-width:0}.loss-v3 *{box-sizing:border-box}
        .loss-v3-head{display:flex;justify-content:space-between;align-items:flex-start;gap:16px}.loss-v3-eyebrow{color:#08d5f5;font-size:11px;font-weight:800;letter-spacing:1.2px;margin:0 0 7px}
        .loss-v3-head h1{font-size:clamp(27px,3vw,40px);margin:0 0 7px;color:#f7faff}.loss-v3-head p:last-child{font-size:13px;color:#a7b9d1;margin:0}
        .loss-v3-status{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.loss-v3-demo{background:#103247;color:#6deaf0;border-radius:20px;padding:8px 12px;font-size:11px}
        .loss-v3-connected{color:#16e2b0;font-size:12px;font-weight:700}.loss-v3-connected:before{content:"";display:inline-block;width:8px;height:8px;background:#16e2b0;border-radius:50%;margin-right:7px}
        .loss-v3-stream{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:10px 13px;background:#0b1b30;border:1px solid #173957;border-radius:10px;font-size:11px;color:#d9e8f8}
        .loss-v3-stream button{background:#102944;border:1px solid #1d4265;color:#7bdff5;border-radius:8px;padding:7px 9px}.loss-v3-stream small{color:#9db2ca}
        .loss-v3-error{padding:9px 12px;border:1px solid #74364b;background:#351d2a;color:#ffc0ce;border-radius:9px;font-size:11px}
        .loss-v3-kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.loss-v3-kpi{display:flex;align-items:center;gap:12px;min-width:0;padding:15px;border-radius:13px;background:linear-gradient(135deg,#0c2138,#101a30);border:1px solid #1d5274}
        .loss-v3-kpi.data{border-color:#7950a9}.loss-v3-kpi.physics{border-color:#9b6b16}.loss-v3-kpi.boundary{border-color:#8e4774}
        .loss-v3-kpi i{width:42px;height:42px;display:grid;place-items:center;border-radius:11px;background:#073c5a;color:#08d5f5;flex-shrink:0}.loss-v3-kpi.data i{background:#332252;color:#b98aff}.loss-v3-kpi.physics i{background:#493516;color:#ffb629}.loss-v3-kpi.boundary i{background:#48223b;color:#ff79a2}
        .loss-v3-kpi span{display:block;color:#b5c5d9;font-size:11px;margin-bottom:5px}.loss-v3-kpi strong{font-size:clamp(18px,2vw,27px);font-variant-numeric:tabular-nums}.loss-v3-kpi.total strong{color:#08d5f5}.loss-v3-kpi.data strong{color:#b98aff}.loss-v3-kpi.physics strong{color:#ffb629}.loss-v3-kpi.boundary strong{color:#ff79a2}.loss-v3-kpi small{display:block;color:#8198b5;font-size:9px;margin-top:5px}
        .loss-v3-grid,.loss-v3-bottom{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(280px,.95fr);gap:13px}.loss-v3-panel{min-width:0;background:linear-gradient(145deg,#0d1d33,#0b172a);border:1px solid #1b4568;border-radius:14px;padding:16px}
        .loss-v3-panel-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:13px}.loss-v3-panel-title{display:flex;align-items:center;gap:10px}.loss-v3-panel-icon{width:37px;height:37px;display:grid;place-items:center;border-radius:10px;background:#07385a;color:#12d5f4}
        .loss-v3-panel h2{font-size:15px;margin:0 0 4px}.loss-v3-panel-head p{font-size:10px;color:#9db2ca;margin:0}.loss-v3-tag{border:1px solid #244a6c;border-radius:8px;padding:7px 9px;color:#d5e4f5;font-size:10px}
        .loss-v3-chart{width:100%;height:auto;display:block}.loss-v3-chart text{font-family:Inter,Arial,sans-serif}.loss-v3-legend{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;margin-top:7px}.loss-v3-legend span{font-size:10px;color:#c8d7e9;display:flex;align-items:center;gap:5px}.loss-v3-legend i{width:8px;height:8px;border-radius:50%}
        .loss-v3-donut-layout{display:flex;align-items:center;justify-content:space-around;gap:12px;min-height:205px}.loss-v3-donut{width:164px;height:164px;flex-shrink:0;border-radius:50%;display:grid;place-items:center;position:relative}.loss-v3-donut:after{content:"";position:absolute;inset:27px;border-radius:50%;background:#0c1a2d;border:1px solid #1b3855}
        .loss-v3-donut-center{position:relative;z-index:1;text-align:center}.loss-v3-donut-center strong{display:block;font-size:20px}.loss-v3-donut-center span{font-size:10px;color:#9eb3ce}
        .loss-v3-donut-legend{display:flex;flex-direction:column;gap:15px;min-width:125px}.loss-v3-donut-legend div{display:grid;grid-template-columns:9px minmax(0,1fr) auto;align-items:center;gap:7px;font-size:10px;color:#c8d7e9}.loss-v3-donut-legend i{width:9px;height:9px;border-radius:50%}.loss-v3-donut-legend strong{font-size:10px;white-space:nowrap}
        .loss-v3-table-wrap{overflow-x:auto}.loss-v3-table{width:100%;border-collapse:collapse;min-width:470px;font-size:11px}.loss-v3-table th,.loss-v3-table td{padding:10px 8px;text-align:right;border-bottom:1px solid #1d344e;white-space:nowrap}.loss-v3-table th:first-child,.loss-v3-table td:first-child{text-align:left}.loss-v3-table th{background:#142943;color:#b9cce2}.loss-v3-table td{font-variant-numeric:tabular-nums}.loss-v3-table .d{color:#bd91ff}.loss-v3-table .p{color:#ffbd35}.loss-v3-table .b{color:#ff7da5}.loss-v3-table .t{color:#11d8f4;font-weight:800}
        .loss-v3-config-row{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:9px 2px;border-bottom:1px solid #1c3450;font-size:11px}.loss-v3-config-row span,.loss-v3-config-row label{color:#b5c6db}.loss-v3-config-row strong{color:#f0f5ff;text-align:right}.loss-v3-config-row input{width:95px;accent-color:#08bde9}
        .loss-v3-actions{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:14px}.loss-v3-primary,.loss-v3-secondary{display:flex;justify-content:center;align-items:center;gap:8px;border-radius:9px;padding:11px 8px;font-size:11px;font-weight:700}
        .loss-v3-primary{border:1px solid #087fe8;background:linear-gradient(120deg,#0879f8,#075ed0);color:white}.loss-v3-secondary{border:1px solid #078dc8;background:#0b2037;color:#e4f4ff}
        .loss-v3-note{color:#7189a6;font-size:9px;line-height:1.5;margin:10px 0 0}
        @media(max-width:1050px){.loss-v3-kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.loss-v3-grid,.loss-v3-bottom{grid-template-columns:1fr}}
        @media(max-width:650px){.loss-v3-head{flex-direction:column}.loss-v3-kpis{grid-template-columns:1fr 1fr;gap:8px}.loss-v3-kpi{padding:10px;gap:7px}.loss-v3-kpi i{width:33px;height:33px}.loss-v3-kpi strong{font-size:17px}.loss-v3-panel{padding:12px}.loss-v3-donut-layout{flex-direction:column;padding:10px}.loss-v3-donut-legend{width:100%}.loss-v3-actions{grid-template-columns:1fr}.loss-v3-stream{flex-wrap:wrap}}
      `}</style>
      <section className="loss-v3-head">
        <div><p className="loss-v3-eyebrow">MODEL TRAINING &amp; PERFORMANCE</p><h1>Loss Analysis</h1><p>Analyze training loss, individual loss components and convergence behavior of PINN models.</p></div>
        <div className="loss-v3-status"><span className="loss-v3-demo">Demo mode</span><span className="loss-v3-connected">{error ? "Backend unavailable" : analysis ? "Backend connected" : "Connecting to backend"}</span></div>
      </section>
      <div className="loss-v3-stream"><span>● &nbsp;{error ? "Local fallback calculations active" : analysis ? "Loss analysis ready" : "Loading loss analysis..."}</span><small>Aggregate sample experiment results</small><button type="button" onClick={load} disabled={busy}><Activity size={17}/></button></div>
      {error && <div className="loss-v3-error">Backend request failed: {error}. Showing local calculations from the existing demo inputs.</div>}
      <section className="loss-v3-kpis">
        <article className="loss-v3-kpi total"><i><Activity size={23}/></i><div><span>Total Loss</span><strong>{best.total_loss.toFixed(4)}</strong><small>Lowest weighted experiment</small></div></article>
        <article className="loss-v3-kpi data"><i><ChartLine size={22}/></i><div><span>Data Loss</span><strong>{(best.data_loss*best.data_weight).toFixed(4)}</strong><small>Weighted contribution</small></div></article>
        <article className="loss-v3-kpi physics"><i><Brain size={22}/></i><div><span>Physics Loss</span><strong>{(best.physics_loss*best.physics_weight).toFixed(4)}</strong><small>Weighted contribution</small></div></article>
        <article className="loss-v3-kpi boundary"><i><ShieldAlert size={22}/></i><div><span>Boundary Loss</span><strong>{(best.boundary_loss*best.boundary_weight).toFixed(4)}</strong><small>Weighted contribution</small></div></article>
      </section>
      <section className="loss-v3-grid">
        <article className="loss-v3-panel">
          <div className="loss-v3-panel-head"><div className="loss-v3-panel-title"><span className="loss-v3-panel-icon"><ChartLine size={21}/></span><div><h2>Training Loss Curve</h2><p>Illustrative convergence profile · not recorded training history.</p></div></div><span className="loss-v3-tag">Demo · 0–1,000 epochs</span></div>
          <svg className="loss-v3-chart" viewBox="0 0 700 205" role="img" aria-label="Illustrative loss curve preview">
            {[0,1,2,3].map(i=><g key={i}><line x1="48" y1={25+i*45} x2="675" y2={25+i*45} stroke="#203a55" strokeDasharray="4 5"/><text x="40" y={29+i*45} fill="#91a8c3" fontSize="10" textAnchor="end">{["10⁻¹","10⁻²","10⁻³","10⁻⁴"][i]}</text></g>)}
            <line x1="48" y1="20" x2="48" y2="164" stroke="#8298b4"/><line x1="48" y1="164" x2="675" y2="164" stroke="#8298b4"/>
            {series.map(s=><g key={s.k}><polyline points={curve.map((p,i)=>`${x(i)},${y(p[s.k])}`).join(" ")} fill="none" stroke={s.c} strokeWidth="3" strokeLinecap="round"/>{curve.map((p,i)=><circle key={i} cx={x(i)} cy={y(p[s.k])} r="3.5" fill={s.c}/>)}</g>)}
            {curve.map((p,i)=><text key={p.e} x={x(i)} y="184" fill="#9bb0c8" fontSize="10" textAnchor="middle">{p.e}</text>)}
            <text x="360" y="201" fill="#9bb0c8" fontSize="10" textAnchor="middle">Epochs (illustrative)</text>
          </svg>
          <div className="loss-v3-legend">{series.map(s=><span key={s.k}><i style={{background:s.c}}/>{s.n}</span>)}</div>
        </article>
        <article className="loss-v3-panel">
          <div className="loss-v3-panel-head"><div className="loss-v3-panel-title"><span className="loss-v3-panel-icon"><ChartLine size={21}/></span><div><h2>Loss Components</h2><p>Weighted share of {best.name}.</p></div></div></div>
          <div className="loss-v3-donut-layout"><div className="loss-v3-donut" style={{background:gradient}}><div className="loss-v3-donut-center"><strong>{best.total_loss.toFixed(4)}</strong><span>Total Loss</span></div></div><div className="loss-v3-donut-legend">{parts.map(p=><div key={p.name}><i style={{background:p.color}}/><span>{p.name}</span><strong>{p.value.toFixed(4)} ({pct(p).toFixed(0)}%)</strong></div>)}</div></div>
        </article>
      </section>
      <section className="loss-v3-bottom">
        <article className="loss-v3-panel"><div className="loss-v3-panel-head"><div className="loss-v3-panel-title"><span className="loss-v3-panel-icon"><LayoutDashboard size={21}/></span><div><h2>Experiment Results</h2><p>Aggregate values from the current demonstration API.</p></div></div></div>
          <div className="loss-v3-table-wrap"><table className="loss-v3-table"><thead><tr><th>Experiment</th><th>Total Loss</th><th>Data Loss</th><th>Physics Loss</th><th>Boundary Loss</th></tr></thead><tbody>{results.map(r=><tr key={r.name}><td>{r.name}</td><td className="t">{r.total_loss.toFixed(4)}</td><td className="d">{r.data_loss.toFixed(4)}</td><td className="p">{r.physics_loss.toFixed(4)}</td><td className="b">{r.boundary_loss.toFixed(4)}</td></tr>)}</tbody></table></div>
          <p className="loss-v3-note">Sample experiment inputs, not actual epoch-by-epoch trained PINN results.</p>
        </article>
        <article className="loss-v3-panel"><div className="loss-v3-panel-head"><div className="loss-v3-panel-title"><span className="loss-v3-panel-icon"><Settings size={21}/></span><div><h2>Experiment Configuration</h2><p>Adjust weighted-loss coefficients.</p></div></div></div>
          <div className="loss-v3-config-row"><span>Model</span><strong>PINN · Demo experiments</strong></div>
          <div className="loss-v3-config-row"><span>Optimizer</span><strong>Not supplied by current API</strong></div>
          {["data","physics","boundary"].map(k=><div className="loss-v3-config-row" key={k}><label>{k[0].toUpperCase()+k.slice(1)} weight</label><input type="range" min="0" max="5" step=".1" value={weights[k]} onChange={e=>setWeights(old=>({...old,[k]:Number(e.target.value)}))}/><strong>{weights[k].toFixed(1)}</strong></div>)}
          <div className="loss-v3-config-row"><span>Lowest custom result</span><strong>{customBest.name} · {customBest.total_loss.toFixed(4)}</strong></div>
          <div className="loss-v3-actions"><button className="loss-v3-primary" onClick={load} disabled={busy}><Activity size={16}/>{busy?"Running...":"Run Analysis"}</button><button className="loss-v3-secondary" onClick={exportReport}><ChartLine size={16}/>Export Report</button></div>
          <p className="loss-v3-note">Weight changes recalculate the existing sample experiments through FastAPI.</p>
        </article>
      </section>
    </div>
  );
}

// ======================================================
// 9. OVERVIEW COMMAND CENTER
// ======================================================

function OverviewPage({
  readings,
  history,
  lastUpdated,
  backendStatus,
  backendError,
  backendMonitoring,
  backendAlarms,
  alarmHistory,
  onNavigate,
}) {
  const activeAlarms = Array.isArray(backendAlarms?.alarms)
    ? backendAlarms.alarms
    : sensorConfig
        .map((sensor) => ({
          sensor: sensor.name,
          value: readings[sensor.name],
          unit: sensor.unit,
          level: getStatus(readings[sensor.name], sensor.warning, sensor.critical),
        }))
        .filter((alarm) => alarm.level !== "NORMAL");

  const recentEvents = alarmHistory.slice(0, 3);
  const sensorCount = sensorConfig.length;
  const statusCount = sensorConfig.filter((sensor) => {
    const backendSensor = findBackendSensor(backendMonitoring?.sensors, sensor.name);
    const status = String(
      backendSensor?.status || getStatus(readings[sensor.name], sensor.warning, sensor.critical)
    ).toUpperCase();
    return status === "NORMAL";
  }).length;

  // These are the same illustrative experiments and sample comparison values
  // already used by the detailed pages. They are not trained-model results.
  const lossExperiments = [
    { name: "Experiment A", data: 0.2, physics: 0.8, boundary: 0.1 },
    { name: "Experiment B", data: 0.15, physics: 0.3, boundary: 0.08 },
    { name: "Experiment C", data: 0.25, physics: 0.2, boundary: 0.05 },
  ];
  const comparison = { pinnMae: 1.0, nnMae: 9.0, pinnR2: 0.9988, nnR2: 0.8938 };
  const lossMax = Math.max(...lossExperiments.flatMap((x) => [x.data, x.physics, x.boundary]));

  return (
    <div className="overview-command">
      <section className="overview-heading">
        <div>
          <p className="eyebrow">AEROSPACE INTELLIGENCE PLATFORM</p>
          <h1>Digital Twin Dashboard</h1>
          <p>Monitor turbine simulation, model performance and sensor health in one place.</p>
        </div>
        <div className="overview-heading-status">
          <span className="demo-badge">DEMO MODE</span>
          <span className={`backend-chip ${backendStatus}`}>
            <span className="status-dot" />
            {backendStatus === "online" ? "Backend connected" : backendStatus === "checking" ? "Checking backend" : "Backend offline"}
          </span>
        </div>
      </section>

      {backendStatus === "offline" && (
        <div className="overview-connection-warning">
          Backend unavailable: {backendError || "Check that FastAPI is running on port 8000."}
        </div>
      )}

      <section className="overview-kpis">
        <button className="overview-kpi" onClick={() => onNavigate("Model Comparison")}>
          <span>Model status</span>
          <strong className="kpi-green">Demo ready</strong>
          <small>PINN integration pending</small>
        </button>
        <button className="overview-kpi" onClick={() => onNavigate("Sensor Monitoring")}>
          <span>Sensor channels</span>
          <strong>{String(sensorCount).padStart(2, "0")}</strong>
          <small>{statusCount} of {sensorCount} currently normal</small>
        </button>
        <button className={`overview-kpi ${activeAlarms.length ? "kpi-alert" : ""}`} onClick={() => onNavigate("Alarms")}>
          <span>Active alarms</span>
          <strong>{activeAlarms.length}</strong>
          <small>{activeAlarms.length ? "Click to review alerts" : "No current threshold violations"}</small>
        </button>
        <button className="overview-kpi" onClick={() => onNavigate("Loss Analysis")}>
          <span>Experiments</span>
          <strong>03</strong>
          <small>Illustrative loss comparisons</small>
        </button>
      </section>

      <section className="overview-main-grid">
        <div className="overview-panel overview-blade-panel">
          <Blade3D compact={false} />
        </div>

        <div className="overview-side-stack">
          <section className="overview-panel overview-live-panel">
            <div className="overview-panel-title">
              <h2>Live stats</h2>
              <span className="mini-live-dot">● SIMULATED</span>
            </div>
            <div className="live-stat-grid">
              <div><span>Temperature</span><strong className="stat-hot">{readings.Temperature.toFixed(1)} °C</strong></div>
              <div><span>Pressure</span><strong>{readings.Pressure.toFixed(1)} bar</strong></div>
              <div><span>Vibration</span><strong>{readings.Vibration.toFixed(1)} mm/s</strong></div>
              <div><span>Sensor health</span><strong>{statusCount}/{sensorCount} normal</strong></div>
            </div>
            <p className="overview-updated">Last update: {lastUpdated || "Waiting for first reading"}</p>
            <button className="text-link-button" onClick={() => onNavigate("Sensor Monitoring")}>Open sensor monitoring →</button>
          </section>

          <section className="overview-panel overview-recent-panel">
            <div className="overview-panel-title">
              <h2>Recent alarms</h2>
              <button className="text-link-button" onClick={() => onNavigate("Alarms")}>View all →</button>
            </div>
            {recentEvents.length ? (
              <div className="overview-event-list">
                {recentEvents.map((event) => (
                  <div className="overview-event" key={event.id}>
                    <span className={`event-tag ${String(event.status).toLowerCase()}`}>{event.status}</span>
                    <div><strong>{event.sensor}</strong><small>{event.value} {event.unit} · {event.time}</small></div>
                  </div>
                ))}
              </div>
            ) : activeAlarms.length ? (
              <div className="overview-event-list">
                {activeAlarms.slice(0, 3).map((alarm, index) => (
                  <div className="overview-event" key={`${alarm.sensor}-${index}`}>
                    <span className={`event-tag ${String(alarm.level || alarm.status || "warning").toLowerCase()}`}>
                      {String(alarm.level || alarm.status || "WARNING")}
                    </span>
                    <div><strong>{alarm.sensor || "Sensor alert"}</strong><small>{alarm.message || "Threshold condition detected"}</small></div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="overview-no-events"><CheckCircle size={22} /><span>No recent alarm events</span><small>New threshold events will appear here.</small></div>
            )}
          </section>
        </div>
      </section>

      <section className="overview-bottom-grid">
        <button className="overview-panel overview-preview-card" onClick={() => onNavigate("Loss Analysis")}>
          <div className="overview-panel-title">
            <h2>Loss components</h2>
            <span className="preview-link">Open analysis ↗</span>
          </div>
          <p className="overview-card-subtitle">Data, physics and boundary loss across three demo experiments</p>
          <div className="loss-bars">
            {lossExperiments.map((experiment) => (
              <div className="loss-bar-group" key={experiment.name}>
                <span>{experiment.name.replace("Experiment ", "")}</span>
                <div className="loss-bar-track"><i className="loss-data" style={{ width: `${experiment.data / lossMax * 100}%` }} /></div>
                <div className="loss-bar-track"><i className="loss-physics" style={{ width: `${experiment.physics / lossMax * 100}%` }} /></div>
                <div className="loss-bar-track"><i className="loss-boundary" style={{ width: `${experiment.boundary / lossMax * 100}%` }} /></div>
              </div>
            ))}
          </div>
          <div className="overview-legend">
            <span><i className="legend-data" />Data</span>
            <span><i className="legend-physics" />Physics</span>
            <span><i className="legend-boundary" />Boundary</span>
          </div>
          <small className="overview-disclaimer">Illustrative experiment inputs · Not live training history</small>
        </button>

        <button className="overview-panel overview-preview-card" onClick={() => onNavigate("Model Comparison")}>
          <div className="overview-panel-title">
            <h2>PINN vs Plain NN</h2>
            <span className="preview-link">Open comparison ↗</span>
          </div>
          <p className="overview-card-subtitle">Current sample evaluation metrics</p>
          <div className="comparison-preview">
            <div className="comparison-preview-metric">
              <span>MAE · lower is better</span>
              <div className="comparison-track"><i style={{ width: `${comparison.pinnMae / 10 * 100}%` }} /></div>
              <small>PINN {comparison.pinnMae.toFixed(2)} · Plain NN {comparison.nnMae.toFixed(2)}</small>
            </div>
            <div className="comparison-preview-metric">
              <span>R² · closer to 1 is better</span>
              <div className="comparison-track comparison-track-r2"><i style={{ width: `${comparison.pinnR2 * 100}%` }} /></div>
              <small>PINN {comparison.pinnR2.toFixed(4)} · Plain NN {comparison.nnR2.toFixed(4)}</small>
            </div>
          </div>
          <div className="overview-comparison-foot">
            <span className="comparison-model-dot pinn-dot" /> PINN
            <span className="comparison-model-dot nn-dot" /> Plain NN
          </div>
          <small className="overview-disclaimer">Illustrative sample arrays · Validate with trained models and test data</small>
        </button>
      </section>

      <section className="overview-footer-strip">
        <div><span className="resource-icon">◇</span><span><strong>Blade mesh</strong><small>Interactive mesh loaded by 3D viewer</small></span></div>
        <div><span className="resource-icon">⌁</span><span><strong>Collocation points</strong><small>5,000 generated points · geometry workflow</small></span></div>
        <div><span className="resource-icon">◷</span><span><strong>Monitoring interval</strong><small>Simulated readings update every 2 seconds</small></span></div>
      </section>
    </div>
  );
}


// ======================================================
// TEAM MODULE INTEGRATION PAGE
// ======================================================


function TeamIntegrationPage() {
  const [integration, setIntegration] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadIntegration = async () => {
    setLoading(true);
    setError("");

    try {
      const result = await apiGet("/api/integration/modules");
      setIntegration(result);
    } catch (err) {
      setError(err.message || "Could not load integration status.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadIntegration();
  }, []);

  const modules = integration?.modules || [];
  const available = modules.filter(m => m.status === "available").length;

  const core = modules.find(m => m.id === "core_burgers");
  const fluid = modules.find(m => m.id === "fluid_flow");
  const beam = modules.find(m => m.id === "wing_beam");
  const results = fluid?.results || {};
  const adam = results.mean_relative_l2_errors?.adam || {};
  const lbfgs = results.mean_relative_l2_errors?.lbfgs || {};
  const tests = results.tests || {};

  const panel = {
    background: "#111e31",
    border: "1px solid #263b56",
    borderRadius: 16,
    padding: 20,
    minWidth: 0,
  };

  const metricRows = [
    { name: "Velocity u", adam: adam.u, lbfgs: lbfgs.u },
    { name: "Velocity v", adam: adam.v, lbfgs: lbfgs.v },
    {
      name: "Pressure",
      adam: adam.pressure_centered,
      lbfgs: lbfgs.pressure_centered,
    },
  ];

  return (
    <section style={{ color: "#e8eef8", width: "100%" }}>
      <style>{`
        .ti-grid {
          display:grid;
          grid-template-columns:repeat(auto-fit,minmax(250px,1fr));
          gap:16px;
        }
        .ti-metric {
          padding:15px;
          background:#0b1728;
          border:1px solid #263b56;
          border-radius:12px;
        }
        .ti-track {
          height:9px;
          border-radius:10px;
          background:#26364d;
          overflow:hidden;
          margin-top:6px;
        }
        .ti-fill {
          height:100%;
          border-radius:10px;
        }
        .ti-table {
          width:100%;
          border-collapse:collapse;
          font-size:13px;
        }
        .ti-table th,.ti-table td {
          padding:12px 9px;
          text-align:left;
          border-bottom:1px solid #263b56;
        }
        .ti-table th {color:#9db2cd}
        .ti-table td {color:#e8eef8}
        @media(max-width:600px) {
          .ti-table {font-size:11px}
          .ti-table th,.ti-table td {padding:9px 5px}
        }
      `}</style>

      <header style={{
        display:"flex",
        justifyContent:"space-between",
        alignItems:"flex-start",
        flexWrap:"wrap",
        gap:16,
        marginBottom:24
      }}>
        <div>
          <p style={{
            color:"#48a0ff",
            fontSize:12,
            fontWeight:800,
            letterSpacing:1.5
          }}>AEROTWIN · GROUP 38</p>
          <h1 style={{fontSize:"clamp(28px,3vw,40px)",margin:"8px 0"}}>
            Team Module Integration
          </h1>
          <p style={{color:"#9db2cd",margin:0}}>
            Combined progress and evaluation status of the project modules.
          </p>
        </div>

        <button
          type="button"
          onClick={loadIntegration}
          disabled={loading}
          style={{
            background:"#176cf0",
            color:"#fff",
            border:0,
            borderRadius:10,
            padding:"11px 16px",
            fontWeight:700,
            cursor:"pointer"
          }}
        >
          {loading ? "Refreshing..." : "Refresh status"}
        </button>
      </header>

      {loading && !integration && (
        <div style={panel}>Loading integration data...</div>
      )}

      {error && (
        <div style={{...panel,borderColor:"#713b42",color:"#ffb1b1"}}>
          {error}
        </div>
      )}

      {integration && (
        <>
          <div className="ti-grid" style={{marginBottom:20}}>
            <div style={panel}>
              <p style={{color:"#9db2cd"}}>Project</p>
              <h2>{integration.project}</h2>
              <small style={{color:"#9db2cd"}}>{integration.team}</small>
            </div>

            <div style={panel}>
              <p style={{color:"#9db2cd"}}>Modules tracked</p>
              <strong style={{fontSize:32,color:"#58a5ff"}}>
                {integration.total_modules ?? modules.length}
              </strong>
            </div>

            <div style={panel}>
              <p style={{color:"#9db2cd"}}>Results available</p>
              <strong style={{fontSize:32,color:"#43e4b3"}}>
                {integration.available_modules ?? available}
              </strong>
              <p style={{color:"#9db2cd",fontSize:12}}>
                Awaiting: {modules.length - available}
              </p>
            </div>
          </div>

          <h2 style={{margin:"25px 0 14px"}}>Module Status</h2>

          <div className="ti-grid">
            {modules.map(module => {
              const ready = module.status === "available";
              const isBenchmark = module.result_type === "benchmark_summary";

              return (
                <article key={module.id} style={{
                  ...panel,
                  borderColor:ready ? "#176b5b" : "#55462a"
                }}>
                  <div style={{
                    display:"flex",
                    justifyContent:"space-between",
                    gap:10,
                    alignItems:"center"
                  }}>
                    <span style={{fontSize:11,color:"#6daeff",fontWeight:800}}>
                      {module.id?.replaceAll("_"," ").toUpperCase()}
                    </span>
                    <span style={{
                      color:ready ? "#43e4b3" : "#fbbf24",
                      fontSize:11,
                      fontWeight:800
                    }}>
                      {ready ? "● AVAILABLE" : "◷ AWAITING"}
                    </span>
                  </div>

                  <h3 style={{fontSize:18,margin:"14px 0 7px"}}>
                    {module.name}
                  </h3>

                  <p style={{color:"#9db2cd",fontSize:13}}>
                    Owner: {module.owner}
                  </p>

                  {ready ? (
                    <>
                      <p style={{color:"#43e4b3",fontSize:12}}>
                        {isBenchmark ? "Benchmark summary loaded" : "Runtime results loaded"}
                      </p>
                      <p style={{color:"#9db2cd",fontSize:11,overflowWrap:"anywhere"}}>
                        Source: {module.source}
                      </p>
                      {module.id === "wing_beam" && module.results && (
                        <div style={{
                          display:"grid",
                          gridTemplateColumns:"repeat(auto-fit,minmax(130px,1fr))",
                          gap:9,
                          marginTop:12
                        }}>
                          {[
                            ["Deflection rel. L2", module.results.rel_L2_deflection],
                            ["Moment rel. L2", module.results.rel_L2_moment],
                            ["Tip deflection error", module.results.tip_deflection_error],
                          ].map(([label,value]) => (
                            <div key={label} style={{
                              background:"#0b1728",
                              border:"1px solid #263b56",
                              borderRadius:9,
                              padding:10
                            }}>
                              <div style={{fontSize:10,color:"#9db2cd",marginBottom:5}}>{label}</div>
                              <strong style={{fontSize:15,color:"#43e4b3"}}>
                                {Number.isFinite(Number(value)) ? Number(value).toExponential(3) : "N/A"}
                              </strong>
                            </div>
                          ))}
                          <div style={{fontSize:11,color:"#9db2cd",gridColumn:"1/-1"}}>
                            Training time: {Number.isFinite(Number(module.results.train_seconds))
                              ? `${module.results.train_seconds} seconds`
                              : "N/A"}
                            {module.results.quick_mode === false ? " · Full training mode" : ""}
                          </div>
                        </div>
                      )}
                      {module.id === "core_burgers" && module.results && (
                        <div style={{
                          display:"grid",
                          gridTemplateColumns:"repeat(auto-fit,minmax(130px,1fr))",
                          gap:9,
                          marginTop:12
                        }}>
                          {[
                            ["Relative L2 Error", module.results.relative_l2_error],
                            ["RMSE", module.results.rmse],
                            ["Max Absolute Error", module.results.max_abs_error]
                          ].map(([label,value]) => (
                            <div key={label} style={{
                              background:"#0b1728",
                              border:"1px solid #263b56",
                              borderRadius:9,
                              padding:10
                            }}>
                              <div style={{fontSize:10,color:"#9db2cd",marginBottom:5}}>{label}</div>
                              <strong style={{fontSize:15,color:"#43e4b3"}}>
                                {Number.isFinite(Number(value)) ? Number(value).toFixed(6) : "N/A"}
                              </strong>
                            </div>
                          ))}
                        </div>
                      )}
                      {module.message && (
                        <p style={{fontSize:12,color:"#aabbd0"}}>
                          {module.message}
                        </p>
                      )}
                    </>
                  ) : (
                    <>
                      <p style={{color:"#aabbd0",fontSize:13}}>
                        {module.message || "Waiting for evaluation results."}
                      </p>
                      <p style={{fontSize:12,color:"#9db2cd"}}>
                        Expected metrics:
                      </p>
                      <ul style={{color:"#c5d8ef",fontSize:12,paddingLeft:18}}>
                        {(module.expected_metrics || []).map(item => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </>
                  )}
                </article>
              );
            })}
          </div>



          {core?.status === "available" && core.results && (
            <>
              <h2 style={{margin:"30px 0 14px"}}>
                Module 1 · Core PINN (Burgers) Evaluation
              </h2>
              <div style={panel}>
                <div style={{
                  display:"flex",
                  justifyContent:"space-between",
                  alignItems:"flex-start",
                  flexWrap:"wrap",
                  gap:12,
                  marginBottom:16
                }}>
                  <div>
                    <h3 style={{margin:"0 0 6px"}}>Burgers equation validation</h3>
                    <p style={{color:"#9db2cd",fontSize:12,margin:0}}>
                      PINN prediction compared with the analytical reference solution.
                    </p>
                  </div>
                  <span style={{color:"#43e4b3",fontWeight:800}}>Evaluation results</span>
                </div>
                <div className="ti-grid">
                  {[
                    {label:"Relative L2 Error",value:core.results.relative_l2_error},
                    {label:"RMSE",value:core.results.rmse},
                    {label:"Maximum Absolute Error",value:core.results.max_abs_error}
                  ].map(metric => (
                    <div className="ti-metric" key={metric.label}>
                      <p style={{color:"#9db2cd",fontSize:12,margin:"0 0 8px"}}>{metric.label}</p>
                      <strong style={{fontSize:25,color:"#43e4b3"}}>
                        {Number.isFinite(Number(metric.value)) ? Number(metric.value).toFixed(6) : "N/A"}
                      </strong>
                    </div>
                  ))}
                </div>
                <div style={{...panel,marginTop:16,background:"#0b1728"}}>
                  <h3 style={{margin:"0 0 12px"}}>Validation information</h3>
                  <div className="ti-grid">
                    <div>
                      <p style={{color:"#9db2cd",fontSize:12,margin:"0 0 5px"}}>Viscosity (ν)</p>
                      <strong>{Number.isFinite(Number(core.results.viscosity_nu)) ? Number(core.results.viscosity_nu).toFixed(8) : "Not supplied"}</strong>
                    </div>
                    <div>
                      <p style={{color:"#9db2cd",fontSize:12,margin:"0 0 5px"}}>Grid shape</p>
                      <strong>{Array.isArray(core.results.grid_shape) ? core.results.grid_shape.join(" × ") : "Not supplied"}</strong>
                    </div>
                  </div>
                </div>
                <p style={{color:"#8ea5c1",fontSize:11,marginTop:12,overflowWrap:"anywhere"}}>
                  Source: {core.source || "Module 1 evaluation JSON"}. Lower error values indicate closer agreement with the reference solution.
                </p>
              </div>
            </>
          )}

          {beam?.status === "available" && beam.results && (
            <>
              <h2 style={{margin:"30px 0 14px"}}>
                Module 2 · Wing-Spar Beam Evaluation
              </h2>
              <div style={panel}>
                <div style={{
                  display:"flex",
                  justifyContent:"space-between",
                  alignItems:"center",
                  gap:12,
                  flexWrap:"wrap",
                  marginBottom:16
                }}>
                  <div>
                    <h3 style={{margin:"0 0 6px"}}>Forward model evaluation</h3>
                    <p style={{color:"#9db2cd",fontSize:12,margin:0}}>
                      Actual evaluation metrics supplied by the Wing-Spar Beam module.
                    </p>
                  </div>
                  <span style={{color:"#43e4b3",fontWeight:800}}>Evaluation results</span>
                </div>

                <div className="ti-grid">
                  {[
                    {
                      label:"Relative L2 deflection error",
                      value:beam.results.rel_L2_deflection
                    },
                    {
                      label:"Relative L2 moment error",
                      value:beam.results.rel_L2_moment
                    },
                    {
                      label:"Tip deflection error",
                      value:beam.results.tip_deflection_error
                    }
                  ].map(metric => (
                    <div key={metric.label} className="ti-metric">
                      <p style={{color:"#9db2cd",fontSize:12,margin:"0 0 8px"}}>
                        {metric.label}
                      </p>
                      <strong style={{fontSize:25,color:"#43e4b3"}}>
                        {Number.isFinite(Number(metric.value))
                          ? Number(metric.value).toExponential(6)
                          : "N/A"}
                      </strong>
                    </div>
                  ))}
                </div>

                <div style={{...panel,marginTop:16,background:"#0b1728"}}>
                  <h3 style={{margin:"0 0 12px"}}>Training information</h3>
                  <div className="ti-grid">
                    <div>
                      <p style={{color:"#9db2cd",fontSize:12,margin:"0 0 5px"}}>Training time</p>
                      <strong>
                        {Number.isFinite(Number(beam.results.train_seconds))
                          ? `${beam.results.train_seconds} seconds`
                          : "Not supplied"}
                      </strong>
                    </div>
                    <div>
                      <p style={{color:"#9db2cd",fontSize:12,margin:"0 0 5px"}}>Training mode</p>
                      <strong>
                        {beam.results.quick_mode === false
                          ? "Full training"
                          : beam.results.quick_mode === true
                            ? "Quick mode"
                            : "Not supplied"}
                      </strong>
                    </div>
                  </div>
                </div>

                <h3 style={{margin:"22px 0 10px"}}>Evaluation summary</h3>
                <div style={{overflowX:"auto"}}>
                  <table className="ti-table">
                    <thead>
                      <tr>
                        <th>Metric</th>
                        <th>Actual result</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>Relative L2 deflection error</td>
                        <td>{Number(beam.results.rel_L2_deflection).toExponential(6)}</td>
                      </tr>
                      <tr>
                        <td>Relative L2 moment error</td>
                        <td>{Number(beam.results.rel_L2_moment).toExponential(6)}</td>
                      </tr>
                      <tr>
                        <td>Tip deflection error</td>
                        <td>{Number(beam.results.tip_deflection_error).toExponential(6)}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
                <p style={{color:"#8ea5c1",fontSize:11,marginTop:12}}>
                  Source: {beam.source || "Wing-Spar Beam evaluation JSON"}.
                  Values are reported module evaluation outputs.
                </p>
              </div>
            </>
          )}

          {fluid?.status === "available" && (
            <>
              <h2 style={{margin:"30px 0 14px"}}>
                Module 4 · Fluid Flow Benchmark
              </h2>

              <div style={panel}>
                <div style={{
                  display:"flex",
                  justifyContent:"space-between",
                  gap:12,
                  flexWrap:"wrap"
                }}>
                  <div>
                    <h3 style={{margin:"0 0 6px"}}>Adam vs L-BFGS</h3>
                    <p style={{color:"#9db2cd",fontSize:12}}>
                      Mean relative L2 error · Lower is better
                    </p>
                  </div>
                  <span style={{color:"#43e4b3",fontWeight:800}}>
                    Benchmark data
                  </span>
                </div>

                {metricRows.map(metric => {
                  if (
                    !Number.isFinite(metric.adam) ||
                    !Number.isFinite(metric.lbfgs)
                  ) return null;

                  const max = Math.max(metric.adam,metric.lbfgs,0.0001);

                  return (
                    <div key={metric.name} className="ti-metric"
                      style={{marginTop:14}}>
                      <strong>{metric.name}</strong>

                      <div style={{
                        display:"flex",
                        justifyContent:"space-between",
                        fontSize:12,
                        marginTop:12
                      }}>
                        <span>Adam: {metric.adam.toFixed(4)}</span>
                        <span style={{color:"#43e4b3"}}>
                          L-BFGS: {metric.lbfgs.toFixed(4)}
                        </span>
                      </div>

                      <div className="ti-track">
                        <div className="ti-fill" style={{
                          width:`${metric.adam/max*100}%`,
                          background:"#f59e0b"
                        }}/>
                      </div>

                      <div className="ti-track">
                        <div className="ti-fill" style={{
                          width:`${metric.lbfgs/max*100}%`,
                          background:"#18d5a4"
                        }}/>
                      </div>
                    </div>
                  );
                })}

                <div style={{
                  display:"flex",
                  gap:20,
                  flexWrap:"wrap",
                  marginTop:16,
                  fontSize:12,
                  color:"#c5d8ef"
                }}>
                  <span>🟠 Adam</span>
                  <span>🟢 L-BFGS</span>
                </div>
              </div>

              <div className="ti-grid" style={{marginTop:16}}>
                <div style={panel}>
                  <p style={{color:"#9db2cd"}}>Adam lowest training loss</p>
                  <strong style={{fontSize:26}}>
                    {results.training?.adam_lowest_training_loss?.toFixed(6) ?? "N/A"}
                  </strong>
                </div>
                <div style={panel}>
                  <p style={{color:"#9db2cd"}}>L-BFGS final loss</p>
                  <strong style={{fontSize:26}}>
                    {results.training?.lbfgs_final_full_dataset_loss?.toFixed(6) ?? "N/A"}
                  </strong>
                </div>
                <div style={panel}>
                  <p style={{color:"#9db2cd"}}>Tests passed</p>
                  <strong style={{fontSize:26,color:"#43e4b3"}}>
                    {tests.passed ?? 0} / {(tests.passed ?? 0) + (tests.failed ?? 0)}
                  </strong>
                  <p style={{color:"#9db2cd",fontSize:12}}>
                    Failed: {tests.failed ?? 0}
                  </p>
                </div>
              </div>

              <div style={{...panel,marginTop:16}}>
                <h3>Benchmark comparison table</h3>
                <div style={{overflowX:"auto"}}>
                  <table className="ti-table">
                    <thead>
                      <tr>
                        <th>Metric</th>
                        <th>Adam</th>
                        <th>L-BFGS</th>
                      </tr>
                    </thead>
                    <tbody>
                      {metricRows.map(metric => (
                        <tr key={metric.name}>
                          <td>{metric.name}</td>
                          <td>{Number.isFinite(metric.adam) ? metric.adam.toFixed(4) : "N/A"}</td>
                          <td style={{color:"#43e4b3"}}>
                            {Number.isFinite(metric.lbfgs) ? metric.lbfgs.toFixed(4) : "N/A"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {Array.isArray(results.limitations) && (
                <div style={{...panel,marginTop:16}}>
                  <h3>Benchmark limitations</h3>
                  <ul style={{color:"#c5d8ef",lineHeight:1.8}}>
                    {results.limitations.map((item,index) => (
                      <li key={index}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}

              <p style={{color:"#8ea5c1",fontSize:11,marginTop:12}}>
                These are supplied benchmark results, not live inference from the dashboard.
              </p>
            </>
          )}
        </>
      )}
    </section>
  );
}

// ======================================================
// 10. MAIN APPLICATION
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
  const isTeamIntegration = activePage === "Team Integration";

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
        
        <div className="page-content">

          {/* TEAM MODULE INTEGRATION */}

          {isTeamIntegration ? (
            <TeamIntegrationPage />

          /* LOSS ANALYSIS */

          ) : isLossAnalysis ? (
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
              backendStatus={backendStatus}
              onRefresh={() => setLastUpdated(new Date().toLocaleTimeString())}
            />

          /* ALARMS */

          ) : isAlarms ? (
            <AlarmPage
              readings={readings}
              alarmHistory={alarmHistory}
              backendAlarms={backendAlarms}
              backendStatus={backendStatus}
              lastUpdated={lastUpdated}
              onRefresh={() => setLastUpdated(new Date().toLocaleTimeString())}
            />

          /* OVERVIEW */

          ) : (
            <OverviewPage
              readings={readings}
              history={history}
              lastUpdated={lastUpdated}
              backendStatus={backendStatus}
              backendError={backendError}
              backendMonitoring={backendMonitoring}
              backendAlarms={backendAlarms}
              alarmHistory={alarmHistory}
              onNavigate={setActivePage}
            />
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
