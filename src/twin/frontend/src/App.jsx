
import React, { useEffect, useState } from "react";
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
  RefreshCw,
} from "lucide-react";

const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Model Comparison", icon: Brain },
  { name: "Sensor Monitoring", icon: Activity },
  { name: "Alarms", icon: Bell },
  { name: "Loss Analysis", icon: ChartLine },
];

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

function getStatus(value, warning, critical) {
  if (value >= critical) return "CRITICAL";
  if (value >= warning) return "WARNING";
  return "NORMAL";
}

function SensorChart({ values, color, min, max }) {
  const width = 600;
  const height = 150;
  const points = values.map((value, index) => {
    const x = (index / Math.max(values.length - 1, 1)) * width;
    const y = height - ((value - min) / (max - min)) * height;
    return `${x},${Math.max(5, Math.min(height - 5, y))}`;
  });

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="sensor-chart">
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

function MonitoringPage({ readings, history, lastUpdated }) {
  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">REAL-TIME SENSOR INTELLIGENCE</p>
          <h1>Sensor Monitoring</h1>
          <p>Monitor temperature, pressure and vibration sensor readings.</p>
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
          const status = getStatus(value, sensor.warning, sensor.critical);
          const Icon = sensor.icon;

          return (
            <article className="sensor-card" key={sensor.name}>
              <div className="sensor-card-heading">
                <div className="sensor-icon" style={{ color: sensor.color }}>
                  <Icon size={22} />
                </div>
                <span className={`status-pill ${status.toLowerCase()}`}>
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

              <p className="chart-caption">Recent sensor readings</p>
            </article>
          );
        })}
      </section>

      <section className="monitor-summary">
        <h2>Sensor Health Summary</h2>
        <div className="summary-grid">
          {["NORMAL", "WARNING", "CRITICAL"].map((status) => {
            const count = sensorConfig.filter(
              (sensor) =>
                getStatus(
                  readings[sensor.name],
                  sensor.warning,
                  sensor.critical
                ) === status
            ).length;

            return (
              <div className="summary-item" key={status}>
                <span className={`summary-dot ${status.toLowerCase()}`} />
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

function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [sidebarOpen, setSidebarOpen] = useState(true);

  const [readings, setReadings] = useState({
    Temperature: 750,
    Pressure: 12,
    Vibration: 3.5,
  });

  const [history, setHistory] = useState({
    Temperature: Array(20).fill(750),
    Pressure: Array(20).fill(12),
    Vibration: Array(20).fill(3.5),
  });

  const [lastUpdated, setLastUpdated] = useState("--");

  useEffect(() => {
    const interval = setInterval(() => {
      setReadings((previous) => {
        const next = {
          Temperature: Math.max(
            650,
            Math.min(950, previous.Temperature + (Math.random() - 0.48) * 35)
          ),
          Pressure: Math.max(
            8,
            Math.min(23, previous.Pressure + (Math.random() - 0.48) * 1.5)
          ),
          Vibration: Math.max(
            2,
            Math.min(10, previous.Vibration + (Math.random() - 0.48) * 0.8)
          ),
        };

        setHistory((oldHistory) => ({
          Temperature: [...oldHistory.Temperature.slice(1), next.Temperature],
          Pressure: [...oldHistory.Pressure.slice(1), next.Pressure],
          Vibration: [...oldHistory.Vibration.slice(1), next.Vibration],
        }));

        setLastUpdated(new Date().toLocaleTimeString());
        return next;
      });
    }, 2000);

    return () => clearInterval(interval);
  }, []);

  const isMonitoring = activePage === "Sensor Monitoring";

  const pageInfo = {
    "Model Comparison": {
      title: "PINN vs Neural Network",
      description: "Compare physics-informed and plain neural network performance.",
      cards: ["PINN Model", "Plain Neural Network", "Performance Metrics"],
    },
    Alarms: {
      title: "Threshold-based Alarms",
      description: "Review sensor warnings and critical alerts.",
      cards: ["Active Alarms", "Warnings", "Critical Alerts"],
    },
    "Loss Analysis": {
      title: "Loss Weighting Analysis",
      description: "Study the effect of different loss weights on model performance.",
      cards: ["Data Loss", "Physics Loss", "Boundary Loss"],
    },
  };

  const page = pageInfo[activePage];

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "" : "sidebar-closed"}`}>
        <div className="sidebar-brand">
          <div className="brand-icon"><Plane size={22} /></div>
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
                className={`nav-item ${activePage === item.name ? "active" : ""}`}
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

      <main className="main-area">
        <header className="topbar">
          <button
            className="menu-button"
            onClick={() => setSidebarOpen(!sidebarOpen)}
            aria-label="Toggle sidebar"
          >
            {sidebarOpen ? <X size={20} /> : <Menu size={20} />}
          </button>

          <div className="breadcrumb">
            <span>AeroTwin</span>
            <span>/</span>
            <strong>{activePage}</strong>
          </div>

          <div className="system-status">
            <span className="status-dot"></span>
            System Online
          </div>
        </header>

        <div className="page-content">
          {isMonitoring ? (
            <MonitoringPage
              readings={readings}
              history={history}
              lastUpdated={lastUpdated}
            />
          ) : page ? (
            <>
              <section className="page-heading">
                <div>
                  <p className="eyebrow">AEROSPACE INTELLIGENCE PLATFORM</p>
                  <h1>{page.title}</h1>
                  <p>{page.description}</p>
                </div>
                <div className="demo-badge">DEMO MODE</div>
              </section>
              <section className="metric-grid">
                {page.cards.map((card) => (
                  <div className="metric-card" key={card}>
                    <span>{card}</span>
                    <h2>--</h2>
                    <small>Awaiting implementation</small>
                  </div>
                ))}
              </section>
            </>
          ) : (
            <>
              <section className="page-heading">
                <div>
                  <p className="eyebrow">AEROSPACE INTELLIGENCE PLATFORM</p>
                  <h1>Digital Twin Dashboard</h1>
                  <p>
                    Monitor model performance, sensor health and simulation
                    experiments in one place.
                  </p>
                </div>
                <div className="demo-badge">DEMO MODE</div>
              </section>
              <section className="metric-grid">
                <div className="metric-card">
                  <span>Model Status</span><h2>Ready</h2>
                  <small>PINN / Neural Network</small>
                </div>
                <div className="metric-card">
                  <span>Sensor Channels</span><h2>03</h2>
                  <small>Temperature, pressure, vibration</small>
                </div>
                <div className="metric-card">
                  <span>Active Alarms</span><h2>--</h2>
                  <small>Monitoring integration pending</small>
                </div>
                <div className="metric-card">
                  <span>Experiments</span><h2>03</h2>
                  <small>Illustrative experiments</small>
                </div>
              </section>
            </>
          )}

          <footer>AeroTwin · Group 38 · Digital Twin Module</footer>
        </div>
      </main>
    </div>
  );
}

export default App;
