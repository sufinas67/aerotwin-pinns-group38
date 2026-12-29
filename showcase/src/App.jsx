import { useState } from "react";
import Header from "./components/Header";
import Navigation from "./components/Navigation";
import projectData from "./data/projectData.json";
import Overview from "./pages/Overview";
import Velocity from "./pages/Velocity";
import Pressure from "./pages/Pressure";
import WakeDynamics from "./pages/WakeDynamics";
import Training from "./pages/Training";
import Evaluation from "./pages/Evaluation";
import Insights from "./pages/Insights";

const PAGE_MAP = {
  overview: Overview,
  velocity: Velocity,
  pressure: Pressure,
  "wake-dynamics": WakeDynamics,
  training: Training,
  evaluation: Evaluation,
  insights: Insights,
};

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const ActivePage = PAGE_MAP[activeTab] || Overview;

  return (
    <div className="min-h-screen bg-white text-slate-900">
      <Header project={projectData.project} />
      <Navigation activeTab={activeTab} onSelectTab={setActiveTab} />
      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-8">
        <ActivePage data={projectData} />
      </main>
    </div>
  );
}
