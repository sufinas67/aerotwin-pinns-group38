import { Activity, BarChart3, BookOpen, Cpu, Gauge, LayoutDashboard, Waves } from "lucide-react";

const TABS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "velocity", label: "Velocity", icon: Waves },
  { id: "pressure", label: "Pressure", icon: Gauge },
  { id: "wake-dynamics", label: "Wake Dynamics", icon: Activity },
  { id: "training", label: "Training", icon: Cpu },
  { id: "evaluation", label: "Evaluation", icon: BarChart3 },
  { id: "insights", label: "Insights", icon: BookOpen },
];

export default function Navigation({ activeTab, onSelectTab }) {
  return (
    <nav aria-label="Dashboard tabs" className="border-b border-slate-200 bg-slate-50/70">
      <div className="mx-auto flex max-w-6xl flex-wrap gap-1 px-4 sm:px-6">
        {TABS.map(({ id, label, icon: Icon }) => {
          const isActive = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onSelectTab(id)}
              aria-current={isActive ? "page" : undefined}
              className={`relative flex items-center gap-2 border-b-2 px-3.5 py-3 text-sm whitespace-nowrap transition-colors duration-150 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500/60 focus-visible:ring-inset sm:px-4 ${
                isActive
                  ? "border-blue-600 bg-white font-semibold text-blue-600"
                  : "border-transparent font-medium text-slate-600 hover:bg-slate-100/70 hover:text-slate-900"
              }`}
            >
              <Icon className={`h-4 w-4 ${isActive ? "text-blue-600" : "text-slate-500"}`} />
              {label}
            </button>
          );
        })}
      </div>
    </nav>
  );
}
