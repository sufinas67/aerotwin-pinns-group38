import { Wind } from "lucide-react";

export default function Header({ project }) {
  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6 sm:py-5">
        <div className="flex items-center gap-3.5">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-blue-50 text-blue-600 ring-1 ring-blue-100">
            <Wind className="h-5 w-5" />
          </div>
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              {project.name} · {project.assignment} · {project.team}
            </p>
            <h1 className="text-xl font-semibold tracking-tight text-slate-900">
              AeroTwin Fluid Flow Simulation
            </h1>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs font-medium">
          <span className="rounded-full bg-blue-50 px-3 py-1 text-blue-700 ring-1 ring-blue-200">
            Module 4 · {project.branch}
          </span>
          <span className="rounded-full bg-slate-100 px-3 py-1 text-slate-700">
            Re = 100
          </span>
          <span className="rounded-full bg-slate-100 px-3 py-1 text-slate-700">
            NVIDIA RTX 4050
          </span>
        </div>
      </div>
    </header>
  );
}
