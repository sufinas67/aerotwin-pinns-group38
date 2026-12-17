export default function MetricCard({ label, value, subtext, accent = false }) {
  return (
    <div
      className={`min-w-0 rounded-xl border bg-white p-5 shadow-xs transition-all duration-150 hover:shadow-sm ${
        accent
          ? "border-blue-200 ring-1 ring-blue-50 hover:border-blue-300"
          : "border-slate-200 hover:border-slate-300"
      }`}
    >
      <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</p>
      <p
        className={`mt-1.5 text-2xl font-semibold tracking-tight tabular-nums ${
          accent ? "text-blue-600" : "text-slate-900"
        }`}
      >
        {value}
      </p>
      {subtext ? <p className="mt-1 text-xs text-slate-500 tabular-nums">{subtext}</p> : null}
    </div>
  );
}
