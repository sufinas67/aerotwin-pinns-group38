function escapeCsvCell(value) {
  const str = String(value ?? "");
  if (str.includes(",") || str.includes('"') || str.includes("\n")) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function exportEvaluationMetricsCsv(data) {
  const { snapshots, meanErrors } = data;

  const headers = [
    "Snapshot",
    "Time (t)",
    "Adam rel_l2_u",
    "L-BFGS rel_l2_u",
    "Adam rel_l2_v",
    "L-BFGS rel_l2_v",
    "Adam rel_l2_p_centered",
    "L-BFGS rel_l2_p_centered",
  ];

  const rows = snapshots.map((s) => [
    s.index,
    s.time.toFixed(1),
    s.adam.relL2U.toFixed(4),
    s.lbfgs.relL2U.toFixed(4),
    s.adam.relL2V.toFixed(4),
    s.lbfgs.relL2V.toFixed(4),
    s.adam.relL2P.toFixed(4),
    s.lbfgs.relL2P.toFixed(4),
  ]);

  rows.push([
    "Mean",
    "-",
    meanErrors.adam.relL2U.toFixed(4),
    meanErrors.lbfgs.relL2U.toFixed(4),
    meanErrors.adam.relL2V.toFixed(4),
    meanErrors.lbfgs.relL2V.toFixed(4),
    meanErrors.adam.relL2P.toFixed(4),
    meanErrors.lbfgs.relL2P.toFixed(4),
  ]);

  const csvBody = [headers, ...rows]
    .map((row) => row.map(escapeCsvCell).join(","))
    .join("\r\n");

  // UTF-8 BOM ensures Excel opens the CSV cleanly with proper encoding
  const blob = new Blob(["\uFEFF" + csvBody], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "AeroTwin_Module4_Evaluation_Metrics.csv";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
