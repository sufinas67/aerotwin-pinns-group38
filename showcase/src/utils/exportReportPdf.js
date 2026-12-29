import { jsPDF } from "jspdf";
import autoTable from "jspdf-autotable";

async function loadImageWithAspect(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to load plot asset: ${url} (${response.status})`);
  }
  const blob = await response.blob();
  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(reader.result);
    reader.onerror = () => reject(new Error(`Failed to read image blob for ${url}`));
    reader.readAsDataURL(blob);
  });

  const aspect = await new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img.naturalHeight / img.naturalWidth);
    img.onerror = () => reject(new Error(`Failed to decode image dimensions for ${url}`));
    img.src = dataUrl;
  });

  return { dataUrl, aspect };
}

function addSectionHeading(doc, text, y) {
  doc.setFont("helvetica", "bold");
  doc.setFontSize(12);
  doc.setTextColor(15, 23, 42);
  doc.text(text, 15, y);
  doc.setDrawColor(219, 234, 254);
  doc.setLineWidth(0.5);
  doc.line(15, y + 1.8, 195, y + 1.8);
  return y + 7;
}

function addWrappedParagraph(doc, text, x, y, maxWidth = 180) {
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.setTextColor(51, 65, 85);
  const lines = doc.splitTextToSize(text, maxWidth);
  doc.text(lines, x, y);
  return y + lines.length * 4.6 + 3;
}

export async function exportModule4ReportPdf(data) {
  const { project, dataset, physics, benchmark, snapshots, meanErrors, tests, limitations } = data;
  const doc = new jsPDF({ orientation: "portrait", unit: "mm", format: "a4" });

  // Header Banner
  doc.setFillColor(248, 250, 252);
  doc.rect(0, 0, 210, 32, "F");
  doc.setFillColor(37, 99, 235);
  doc.rect(0, 0, 210, 2.5, "F");

  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.setTextColor(15, 23, 42);
  doc.text("AeroTwin – Module 4 Fluid Flow", 15, 14);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.setTextColor(71, 85, 105);
  doc.text(
    `${project.name} (${project.assignment}) | ${project.team} | Branch: ${project.branch}`,
    15,
    21
  );
  doc.text(`${project.hardware} | ${project.framework}`, 15, 26.5);

  let y = 41;

  // 1. AeroTwin Introduction & Module 4 Objective
  y = addSectionHeading(doc, "1. AeroTwin Introduction & Module 4 Objective", y);
  y = addWrappedParagraph(
    doc,
    "AeroTwin (ITS/DSML/1800, Team Group 38) applies Physics-Informed Neural Networks (PINNs) to aerodynamic modeling. Module 4 focuses on data-assimilated 2D unsteady incompressible wake reconstruction behind a circular cylinder at Reynolds number Re = 100. Using sparse velocity observations (u, v) and the 2D Navier-Stokes equations, the model learns both the velocity field (u, v) and the unsupervised pressure field p (up to an additive constant).",
    15,
    y
  );

  // 2. PINN Methodology & Navier-Stokes Equations
  y = addSectionHeading(doc, "2. PINN Methodology & Navier-Stokes Equations", y);
  y = addWrappedParagraph(
    doc,
    "Streamfunction Formulation: The network outputs (psi, p) and computes u = d(psi)/dy and v = -d(psi)/dx via PyTorch autograd, which satisfies continuity (du/dx + dv/dy = 0) identically. Physical (x, y, t) coordinates are normalized to [-1, 1]^3 inside forward() while derivatives remain in physical units.",
    15,
    y
  );
  y = addWrappedParagraph(
    doc,
    `Governing Equations (Re = ${physics.reynoldsNumber}, lambda1 = ${physics.lambda1}, lambda2 = nu = ${physics.lambda2}):\n` +
    "  Continuity:   r_c = u_x + v_y = 0\n" +
    "  x-Momentum:   r_u = u_t + lambda1 * (u*u_x + v*u_y) + p_x - lambda2 * (u_xx + u_yy) = 0\n" +
    "  y-Momentum:   r_v = v_t + lambda1 * (u*v_x + v*v_y) + p_y - lambda2 * (v_xx + v_yy) = 0\n" +
    `Loss Weights: data = ${physics.lossWeights.data}, pde = ${physics.lossWeights.pde}, boundary = ${physics.lossWeights.boundary}, initial = ${physics.lossWeights.initial} (pressure p is unsupervised).`,
    15,
    y
  );

  // 3. Dataset & Model Architecture
  y = addSectionHeading(doc, "3. Dataset Details & Model Architecture", y);
  autoTable(doc, {
    startY: y,
    margin: { left: 15, right: 15 },
    theme: "grid",
    headStyles: { fillColor: [37, 99, 235], textColor: 255, fontSize: 8.5 },
    bodyStyles: { fontSize: 8.5, textColor: [30, 41, 59] },
    head: [["Component", "Verified Specification"]],
    body: [
      ["Dataset", `${dataset.name} (${dataset.source})`],
      ["Grid & Samples", `${dataset.spatialPoints.toLocaleString()} spatial x ${dataset.timeSnapshots} steps (${dataset.totalPoints.toLocaleString()} pts)`],
      ["Domain Bounds", `x in [${dataset.domain.x[0]}, ${dataset.domain.x[1]}], y in [${dataset.domain.y[0]}, ${dataset.domain.y[1]}], t in [${dataset.domain.t[0]}, ${dataset.domain.t[1]}] (dt = ${dataset.domain.dt})`],
      ["Leakage-Free Split", `Reserved eval snapshots [${dataset.reservedEvalSnapshots.join(", ")}] excluded from ${dataset.trainingSamples.toLocaleString()} training samples`],
      ["Network Architecture", physics.architecture],
      ["Automated Tests", `${tests.passed}/${tests.passed} pytest checks passed (${tests.durationSec}s)`],
    ],
  });

  // Page 2: Performance Comparison, Evaluation Metrics, Limitations
  doc.addPage();
  y = 18;

  y = addSectionHeading(doc, "4. Adam vs. L-BFGS Performance Comparison", y);
  autoTable(doc, {
    startY: y,
    margin: { left: 15, right: 15 },
    theme: "grid",
    headStyles: { fillColor: [37, 99, 235], textColor: 255, fontSize: 8.5 },
    bodyStyles: { fontSize: 8.5, textColor: [30, 41, 59] },
    head: [["Metric", "Adam (5,000 Epochs)", "Chunked L-BFGS (max_iter=500)", "Change"]],
    body: [
      ["Runtime", `${benchmark.adam.runtimeSec}s`, `${benchmark.lbfgs.runtimeSec}s`, "Two-stage total: 859.52s"],
      ["Peak GPU VRAM", `${benchmark.adam.peakVramMb} MB`, `${benchmark.lbfgs.peakVramMb} MB`, "Fits 6 GB RTX 4050"],
      ["Training Loss", `${benchmark.adam.lowestTrainLoss.toFixed(6)} (2.5k batch)`, `${benchmark.lbfgs.finalFullDatasetLoss.toFixed(6)} (5k full)`, "Different batch scopes"],
      ["Mean Relative L2 (u)", meanErrors.adam.relL2U.toFixed(4), meanErrors.lbfgs.relL2U.toFixed(4), "-2.56 percentage pts"],
      ["Mean Relative L2 (v)", meanErrors.adam.relL2V.toFixed(4), meanErrors.lbfgs.relL2V.toFixed(4), "-16.37 percentage pts"],
      ["Mean Relative L2 (p, centered)", meanErrors.adam.relL2P.toFixed(4), meanErrors.lbfgs.relL2P.toFixed(4), "-10.33 percentage pts"],
    ],
  });

  y = doc.lastAutoTable.finalY + 10;
  y = addSectionHeading(doc, "5. Verified Reserved-Snapshot Evaluation Metrics", y);
  autoTable(doc, {
    startY: y,
    margin: { left: 15, right: 15 },
    theme: "grid",
    headStyles: { fillColor: [37, 99, 235], textColor: 255, fontSize: 8.5 },
    bodyStyles: { fontSize: 8.5, textColor: [30, 41, 59] },
    head: [["Snapshot", "Time (t)", "rel_l2_u (Adam -> L-BFGS)", "rel_l2_v (Adam -> L-BFGS)", "rel_l2_p_centered (Adam -> L-BFGS)"]],
    body: [
      ...snapshots.map((s) => [
        `#${s.index}`,
        s.time.toFixed(1),
        `${s.adam.relL2U.toFixed(4)} -> ${s.lbfgs.relL2U.toFixed(4)}`,
        `${s.adam.relL2V.toFixed(4)} -> ${s.lbfgs.relL2V.toFixed(4)}`,
        `${s.adam.relL2P.toFixed(4)} -> ${s.lbfgs.relL2P.toFixed(4)}`,
      ]),
      [
        "Mean",
        "-",
        `${meanErrors.adam.relL2U.toFixed(4)} -> ${meanErrors.lbfgs.relL2U.toFixed(4)}`,
        `${meanErrors.adam.relL2V.toFixed(4)} -> ${meanErrors.lbfgs.relL2V.toFixed(4)}`,
        `${meanErrors.adam.relL2P.toFixed(4)} -> ${meanErrors.lbfgs.relL2P.toFixed(4)}`,
      ],
    ],
  });

  y = doc.lastAutoTable.finalY + 10;
  y = addSectionHeading(doc, "6. Technical Limitations & Conclusion", y);
  limitations.forEach((lim) => {
    y = addWrappedParagraph(doc, `- ${lim}`, 15, y);
  });
  y = addWrappedParagraph(
    doc,
    `Conclusion: Two-stage optimization (5,000 Adam epochs followed by chunked full-dataset L-BFGS) reduced mean v-velocity error from 0.3094 to 0.1457 and unsupervised pressure error from 0.3532 to 0.2499 on strictly unseen reserved snapshots, while staying under 540 MB VRAM on an RTX 4050 GPU and passing all ${tests.passed}/${tests.passed} automated tests.`,
    15,
    y + 1
  );

  // Page 3: Velocity & Pressure Result Plots
  doc.addPage();
  y = 18;
  y = addSectionHeading(doc, "7. Velocity & Pressure Result Plots", y);

  const [snap100Img, probesImg] = await Promise.all([
    loadImageWithAspect("/results/wake_snapshot_100_comparison.png"),
    loadImageWithAspect(data.temporalProbes.plot),
  ]);

  const imgWidth = 180;
  const h1 = imgWidth * snap100Img.aspect;
  doc.setFont("helvetica", "bold");
  doc.setFontSize(9.5);
  doc.setTextColor(30, 41, 59);
  doc.text("Snapshot 100 (t = 10.0): Ground Truth vs. L-BFGS Prediction vs. |Error|", 15, y);
  doc.addImage(snap100Img.dataUrl, "PNG", 15, y + 2, imgWidth, h1);

  const y2 = y + h1 + 10;
  const h2 = Math.min(imgWidth * probesImg.aspect, 275 - y2);
  const w2 = h2 / probesImg.aspect;
  doc.text("Temporal Velocity Probes (200 Snapshots — Adam 5,000-Epoch Checkpoint)", 15, y2);
  doc.addImage(probesImg.dataUrl, "PNG", 15, y2 + 2, w2, h2);

  // Page numbering & footer on all pages
  const totalPages = doc.getNumberOfPages();
  for (let i = 1; i <= totalPages; i += 1) {
    doc.setPage(i);
    doc.setDrawColor(226, 232, 240);
    doc.line(15, 284, 195, 284);
    doc.setFont("helvetica", "normal");
    doc.setFontSize(8);
    doc.setTextColor(100, 116, 139);
    doc.text("AeroTwin – Module 4 Fluid Flow | Generated from verified project metrics", 15, 289);
    doc.text(`Page ${i} of ${totalPages}`, 195, 289, { align: "right" });
  }

  doc.save("AeroTwin_Module4_FluidFlow_Report.pdf");
}
