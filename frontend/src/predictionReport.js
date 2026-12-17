const ADDITIVITY_TOLERANCE = 1e-10;
const FEATURE_NAMES = [
  'Machine Type',
  'Air temperature [K]',
  'Process temperature [K]',
  'Rotational speed [rpm]',
  'Torque [Nm]',
  'Tool wear [min]'
];
const READING_ROWS = [
  ['Machine type', 'machine_type', ''],
  ['Air temperature', 'air_temperature', 'K'],
  ['Process temperature', 'process_temperature', 'K'],
  ['Rotational speed', 'rotational_speed', 'RPM'],
  ['Torque', 'torque', 'Nm'],
  ['Tool wear', 'tool_wear', 'minutes']
];

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

export function isVerifiedExplanation(explanation, prediction) {
  if (
    !explanation ||
    typeof explanation !== 'object' ||
    !prediction ||
    explanation.prediction !== prediction.prediction ||
    explanation.result !== prediction.result ||
    !isFiniteNumber(explanation.base_value) ||
    !isFiniteNumber(explanation.predicted_failure_probability) ||
    !isFiniteNumber(explanation.additivity_error) ||
    explanation.additivity_error > ADDITIVITY_TOLERANCE ||
    !Array.isArray(explanation.feature_contributions) ||
    explanation.feature_contributions.length !== FEATURE_NAMES.length
  ) {
    return false;
  }

  const contributions = explanation.feature_contributions;
  if (!contributions.every((item, index) => (
    item &&
    item.feature === FEATURE_NAMES[index] &&
    isFiniteNumber(item.contribution) &&
    (index === 0
      ? typeof item.value === 'string'
      : isFiniteNumber(item.value))
  ))) {
    return false;
  }

  const predictionProbability = prediction.failure_probability;
  const probabilityMatchesPrediction = (
    isFiniteNumber(predictionProbability) &&
    Math.abs(
      explanation.predicted_failure_probability - predictionProbability
    ) <= 0.000050001
  );
  const reconstructedProbability = explanation.base_value + contributions.reduce(
    (total, item) => total + item.contribution,
    0
  );

  return (
    probabilityMatchesPrediction &&
    Math.abs(
      reconstructedProbability - explanation.predicted_failure_probability
    ) <= ADDITIVITY_TOLERANCE
  );
}

export function preloadPredictionReport() {
  return import('jspdf');
}

function validateReportSnapshot(snapshot) {
  if (!snapshot || !snapshot.readings || !snapshot.prediction) {
    throw new Error('A successful prediction snapshot is required.');
  }

  const { readings, prediction } = snapshot;
  if (
    !['L', 'M', 'H'].includes(readings.machine_type) ||
    !READING_ROWS.slice(1).every(([, field]) => isFiniteNumber(readings[field])) ||
    (prediction.prediction !== 0 && prediction.prediction !== 1) ||
    typeof prediction.result !== 'string' ||
    typeof prediction.model !== 'string' ||
    !isFiniteNumber(prediction.failure_probability) ||
    prediction.failure_probability < 0 ||
    prediction.failure_probability > 1
  ) {
    throw new Error('The saved prediction report data is invalid.');
  }
}

function formatReading(value, unit) {
  const reading = String(value);
  return unit ? `${reading} ${unit}` : reading;
}

function formatProbability(probability) {
  return `${probability.toFixed(4)} (${(probability * 100).toFixed(2)}%)`;
}

function createFilename(date) {
  const pad = (value) => String(value).padStart(2, '0');
  const datePart = [
    date.getFullYear(),
    pad(date.getMonth() + 1),
    pad(date.getDate())
  ].join('');
  const timePart = `${pad(date.getHours())}${pad(date.getMinutes())}`;
  return `PrediCore-Report-${datePart}-${timePart}.pdf`;
}

export async function createPredictionReportDocument(
  snapshot,
  generatedAt = new Date()
) {
  validateReportSnapshot(snapshot);
  if (!(generatedAt instanceof Date) || Number.isNaN(generatedAt.getTime())) {
    throw new Error('A valid report generation date is required.');
  }

  const { jsPDF } = await import('jspdf');
  const { readings, prediction } = snapshot;
  const explanation = snapshot.explanationStatus === 'available' &&
    isVerifiedExplanation(snapshot.explanation, prediction)
    ? snapshot.explanation
    : null;
  const document = new jsPDF({ unit: 'mm', format: 'a4' });
  const pageWidth = document.internal.pageSize.getWidth();
  const pageHeight = document.internal.pageSize.getHeight();
  const margin = 18;
  const contentWidth = pageWidth - margin * 2;
  let cursorY = 57;

  document.setProperties({
    title: 'PrediCore — AI-Powered Predictive Maintenance System | Prediction Report',
    subject: 'Machine failure prediction report',
    creator: 'PrediCore'
  });

  document.setFillColor(30, 20, 52);
  document.rect(0, 0, pageWidth, 45, 'F');
  document.setTextColor(255, 255, 255);
  document.setFont('helvetica', 'bold');
  document.setFontSize(20);
  document.text('PREDICORE', margin, 17);
  document.setFontSize(12);
  document.text('PREDICTION REPORT', margin, 26);
  document.setFont('helvetica', 'normal');
  document.setFontSize(9);
  document.setTextColor(222, 215, 239);
  document.text(
    `Generated ${new Intl.DateTimeFormat(undefined, {
      dateStyle: 'medium',
      timeStyle: 'short'
    }).format(generatedAt)}`,
    margin,
    37
  );

  function ensureSpace(height) {
    if (cursorY + height > pageHeight - margin) {
      document.addPage();
      cursorY = margin;
    }
  }

  function drawSectionHeading(title) {
    ensureSpace(13);
    document.setTextColor(65, 43, 112);
    document.setFont('helvetica', 'bold');
    document.setFontSize(12);
    document.text(title, margin, cursorY);
    cursorY += 3;
    document.setDrawColor(205, 195, 226);
    document.setLineWidth(0.35);
    document.line(margin, cursorY, pageWidth - margin, cursorY);
    cursorY += 7;
  }

  function drawTable(headers, rows, columnWidths) {
    const rowHeight = 8;
    ensureSpace(rowHeight * (rows.length + 1) + 2);
    let rowY = cursorY;
    let x = margin;

    document.setFillColor(65, 43, 112);
    document.rect(margin, rowY - 5, contentWidth, rowHeight, 'F');
    document.setFont('helvetica', 'bold');
    document.setFontSize(8.5);
    document.setTextColor(255, 255, 255);
    headers.forEach((header, index) => {
      document.text(header, x + 3, rowY);
      x += columnWidths[index];
    });
    rowY += rowHeight;

    rows.forEach((row, rowIndex) => {
      x = margin;
      document.setFillColor(
        rowIndex % 2 === 0 ? 247 : 255,
        rowIndex % 2 === 0 ? 245 : 255,
        rowIndex % 2 === 0 ? 251 : 255
      );
      document.rect(margin, rowY - 5, contentWidth, rowHeight, 'F');
      document.setFont('helvetica', 'normal');
      document.setFontSize(8.5);
      document.setTextColor(38, 34, 49);
      row.forEach((cell, index) => {
        document.text(String(cell), x + 3, rowY, {
          maxWidth: columnWidths[index] - 6
        });
        x += columnWidths[index];
      });
      rowY += rowHeight;
    });

    cursorY = rowY + 4;
  }

  function drawParagraph(text) {
    const lines = document.splitTextToSize(text, contentWidth);
    const lineHeight = 4.5;
    ensureSpace(lines.length * lineHeight + 3);
    document.setFont('helvetica', 'normal');
    document.setFontSize(9);
    document.setTextColor(65, 61, 76);
    document.text(lines, margin, cursorY);
    cursorY += lines.length * lineHeight + 4;
  }

  drawSectionHeading('Prediction summary');
  drawTable(
    ['Result', 'Estimated failure probability', 'Model'],
    [[
      prediction.result,
      formatProbability(prediction.failure_probability),
      prediction.model
    ]],
    [43, 82, contentWidth - 125]
  );

  drawSectionHeading('Submitted machine readings');
  drawTable(
    ['Reading', 'Submitted value'],
    READING_ROWS.map(([label, field, unit]) => [
      label,
      formatReading(readings[field], unit)
    ]),
    [76, contentWidth - 76]
  );

  drawSectionHeading('SHAP feature contributions');
  if (explanation) {
    drawParagraph(
      'These values describe how the model features contribute to this prediction. They are not real-world causes or guarantees.'
    );
    drawTable(
      ['Feature', 'Submitted value', 'Contribution'],
      explanation.feature_contributions.map((item) => [
        item.feature,
        String(item.value),
        String(item.contribution)
      ]),
      [69, 48, contentWidth - 117]
    );
    drawTable(
      ['Additivity verification detail', 'Value'],
      [
        ['SHAP base value', String(explanation.base_value)],
        [
          'Unrounded probability from /explain',
          String(explanation.predicted_failure_probability)
        ],
        [
          'Verification status',
          `Verified; absolute error ${String(explanation.additivity_error)}`
        ],
        ['Absolute tolerance', String(ADDITIVITY_TOLERANCE)]
      ],
      [105, contentWidth - 105]
    );
  } else {
    drawParagraph(
      snapshot.explanationStatus === 'loading'
        ? 'SHAP explanation was still pending when this report was generated. No contributions are included.'
        : 'SHAP explanation was unavailable or failed verification. No contributions are included.'
    );
    drawTable(
      ['Additivity verification detail', 'Status'],
      [
        ['SHAP base value', 'Unavailable'],
        ['Verification status', 'Not verified - explanation unavailable']
      ],
      [105, contentWidth - 105]
    );
  }

  drawSectionHeading('Experimental data notice');
  drawParagraph(
    'This experimental prediction uses the AI4I 2020 synthetic dataset and is not validated for real-world industrial use. Predictions are estimates, not guarantees.'
  );
  drawParagraph(
    'SHAP values are model feature contributions, not real-world causes, explanations of physical mechanisms, or guarantees of machine failure.'
  );

  const pageCount = document.getNumberOfPages();
  for (let page = 1; page <= pageCount; page += 1) {
    document.setPage(page);
    document.setFont('helvetica', 'normal');
    document.setFontSize(8);
    document.setTextColor(111, 105, 125);
    document.text('PrediCore | Predict Smart. Prevent Downtime.', margin, pageHeight - 8);
    document.text(`${page} / ${pageCount}`, pageWidth - margin, pageHeight - 8, {
      align: 'right'
    });
  }

  return {
    document,
    filename: createFilename(generatedAt)
  };
}

export async function downloadPredictionReport(snapshot, generatedAt = new Date()) {
  const report = await createPredictionReportDocument(snapshot, generatedAt);
  report.document.save(report.filename);
  return report.filename;
}
