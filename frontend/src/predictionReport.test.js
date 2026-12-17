import assert from 'node:assert/strict';
import test from 'node:test';

import {
  createPredictionReportDocument,
  isVerifiedExplanation
} from './predictionReport.js';

const prediction = {
  prediction: 1,
  result: 'Failure',
  failure_probability: 0.8972,
  model: 'Random Forest'
};

const readings = {
  machine_type: 'L',
  air_temperature: 301.25,
  process_temperature: 312.5,
  rotational_speed: 1487,
  torque: 42.75,
  tool_wear: 125
};

const explanation = {
  prediction: 1,
  result: 'Failure',
  base_value: 0.25,
  predicted_failure_probability: 0.897169,
  additivity_error: 0,
  feature_contributions: [
    { feature: 'Machine Type', value: 'L', contribution: 0.1 },
    { feature: 'Air temperature [K]', value: 301.25, contribution: 0.2 },
    { feature: 'Process temperature [K]', value: 312.5, contribution: 0.15 },
    { feature: 'Rotational speed [rpm]', value: 1487, contribution: 0.1 },
    { feature: 'Torque [Nm]', value: 42.75, contribution: 0.08 },
    { feature: 'Tool wear [min]', value: 125, contribution: 0.017169 }
  ]
};

function createSnapshot(explanationStatus = 'available', reportExplanation = explanation) {
  return {
    readings,
    prediction,
    explanationStatus,
    explanation: reportExplanation
  };
}

test('verified explanation matches prediction and its additive probability', () => {
  assert.equal(isVerifiedExplanation(explanation, prediction), true);

  const mismatchedExplanation = {
    ...explanation,
    predicted_failure_probability: 0.8
  };
  assert.equal(isVerifiedExplanation(mismatchedExplanation, prediction), false);
});

test('PDF contains the stored prediction and submitted readings', async () => {
  const { document, filename } = await createPredictionReportDocument(
    createSnapshot(),
    new Date(2026, 11, 17, 17, 13)
  );
  const pdf = document.output();
  const encodedTitle = pdf.match(/\/Title\s*\(([^)]*)\)/)?.[1];
  assert.ok(encodedTitle);
  const titleBytes = Uint8Array.from(
    [...encodedTitle].map((character) => character.charCodeAt(0))
  );
  const metadataTitle = new TextDecoder('utf-16be').decode(titleBytes.subarray(2));

  assert.match(filename, /^PrediCore-Report-\d{8}-\d{4}\.pdf$/);
  assert.match(metadataTitle, /^PrediCore — AI-Powered Predictive Maintenance System/);
  assert.doesNotMatch(metadataTitle, /Neural[- ]Havoc/i);
  assert.match(pdf, /PREDICORE/);
  assert.match(pdf, /Predict Smart\. Prevent Downtime\./);
  assert.doesNotMatch(pdf, /Neural[- ]Havoc/i);
  assert.match(pdf, /PREDICTION REPORT/);
  assert.match(pdf, /Failure/);
  assert.match(pdf, /0\.8972/);
  assert.match(pdf, /Random Forest/);
  assert.match(pdf, /301\.25 K/);
  assert.match(pdf, /312\.5 K/);
  assert.match(pdf, /1487 RPM/);
  assert.match(pdf, /42\.75 Nm/);
  assert.match(pdf, /125 minutes/);
  assert.match(pdf, /SHAP base value/);
  assert.match(pdf, /Verified/);
  assert.match(pdf, /synthetic dataset/);
  assert.match(pdf, /not real-world causes/);
});

test('PDF clearly omits unavailable SHAP contributions', async () => {
  const { document } = await createPredictionReportDocument(
    createSnapshot('unavailable', null),
    new Date(2026, 11, 17, 17, 13)
  );
  const pdf = document.output();

  assert.match(pdf, /SHAP explanation was unavailable/);
  assert.match(pdf, /Unavailable/);
  assert.match(pdf, /Not verified/);
  assert.doesNotMatch(pdf, /0\.017169/);
});

test('PDF marks a still-pending explanation without inventing contributions', async () => {
  const { document } = await createPredictionReportDocument(
    createSnapshot('loading', null),
    new Date(2026, 11, 17, 17, 13)
  );

  assert.match(
    document.output(),
    /SHAP explanation was still pending when this report was generated/
  );
});
