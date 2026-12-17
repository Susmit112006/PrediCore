const POSITIVE_SENSOR_FIELDS = [
  ['air_temperature', 'Air temperature'],
  ['process_temperature', 'Process temperature'],
  ['rotational_speed', 'Rotational speed'],
  ['torque', 'Torque']
];

function getNumericInput(value) {
  if (typeof value !== 'string' && typeof value !== 'number') {
    return Number.NaN;
  }
  if (typeof value === 'string' && value.trim() === '') {
    return Number.NaN;
  }
  return Number(value);
}

export function validateSimulationReadings(readings) {
  const errors = {};

  if (!readings || typeof readings !== 'object') {
    return {
      machine_type: 'Choose a machine type: L, M, or H.',
      air_temperature: 'Enter a valid air temperature greater than 0.',
      process_temperature: 'Enter a valid process temperature greater than 0.',
      rotational_speed: 'Enter a valid rotational speed greater than 0.',
      torque: 'Enter a valid torque greater than 0.',
      tool_wear: 'Enter a valid tool wear value from 0 to 253.'
    };
  }

  if (!['L', 'M', 'H'].includes(readings.machine_type)) {
    errors.machine_type = 'Choose a machine type: L, M, or H.';
  }

  POSITIVE_SENSOR_FIELDS.forEach(([field, label]) => {
    const value = getNumericInput(readings[field]);
    if (!Number.isFinite(value)) {
      errors[field] = `Enter a valid ${label.toLowerCase()}.`;
    } else if (value <= 0) {
      errors[field] = `${label} must be greater than 0.`;
    }
  });

  const toolWear = getNumericInput(readings.tool_wear);
  if (!Number.isFinite(toolWear)) {
    errors.tool_wear = 'Enter a valid tool wear value.';
  } else if (toolWear < 0 || toolWear > 253) {
    errors.tool_wear = 'Tool wear must be between 0 and 253 minutes.';
  }

  return errors;
}

export function isValidSimulationPrediction(response) {
  return Boolean(
    response &&
    typeof response === 'object' &&
    !Array.isArray(response) &&
    (response.prediction === 0 || response.prediction === 1) &&
    response.result === (response.prediction === 1 ? 'Failure' : 'Normal') &&
    typeof response.model === 'string' &&
    response.model.length > 0 &&
    Number.isFinite(response.failure_probability) &&
    response.failure_probability >= 0 &&
    response.failure_probability <= 1
  );
}

export function getProbabilityDifference(baselineProbability, simulatedProbability) {
  const validProbabilities = [baselineProbability, simulatedProbability].every(
    (probability) => (
      Number.isFinite(probability) &&
      probability >= 0 &&
      probability <= 1
    )
  );
  if (!validProbabilities) {
    throw new RangeError('Failure probabilities must be finite values from 0 to 1.');
  }

  const deltaPercentagePoints = (simulatedProbability - baselineProbability) * 100;
  const direction = deltaPercentagePoints === 0
    ? 'unchanged'
    : deltaPercentagePoints > 0
      ? 'increased'
      : 'decreased';
  const prefix = deltaPercentagePoints > 0 ? '+' : '';
  const label = direction === 'unchanged'
    ? 'Estimated failure probability unchanged'
    : `Estimated failure probability ${direction}`;

  return {
    deltaPercentagePoints,
    direction,
    label,
    display: `${prefix}${deltaPercentagePoints.toFixed(2)} pp`
  };
}
