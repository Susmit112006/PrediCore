import assert from 'node:assert/strict';
import test from 'node:test';

import {
  getProbabilityDifference,
  isValidSimulationPrediction,
  validateSimulationReadings
} from './whatIfSimulator.js';

const validReadings = {
  machine_type: 'M',
  air_temperature: '300',
  process_temperature: '310',
  rotational_speed: '1500',
  torque: '40',
  tool_wear: '100'
};

test('accepts valid simulator readings and tool-wear boundaries', () => {
  assert.deepEqual(validateSimulationReadings(validReadings), {});
  assert.deepEqual(
    validateSimulationReadings({ ...validReadings, tool_wear: '0' }),
    {}
  );
  assert.deepEqual(
    validateSimulationReadings({ ...validReadings, tool_wear: '253' }),
    {}
  );
});

test('rejects invalid types, blank and non-finite readings, and API-incompatible zeros', () => {
  const errors = validateSimulationReadings({
    ...validReadings,
    machine_type: 'X',
    air_temperature: '',
    process_temperature: 'not-a-number',
    rotational_speed: 'Infinity',
    torque: '0',
    tool_wear: '253.1'
  });

  assert.deepEqual(Object.keys(errors).sort(), [
    'air_temperature',
    'machine_type',
    'process_temperature',
    'rotational_speed',
    'tool_wear',
    'torque'
  ]);
  assert.match(errors.torque, /greater than 0/);
  assert.match(errors.tool_wear, /between 0 and 253/);
});

test('rejects missing and malformed readings objects', () => {
  assert.equal(Object.keys(validateSimulationReadings(null)).length, 6);
  assert.ok(validateSimulationReadings({ ...validReadings, torque: 'NaN' }).torque);
});

test('accepts only well-formed prediction responses', () => {
  const validResponse = {
    prediction: 1,
    result: 'Failure',
    failure_probability: 0.7351,
    model: 'Random Forest'
  };
  assert.equal(isValidSimulationPrediction(validResponse), true);
  assert.equal(
    isValidSimulationPrediction({ ...validResponse, result: 'Normal' }),
    false
  );
  assert.equal(
    isValidSimulationPrediction({ ...validResponse, failure_probability: Infinity }),
    false
  );
  assert.equal(
    isValidSimulationPrediction({ ...validResponse, failure_probability: 1.1 }),
    false
  );
  assert.equal(isValidSimulationPrediction([]), false);
});

test('reports increased, decreased, and unchanged probability in percentage points', () => {
  const increased = getProbabilityDifference(0.25, 0.5);
  assert.equal(increased.direction, 'increased');
  assert.equal(increased.label, 'Estimated failure probability increased');
  assert.equal(increased.display, '+25.00 pp');

  const decreased = getProbabilityDifference(0.5, 0.25);
  assert.equal(decreased.direction, 'decreased');
  assert.equal(decreased.display, '-25.00 pp');

  const unchanged = getProbabilityDifference(0.5, 0.5);
  assert.equal(unchanged.direction, 'unchanged');
  assert.equal(unchanged.display, '0.00 pp');
});

test('rejects invalid probabilities when computing a difference', () => {
  assert.throws(
    () => getProbabilityDifference(0, Number.NaN),
    RangeError
  );
});
