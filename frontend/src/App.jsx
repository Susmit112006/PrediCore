
import { useEffect, useRef, useState } from 'react';
import siteBackground from './assets/neural-havoc-bg.webp';
import {
  downloadPredictionReport,
  isVerifiedExplanation,
  preloadPredictionReport
} from './predictionReport';
import {
  getProbabilityDifference,
  isValidSimulationPrediction,
  validateSimulationReadings
} from './whatIfSimulator';
import './App.css';

const HISTORY_STORAGE_KEY = 'neural-havoc-prediction-history';
const THEME_STORAGE_KEY = 'neural-havoc-theme';
const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000'
).replace(/\/+$/, '');
const HISTORY_SENSOR_FIELDS = [
  'air_temperature',
  'process_temperature',
  'rotational_speed',
  'torque',
  'tool_wear'
];
const SIMULATION_NUMERIC_FIELDS = [
  { field: 'air_temperature', label: 'Air temperature', unit: 'K', placeholder: 'e.g. 300' },
  { field: 'process_temperature', label: 'Process temperature', unit: 'K', placeholder: 'e.g. 310' },
  { field: 'rotational_speed', label: 'Rotational speed', unit: 'RPM', placeholder: 'e.g. 1500' },
  { field: 'torque', label: 'Torque', unit: 'Nm', placeholder: 'e.g. 40' },
  { field: 'tool_wear', label: 'Tool wear', unit: 'minutes', placeholder: 'e.g. 100' }
];
const MACHINE_TYPE_OPTIONS = [
  { value: 'L', label: 'Low (L)' },
  { value: 'M', label: 'Medium (M)' },
  { value: 'H', label: 'High (H)' }
];
const ACTIVE_SECTION_LABELS = {
  overview: 'Overview',
  prediction: 'Machine analysis',
  simulator: 'What-if simulator',
  history: 'Prediction history'
};
const SECTION_ACTIVATION_OFFSET = 120;

function isValidHistoryEntry(entry) {
  if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
    return false;
  }

  const readings = entry.readings;
  return (
    readings &&
    typeof readings === 'object' &&
    ['L', 'M', 'H'].includes(readings.machine_type) &&
    HISTORY_SENSOR_FIELDS.every((field) => Number.isFinite(readings[field])) &&
    readings.air_temperature >= 0 &&
    readings.process_temperature >= 0 &&
    readings.rotational_speed >= 0 &&
    readings.torque >= 0 &&
    readings.tool_wear >= 0 &&
    readings.tool_wear <= 253 &&
    (entry.prediction === 0 || entry.prediction === 1) &&
    typeof entry.result === 'string' &&
    typeof entry.model === 'string' &&
    Number.isFinite(entry.failure_probability) &&
    entry.failure_probability >= 0 &&
    entry.failure_probability <= 1 &&
    typeof entry.timestamp === 'string' &&
    !Number.isNaN(Date.parse(entry.timestamp))
  );
}

function loadPredictionHistory() {
  try {
    const savedHistory = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (savedHistory === null) {
      return { entries: [], error: '' };
    }

    const parsedHistory = JSON.parse(savedHistory);
    if (!Array.isArray(parsedHistory)) {
      return {
        entries: [],
        error: 'Saved prediction history was invalid and has been ignored.'
      };
    }

    const entries = parsedHistory
      .filter(isValidHistoryEntry)
      .sort((first, second) => Date.parse(second.timestamp) - Date.parse(first.timestamp));
    return {
      entries,
      error: entries.length === parsedHistory.length
        ? ''
        : 'Invalid saved history entries were ignored.'
    };
  } catch {
    return {
      entries: [],
      error: 'Saved prediction history could not be read in this browser.'
    };
  }
}

function validateFormData(formData) {
  const errors = {};

  if (!['L', 'M', 'H'].includes(formData.machine_type)) {
    errors.machine_type = 'Choose a machine type: L, M, or H.';
  }

  const nonNegativeFields = [
    ['air_temperature', 'Air temperature'],
    ['process_temperature', 'Process temperature'],
    ['rotational_speed', 'Rotational speed'],
    ['torque', 'Torque']
  ];

  nonNegativeFields.forEach(([field, label]) => {
    const value = formData[field].trim();
    if (!value) {
      errors[field] = `${label} is required.`;
    } else if (!Number.isFinite(Number(value))) {
      errors[field] = `Enter a valid ${label.toLowerCase()}.`;
    } else if (Number(value) < 0) {
      errors[field] = `${label} cannot be negative.`;
    }
  });

  const toolWear = formData.tool_wear.trim();
  if (!toolWear) {
    errors.tool_wear = 'Tool wear is required.';
  } else if (!Number.isFinite(Number(toolWear))) {
    errors.tool_wear = 'Enter a valid tool wear value.';
  } else if (Number(toolWear) < 0 || Number(toolWear) > 253) {
    errors.tool_wear = 'Tool wear must be between 0 and 253 minutes.';
  }

  return errors;
}

function ThemeToggle({ theme, onToggle, className = '' }) {
  const nextTheme = theme === 'dark' ? 'light' : 'dark';

  return (
    <button
      type="button"
      className={`theme-toggle ${className}`}
      onClick={onToggle}
      aria-label={`Switch to ${nextTheme} mode`}
      aria-pressed={theme === 'dark'}
      title={`Switch to ${nextTheme} mode`}
    >
      {theme === 'dark' ? (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42" />
        </svg>
      ) : (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M20.2 15.4A8.5 8.5 0 0 1 8.6 3.8 8.5 8.5 0 1 0 20.2 15.4Z" />
        </svg>
      )}
      <span>{nextTheme === 'dark' ? 'Dark mode' : 'Light mode'}</span>
    </button>
  );
}

function MachineTypeDropdown({
  id,
  value,
  onChange,
  labelledBy,
  describedBy,
  invalid,
  required,
  disabled = false
}) {
  const [isOpen, setIsOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const containerRef = useRef(null);
  const triggerRef = useRef(null);
  const selectedIndex = MACHINE_TYPE_OPTIONS.findIndex((option) => option.value === value);
  const selectedOption = MACHINE_TYPE_OPTIONS[selectedIndex];

  useEffect(() => {
    if (!isOpen) {
      return undefined;
    }

    function closeOnOutsidePointer(event) {
      if (!containerRef.current?.contains(event.target)) {
        setIsOpen(false);
      }
    }

    document.addEventListener('pointerdown', closeOnOutsidePointer);
    return () => document.removeEventListener('pointerdown', closeOnOutsidePointer);
  }, [isOpen]);

  function openMenu(index = selectedIndex >= 0 ? selectedIndex : 0) {
    setActiveIndex(index);
    setIsOpen(true);
  }

  function selectOption(index) {
    const option = MACHINE_TYPE_OPTIONS[index];
    if (!option) {
      return;
    }

    onChange(option.value);
    setIsOpen(false);
    triggerRef.current?.focus();
  }

  function handleKeyDown(event) {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      const direction = event.key === 'ArrowDown' ? 1 : -1;
      if (!isOpen) {
        openMenu();
        return;
      }
      setActiveIndex((currentIndex) => (
        (currentIndex + direction + MACHINE_TYPE_OPTIONS.length) % MACHINE_TYPE_OPTIONS.length
      ));
      return;
    }

    if (event.key === 'Home' || event.key === 'End') {
      event.preventDefault();
      const index = event.key === 'Home' ? 0 : MACHINE_TYPE_OPTIONS.length - 1;
      if (!isOpen) {
        openMenu(index);
        return;
      }
      setActiveIndex(index);
      return;
    }

    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      if (!isOpen) {
        openMenu();
        return;
      }
      selectOption(activeIndex);
      return;
    }

    if (event.key === 'Escape' && isOpen) {
      event.preventDefault();
      setIsOpen(false);
      return;
    }

    if (event.key === 'Tab') {
      setIsOpen(false);
    }
  }

  return (
    <div
      className={`machine-type-select${isOpen ? ' is-open' : ''}`}
      ref={containerRef}
    >
      <button
        className={`machine-type-trigger${selectedOption ? '' : ' is-placeholder'}`}
        id={id}
        ref={triggerRef}
        type="button"
        role="combobox"
        aria-labelledby={labelledBy}
        aria-describedby={describedBy}
        aria-required={required}
        aria-invalid={invalid}
        aria-haspopup="listbox"
        aria-expanded={isOpen}
        aria-controls={`${id}-options`}
        aria-activedescendant={isOpen ? `${id}-option-${activeIndex}` : undefined}
        disabled={disabled}
        onClick={() => (isOpen ? setIsOpen(false) : openMenu())}
        onKeyDown={handleKeyDown}
      >
        <span>{selectedOption?.label ?? 'Select machine type'}</span>
        <span className="machine-type-chevron" aria-hidden="true" />
      </button>
      <div
        className={`machine-type-options${isOpen ? ' is-open' : ''}`}
        id={`${id}-options`}
        role="listbox"
        aria-labelledby={labelledBy}
        aria-hidden={!isOpen}
        inert={!isOpen}
      >
        {MACHINE_TYPE_OPTIONS.map((option, index) => (
          <div
            className="machine-type-option"
            id={`${id}-option-${index}`}
            key={option.value}
            role="option"
            aria-selected={value === option.value}
            data-active={activeIndex === index}
            onMouseEnter={() => setActiveIndex(index)}
            onClick={() => selectOption(index)}
          >
            <span>{option.label}</span>
            <span className="machine-type-option-check" aria-hidden="true">
              {value === option.value ? '✓' : ''}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [focusedFeature, setFocusedFeature] = useState(null);
  const [theme, setTheme] = useState(() => {
    let initialTheme;
    try {
      initialTheme = window.localStorage.getItem(THEME_STORAGE_KEY) === 'dark'
        ? 'dark'
        : 'light';
    } catch {
      initialTheme = 'light';
    }

    document.documentElement.dataset.theme = initialTheme;
    return initialTheme;
  });
  const [formData, setFormData] = useState({
    machine_type: '',
    air_temperature: '',
    process_temperature: '',
    rotational_speed: '',
    torque: '',
    tool_wear: ''
  });

  const [result, setResult] = useState(null);
  const [analyzedReadings, setAnalyzedReadings] = useState(null);
  const [reportSnapshot, setReportSnapshot] = useState(null);
  const [reportFeedback, setReportFeedback] = useState('');
  const [simulationBaseline, setSimulationBaseline] = useState(null);
  const [simulationReadings, setSimulationReadings] = useState({
    machine_type: '',
    air_temperature: '',
    process_temperature: '',
    rotational_speed: '',
    torque: '',
    tool_wear: ''
  });
  const [simulationResult, setSimulationResult] = useState(null);
  const [simulationLoading, setSimulationLoading] = useState(false);
  const [simulationErrors, setSimulationErrors] = useState({});
  const [simulationError, setSimulationError] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [fieldErrors, setFieldErrors] = useState({});
  const [themeStorageError, setThemeStorageError] = useState('');
  const [historyState, setHistoryState] = useState(loadPredictionHistory);
  const clearHistoryDialogRef = useRef(null);
  const historyTitleRef = useRef(null);
  const reportRequestIdRef = useRef(0);
  const simulationRequestIdRef = useRef(0);
  const predictionHistory = historyState.entries;
  const recentHistory = predictionHistory.slice(0, 5);
  const isFailure = result?.prediction === 1;
  const failureProbability = result
    ? Number(result.failure_probability) * 100
    : 0;
  const probabilityBarWidth = Math.min(100, Math.max(0, failureProbability));
  const simulationDifference = simulationBaseline && simulationResult
    ? getProbabilityDifference(
      simulationBaseline.prediction.failure_probability,
      simulationResult.prediction.failure_probability
    )
    : null;

  useEffect(() => {
    const sections = [
      { id: 'overview-section', tab: 'overview' },
      { id: 'prediction', tab: 'prediction' },
      { id: 'what-if-simulator', tab: 'simulator' },
      { id: 'history', tab: 'history' }
    ];
    const observedSections = sections
      .map(({ id, tab }) => ({ element: document.getElementById(id), tab }))
      .filter(({ element }) => element !== null);
    const observer = new IntersectionObserver(
      () => {
        const scrollElement = document.scrollingElement ?? document.documentElement;
        const distanceToPageBottom = (
          scrollElement.scrollHeight - window.scrollY - window.innerHeight
        );
        const activeSection = distanceToPageBottom <= SECTION_ACTIVATION_OFFSET
          ? observedSections[observedSections.length - 1]
          : [...observedSections]
            .reverse()
            .find(({ element }) => (
              element.getBoundingClientRect().top <= SECTION_ACTIVATION_OFFSET
            ));
        const nextActiveTab = activeSection?.tab ?? 'overview';
        setActiveTab((currentTab) => (
          currentTab === nextActiveTab ? currentTab : nextActiveTab
        ));
      },
      {
        rootMargin: `-${SECTION_ACTIVATION_OFFSET}px 0px -65% 0px`,
        threshold: 0
      }
    );

    observedSections.forEach(({ element }) => observer.observe(element));
    return () => observer.disconnect();
  }, []);

  function handleThemeToggle() {
    const nextTheme = theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = nextTheme;
    setTheme(nextTheme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, nextTheme);
      setThemeStorageError('');
    } catch {
      setThemeStorageError('Your theme preference could not be saved in this browser.');
    }
  }

  function toggleFeatureFocus(featureId) {
    setFocusedFeature((currentFeature) => (
      currentFeature === featureId ? null : featureId
    ));
  }

  function handleFeatureKeyDown(event) {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      toggleFeatureFocus(event.currentTarget.dataset.featureId);
    }
  }

  function handleChange(event) {
    const { name, value } = event.target;
    updateFormField(name, value);
  }

  function updateFormField(name, value) {
    setFormData((currentData) => ({
      ...currentData,
      [name]: value
    }));
    setFieldErrors((currentErrors) => ({
      ...currentErrors,
      [name]: ''
    }));
    setError('');
  }

  function handleClearHistory() {
    clearHistoryDialogRef.current?.showModal();
  }

  async function requestExplanation(reportRequestId, readings, prediction) {
    try {
      const response = await fetch(`${API_BASE_URL}/explain`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(readings)
      });

      if (!response.ok) {
        throw new Error(`Explanation service returned HTTP ${response.status}.`);
      }

      const explanation = await response.json();
      if (!isVerifiedExplanation(explanation, prediction)) {
        throw new Error('Explanation response failed verification.');
      }

      setReportSnapshot((currentSnapshot) => (
        currentSnapshot?.requestId === reportRequestId
          ? {
            ...currentSnapshot,
            explanation,
            explanationStatus: 'available'
          }
          : currentSnapshot
      ));
    } catch {
      setReportSnapshot((currentSnapshot) => (
        currentSnapshot?.requestId === reportRequestId
          ? {
            ...currentSnapshot,
            explanation: null,
            explanationStatus: 'unavailable'
          }
          : currentSnapshot
      ));
    }
  }

  async function handleDownloadReport() {
    if (!reportSnapshot) {
      return;
    }

    try {
      setReportFeedback('Preparing PDF report...');
      const filename = await downloadPredictionReport(reportSnapshot);
      setReportFeedback(`${filename} downloaded.`);
    } catch {
      setReportFeedback('The PDF report could not be generated. Please try again.');
    }
  }

  function prepareReportDownload() {
    void preloadPredictionReport().catch(() => {
      setReportFeedback('The PDF generator could not be loaded. Please try again.');
    });
  }

  function handleSimulationChange(event) {
    const { name, value } = event.target;
    updateSimulationReading(name, value);
  }

  function updateSimulationReading(name, value) {
    setSimulationReadings((currentReadings) => ({
      ...currentReadings,
      [name]: value
    }));
    setSimulationErrors((currentErrors) => ({
      ...currentErrors,
      [name]: ''
    }));
    setSimulationError('');
    setSimulationResult(null);
  }

  async function handleSimulationSubmit(event) {
    event.preventDefault();
    if (simulationLoading || !simulationBaseline) {
      return;
    }

    const errors = validateSimulationReadings(simulationReadings);
    setSimulationErrors(errors);
    setSimulationError('');
    setSimulationResult(null);
    if (Object.keys(errors).length > 0) {
      return;
    }

    const submittedSimulationReadings = {
      machine_type: simulationReadings.machine_type,
      air_temperature: Number(simulationReadings.air_temperature),
      process_temperature: Number(simulationReadings.process_temperature),
      rotational_speed: Number(simulationReadings.rotational_speed),
      torque: Number(simulationReadings.torque),
      tool_wear: Number(simulationReadings.tool_wear)
    };
    const requestId = simulationRequestIdRef.current + 1;
    simulationRequestIdRef.current = requestId;
    setSimulationLoading(true);

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(submittedSimulationReadings)
      });

      if (!response.ok) {
        if (requestId === simulationRequestIdRef.current) {
          setSimulationError(
            `Simulation service returned HTTP ${response.status}. Please check the readings and try again.`
          );
        }
        return;
      }

      let data;
      try {
        data = await response.json();
      } catch {
        if (requestId === simulationRequestIdRef.current) {
          setSimulationError(
            'Simulation service returned an unreadable response. Please try again.'
          );
        }
        return;
      }

      if (!isValidSimulationPrediction(data)) {
        if (requestId === simulationRequestIdRef.current) {
          setSimulationError(
            'Simulation service returned an invalid prediction response.'
          );
        }
        return;
      }

      if (requestId === simulationRequestIdRef.current) {
        setSimulationResult({
          readings: { ...submittedSimulationReadings },
          prediction: { ...data }
        });
      }
    } catch {
      if (requestId === simulationRequestIdRef.current) {
        setSimulationError(
          'Could not connect to the prediction service. Please try again.'
        );
      }
    } finally {
      if (requestId === simulationRequestIdRef.current) {
        setSimulationLoading(false);
      }
    }
  }

  function confirmClearHistory() {
    try {
      window.localStorage.removeItem(HISTORY_STORAGE_KEY);
      setHistoryState({ entries: [], error: '' });
    } catch {
      setHistoryState({
        entries: [],
        error: 'History was cleared for this session but could not be removed from browser storage.'
      });
    }
    clearHistoryDialogRef.current?.close();
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (loading) {
      return;
    }

    const reportRequestId = reportRequestIdRef.current + 1;
    reportRequestIdRef.current = reportRequestId;
    setResult(null);
    setAnalyzedReadings(null);
    setReportSnapshot(null);
    setReportFeedback('');
    setError('');

    const validationErrors = validateFormData(formData);
    setFieldErrors(validationErrors);
    if (Object.keys(validationErrors).length > 0) {
      return;
    }

    setLoading(true);
    const submittedReadings = {
      ...formData,
      air_temperature: Number(formData.air_temperature),
      process_temperature: Number(formData.process_temperature),
      rotational_speed: Number(formData.rotational_speed),
      torque: Number(formData.torque),
      tool_wear: Number(formData.tool_wear)
    };

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(submittedReadings)
      });

      if (!response.ok) {
        setError(`Prediction service returned HTTP ${response.status}. Please try again.`);
        return;
      }

      let data;
      try {
        data = await response.json();
      } catch {
        setError('Prediction service returned an unreadable response. Please try again.');
        return;
      }

      if (
        !data ||
        typeof data !== 'object' ||
        (data.prediction !== 0 && data.prediction !== 1) ||
        typeof data.result !== 'string' ||
        typeof data.model !== 'string' ||
        !Number.isFinite(data.failure_probability) ||
        data.failure_probability < 0 ||
        data.failure_probability > 1
      ) {
        setError('Prediction service returned an invalid response. Please try again.');
        return;
      }

      setResult(data);
      setAnalyzedReadings(submittedReadings);
      const nextSimulationBaseline = {
        readings: { ...submittedReadings },
        prediction: { ...data }
      };
      simulationRequestIdRef.current += 1;
      setSimulationBaseline(nextSimulationBaseline);
      setSimulationReadings({
        machine_type: nextSimulationBaseline.readings.machine_type,
        air_temperature: String(nextSimulationBaseline.readings.air_temperature),
        process_temperature: String(nextSimulationBaseline.readings.process_temperature),
        rotational_speed: String(nextSimulationBaseline.readings.rotational_speed),
        torque: String(nextSimulationBaseline.readings.torque),
        tool_wear: String(nextSimulationBaseline.readings.tool_wear)
      });
      setSimulationResult(null);
      setSimulationLoading(false);
      setSimulationErrors({});
      setSimulationError('');
      setReportSnapshot({
        requestId: reportRequestId,
        readings: { ...submittedReadings },
        prediction: { ...data },
        explanation: null,
        explanationStatus: 'loading'
      });
      void requestExplanation(
        reportRequestId,
        submittedReadings,
        data
      );

      const historyEntry = {
        readings: submittedReadings,
        prediction: data.prediction,
        result: data.result,
        model: data.model,
        failure_probability: data.failure_probability,
        timestamp: new Date().toISOString()
      };
      const updatedHistory = [historyEntry, ...predictionHistory];
      let historyError = '';
      try {
        window.localStorage.setItem(
          HISTORY_STORAGE_KEY,
          JSON.stringify(updatedHistory)
        );
      } catch {
        historyError = 'Prediction history is available for this session but could not be saved in browser storage.';
      }
      setHistoryState({ entries: updatedHistory, error: historyError });

    } catch {
      setError(
        'Could not connect to the prediction service. Please check whether FastAPI is running.'
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div
      className="site-shell"
      style={{ '--site-background-image': `url("${siteBackground}")` }}
    >
      <section className="hero" id="hero" aria-labelledby="hero-title">
        <div className="hero-toolbar">
          <span className="hero-brand">PC<span className="hero-brand-divider">/</span>AI</span>
          <ThemeToggle
            theme={theme}
            onToggle={handleThemeToggle}
            className="hero-theme-toggle"
          />
        </div>
        <div className="hero-orb" aria-hidden="true">
          <span className="orb-light" />
          <svg viewBox="0 0 1000 460" preserveAspectRatio="xMidYMid meet">
            <defs>
              <linearGradient id="orb-gradient" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stopColor="#7c3aed" stopOpacity="0.05" />
                <stop offset="48%" stopColor="#a855f7" stopOpacity="0.9" />
                <stop offset="100%" stopColor="#60a5fa" stopOpacity="0.12" />
              </linearGradient>
              <linearGradient id="orb-highlight" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stopColor="#8b5cf6" stopOpacity="0" />
                <stop offset="50%" stopColor="#e9d5ff" stopOpacity="1" />
                <stop offset="100%" stopColor="#60a5fa" stopOpacity="0" />
              </linearGradient>
            </defs>
            <ellipse
              className="orb-ring orb-ring-outer"
              cx="500"
              cy="230"
              rx="442"
              ry="146"
              transform="rotate(-11 500 230)"
            />
            <path
              className="orb-arc"
              d="M78 290C182 98 363 59 514 123c163 69 230 209 408 47"
            />
            <path
              className="orb-glint"
              d="M169 119c113-72 236-68 325-29"
            />
          </svg>
        </div>
        <span className="hero-light-sweep" aria-hidden="true" />
        <div className="hero-copy">
          <p className="hero-eyebrow">Predict Smart. Prevent Downtime.</p>
          <h1 className="hero-title" id="hero-title" aria-label="PrediCore">
            {'PREDICORE'.split('').map((letter, index) => (
              <span
                className={letter === ' ' ? 'hero-title-space' : 'hero-title-letter'}
                key={`${letter}-${index}`}
                style={{ '--letter-index': index }}
                aria-hidden="true"
              >
                {letter === ' ' ? '\u00a0' : letter}
              </span>
            ))}
          </h1>
        </div>
        <a className="scroll-cue" href="#overview">
          <span>SCROLL TO EXPLORE</span>
          <svg viewBox="0 0 20 20" aria-hidden="true">
            <path d="M10 3v13m-5-5 5 5 5-5" />
          </svg>
        </a>
      </section>

      <section className="cinematic-stage" id="overview" aria-labelledby="stage-title">
        <div className="transition-panel">
          <div className="transition-copy">
            <p className="stage-eyebrow">PREDICTIVE MAINTENANCE, IN FOCUS</p>
            <h2 id="stage-title">
              See the signal.
              <span>Protect the machine.</span>
            </h2>
            <p className="stage-description">
              Bring sensor readings into one clear workflow. Explore experimental,
              model-based failure estimates before planning your next maintenance step.
            </p>
            <a className="stage-link" href="#prediction">
              Explore machine analysis <span aria-hidden="true">↗</span>
            </a>
          </div>

          <div className="dashboard-preview" aria-label="Visual preview of the PrediCore analysis dashboard">
            <div className="preview-toolbar">
              <span className="preview-brand-mark" aria-hidden="true">P</span>
              <span className="preview-brand-name">PREDICORE</span>
              <span className="preview-window-dots" aria-hidden="true"><i /><i /><i /></span>
            </div>
            <div className="preview-body">
              <div className="preview-heading">
                <div>
                  <p>ANALYSIS WORKSPACE</p>
                  <h3>Machine overview</h3>
                </div>
                <span className="preview-chip">INPUT PREVIEW</span>
              </div>
              <div className="preview-info-grid">
                <div className="preview-info-card">
                  <span>Predictive model</span>
                  <strong>Random Forest</strong>
                </div>
                <div className="preview-info-card">
                  <span>Training dataset</span>
                  <strong>AI4I 2020</strong>
                </div>
              </div>
              <div className="preview-sensor-card">
                <div className="preview-sensor-title">
                  <span>Sensor input preview</span>
                  <span className="preview-mini-mark" aria-hidden="true">⌁</span>
                </div>
                <div className="preview-sensor-grid">
                  <div><span>Air temperature</span><strong>300 <small>K</small></strong></div>
                  <div><span>Rotational speed</span><strong>1500 <small>RPM</small></strong></div>
                  <div><span>Tool wear</span><strong>100 <small>MIN</small></strong></div>
                </div>
                <svg className="preview-signal" viewBox="0 0 420 42" aria-hidden="true">
                  <path d="M0 26h54l12-12 15 20 18-27 21 24 16-10h48l12-8 15 17 20-25 16 21 14-10h44l13 7 15-15 17 18 18-9h42" />
                </svg>
              </div>
            </div>
          </div>

          <div className="perspective-floor" aria-hidden="true">
            <span className="floor-particle floor-particle-one" />
            <span className="floor-particle floor-particle-two" />
            <span className="floor-particle floor-particle-three" />
          </div>
        </div>
      </section>

      <section className="feature-section" aria-labelledby="feature-title">
        <div className="feature-heading">
          <p className="stage-eyebrow">A CLEARER MAINTENANCE WORKFLOW</p>
          <h2 id="feature-title">From sensor readings to a useful next step.</h2>
          <p>Purpose-built tools for exploring machine condition with an experimental model.</p>
        </div>
        <div className={`feature-grid${focusedFeature ? ' has-focused' : ''}`}>
          <article
            className={`feature-card${focusedFeature === 'input' ? ' is-focused' : ''}`}
            data-feature-id="input"
            role="button"
            tabIndex={0}
            aria-pressed={focusedFeature === 'input'}
            aria-label="Focus the sensor readings preview"
            onClick={() => toggleFeatureFocus('input')}
            onKeyDown={handleFeatureKeyDown}
          >
            <span className="feature-orbit feature-orbit-input" aria-hidden="true"><i /></span>
            <p className="feature-number">01 / INPUT</p>
            <h3>Start with the readings</h3>
            <p>Review temperature, speed, torque and tool-wear values in one focused analysis form.</p>
          </article>
          <article
            className={`feature-card${focusedFeature === 'estimate' ? ' is-focused' : ''}`}
            data-feature-id="estimate"
            role="button"
            tabIndex={0}
            aria-pressed={focusedFeature === 'estimate'}
            aria-label="Focus the model estimate preview"
            onClick={() => toggleFeatureFocus('estimate')}
            onKeyDown={handleFeatureKeyDown}
          >
            <span className="feature-orbit feature-orbit-model" aria-hidden="true"><i /></span>
            <p className="feature-number">02 / ESTIMATE</p>
            <h3>See the model estimate</h3>
            <p>View the predicted condition and estimated failure probability together with the submitted readings.</p>
          </article>
          <article
            className={`feature-card${focusedFeature === 'simulator' ? ' is-focused' : ''}`}
            data-feature-id="simulator"
            role="button"
            tabIndex={0}
            aria-pressed={focusedFeature === 'simulator'}
            aria-label="Focus the What-if Simulator preview"
            onClick={() => toggleFeatureFocus('simulator')}
            onKeyDown={handleFeatureKeyDown}
          >
            <span className="feature-orbit feature-orbit-simulator" aria-hidden="true"><i /></span>
            <p className="feature-number">04 / SIMULATE</p>
            <h3>What-if Simulator</h3>
            <p>Explore how changes in machine sensor readings affect predicted failure risk. Compare simulated results with the original machine prediction.</p>
          </article>
          <article
            className={`feature-card${focusedFeature === 'history' ? ' is-focused' : ''}`}
            data-feature-id="history"
            role="button"
            tabIndex={0}
            aria-pressed={focusedFeature === 'history'}
            aria-label="Focus the local records preview"
            onClick={() => toggleFeatureFocus('history')}
            onKeyDown={handleFeatureKeyDown}
          >
            <span className="feature-orbit feature-orbit-history" aria-hidden="true"><i /></span>
            <p className="feature-number">03 / REVIEW</p>
            <h3>Keep a local record</h3>
            <p>Revisit successful predictions saved in this browser, or clear them when you choose.</p>
          </article>
        </div>
        <a className="feature-link" href="#dashboard">Continue to the dashboard <span aria-hidden="true">↓</span></a>
      </section>

      <div className="app" data-theme={theme}>
        <aside className="sidebar" aria-label="Main navigation">
          <a className="brand" href="#hero" aria-label="PrediCore home">
            <span className="brand-mark" aria-hidden="true">P</span>
            <span className="brand-name">PrediCore</span>
          </a>
          <p className="sidebar-label">WORKSPACE</p>
          <nav className="navigation">
            <a
              className={`nav-link${activeTab === 'overview' ? ' active' : ''}`}
              href="#dashboard"
              aria-current={activeTab === 'overview' ? 'page' : undefined}
              onClick={() => setActiveTab('overview')}
            >
              <span aria-hidden="true">◫</span> Overview
            </a>
            <a
              className={`nav-link${activeTab === 'prediction' ? ' active' : ''}`}
              href="#prediction"
              aria-current={activeTab === 'prediction' ? 'page' : undefined}
              onClick={() => setActiveTab('prediction')}
            >
              <span aria-hidden="true">⌁</span> Machine analysis
            </a>
            <a
              className={`nav-link${activeTab === 'simulator' ? ' active' : ''}`}
              href="#what-if-simulator"
              aria-current={activeTab === 'simulator' ? 'page' : undefined}
              onClick={() => setActiveTab('simulator')}
            >
              <span aria-hidden="true">◇</span> What-if simulator
            </a>
            <a
              className={`nav-link${activeTab === 'history' ? ' active' : ''}`}
              href="#history"
              aria-current={activeTab === 'history' ? 'page' : undefined}
              onClick={() => setActiveTab('history')}
            >
              <span aria-hidden="true">◷</span> Prediction history
            </a>
          </nav>
          <div className="sidebar-note">
            <span className="sidebar-note-indicator" aria-hidden="true" />
            <div>
              <strong>Prediction interface</strong>
              <span>Ready for analysis</span>
            </div>
          </div>
        </aside>

        <main className="main-content">
          <header className="topbar">
            <div className="breadcrumb">
              <span>Workspace</span>
              <span aria-hidden="true">/</span>
              <strong>{ACTIVE_SECTION_LABELS[activeTab] ?? ACTIVE_SECTION_LABELS.overview}</strong>
            </div>
            <div className="topbar-actions">
              <div className="status">
                <span className="status-dot" aria-hidden="true" />
                Interface ready
              </div>
              <ThemeToggle theme={theme} onToggle={handleThemeToggle} />
            </div>
          </header>

        <div className="page-content" id="dashboard">
          <section className="welcome">
            <div>
              <p className="eyebrow">PREDICTIVE MAINTENANCE</p>
              <h1>Machine intelligence dashboard</h1>
              <p className="welcome-description">
                Analyze sensor readings and estimate machine failure probability.
              </p>
            </div>
          </section>

          {themeStorageError && (
            <p className="theme-message" role="status">{themeStorageError}</p>
          )}

          <section className="dashboard" id="overview-section" aria-label="Dashboard information">
            <article className="card">
              <div className="card-topline">
                <span className="card-icon" aria-hidden="true">◉</span>
                <span className="card-kicker">SYSTEM STATUS</span>
              </div>
              <h2 className="online">Ready</h2>
              <p>Awaiting sensor readings</p>
            </article>
            <article className="card">
              <div className="card-topline">
                <span className="card-icon" aria-hidden="true">⌘</span>
                <span className="card-kicker">PREDICTIVE MODEL</span>
              </div>
              <h2>Random Forest</h2>
              <p>Configured prediction model</p>
            </article>
            <article className="card">
              <div className="card-topline">
                <span className="card-icon" aria-hidden="true">▤</span>
                <span className="card-kicker">TRAINING DATA</span>
              </div>
              <h2>AI4I 2020</h2>
              <p>10,000 synthetic records</p>
            </article>
          </section>

          <section className="prediction-section" id="prediction" aria-labelledby="prediction-title">
            <div className="section-heading">
              <div>
                <p className="eyebrow">MACHINE ANALYSIS</p>
                <h2 id="prediction-title">Machine failure prediction</h2>
                <p>Enter machine sensor readings to analyze machine condition.</p>
              </div>
              <span className="section-index">01</span>
            </div>

            <form
              onSubmit={handleSubmit}
              className="prediction-form"
              noValidate
              aria-busy={loading}
            >
              <div className="form-group">
                <label id="machine_type-label" htmlFor="machine_type">Machine type</label>
                <MachineTypeDropdown
                  id="machine_type"
                  value={formData.machine_type}
                  onChange={(value) => updateFormField('machine_type', value)}
                  labelledBy="machine_type-label"
                  describedBy={fieldErrors.machine_type ? 'machine_type-error' : undefined}
                  invalid={Boolean(fieldErrors.machine_type)}
                  required
                />
                {fieldErrors.machine_type && (
                  <span className="field-error" id="machine_type-error">{fieldErrors.machine_type}</span>
                )}
              </div>
              <div className="form-group">
                <label htmlFor="air_temperature">Air temperature <span>(K)</span></label>
                <input
                  id="air_temperature"
                  type="number"
                  step="any"
                  min="0"
                  placeholder="e.g. 300"
                  name="air_temperature"
                  value={formData.air_temperature}
                  onChange={handleChange}
                  required
                  aria-invalid={Boolean(fieldErrors.air_temperature)}
                  aria-describedby={fieldErrors.air_temperature ? 'air_temperature-error' : undefined}
                />
                {fieldErrors.air_temperature && (
                  <span className="field-error" id="air_temperature-error">{fieldErrors.air_temperature}</span>
                )}
              </div>
              <div className="form-group">
                <label htmlFor="process_temperature">Process temperature <span>(K)</span></label>
                <input
                  id="process_temperature"
                  type="number"
                  step="any"
                  min="0"
                  placeholder="e.g. 310"
                  name="process_temperature"
                  value={formData.process_temperature}
                  onChange={handleChange}
                  required
                  aria-invalid={Boolean(fieldErrors.process_temperature)}
                  aria-describedby={fieldErrors.process_temperature ? 'process_temperature-error' : undefined}
                />
                {fieldErrors.process_temperature && (
                  <span className="field-error" id="process_temperature-error">{fieldErrors.process_temperature}</span>
                )}
              </div>
              <div className="form-group">
                <label htmlFor="rotational_speed">Rotational speed <span>(RPM)</span></label>
                <input
                  id="rotational_speed"
                  type="number"
                  step="any"
                  min="0"
                  placeholder="e.g. 1500"
                  name="rotational_speed"
                  value={formData.rotational_speed}
                  onChange={handleChange}
                  required
                  aria-invalid={Boolean(fieldErrors.rotational_speed)}
                  aria-describedby={fieldErrors.rotational_speed ? 'rotational_speed-error' : undefined}
                />
                {fieldErrors.rotational_speed && (
                  <span className="field-error" id="rotational_speed-error">{fieldErrors.rotational_speed}</span>
                )}
              </div>
              <div className="form-group">
                <label htmlFor="torque">Torque <span>(Nm)</span></label>
                <input
                  id="torque"
                  type="number"
                  step="any"
                  min="0"
                  placeholder="e.g. 40"
                  name="torque"
                  value={formData.torque}
                  onChange={handleChange}
                  required
                  aria-invalid={Boolean(fieldErrors.torque)}
                  aria-describedby={fieldErrors.torque ? 'torque-error' : undefined}
                />
                {fieldErrors.torque && (
                  <span className="field-error" id="torque-error">{fieldErrors.torque}</span>
                )}
              </div>
              <div className="form-group">
                <label htmlFor="tool_wear">Tool wear <span>(minutes)</span></label>
                <input
                  id="tool_wear"
                  type="number"
                  step="any"
                  min="0"
                  max="253"
                  placeholder="e.g. 100"
                  name="tool_wear"
                  value={formData.tool_wear}
                  onChange={handleChange}
                  required
                  aria-invalid={Boolean(fieldErrors.tool_wear)}
                  aria-describedby={fieldErrors.tool_wear ? 'tool_wear-error' : undefined}
                />
                {fieldErrors.tool_wear && (
                  <span className="field-error" id="tool_wear-error">{fieldErrors.tool_wear}</span>
                )}
              </div>
              <button type="submit" className="predict-btn" disabled={loading}>
                {loading ? (
                  <>
                    <span className="loading-indicator" aria-hidden="true" />
                    Analyzing readings...
                  </>
                ) : 'Analyze machine'}
                {!loading && <span aria-hidden="true">→</span>}
              </button>
            </form>

            {error && <div className="result-box error" role="alert">{error}</div>}

            {result && analyzedReadings && (
              <div className={`result-box prediction-result ${isFailure ? 'is-failure' : 'is-normal'}`}>
                <div className="result-header">
                  <div className="result-status">
                    <span className="result-status-icon" aria-hidden="true">{isFailure ? '!' : '✓'}</span>
                    <div className="result-heading" aria-live="polite">
                      <p>Prediction result</p>
                      <h3>{result.result}</h3>
                    </div>
                  </div>
                  <span className="result-status-label">{isFailure ? 'FAILURE' : 'NORMAL'}</span>
                </div>
                <div className="probability-section">
                  <div className="probability-label">
                    <span>Model-estimated failure probability</span>
                    <strong>{failureProbability.toFixed(2)}%</strong>
                  </div>
                  <div
                    className="probability-track"
                    role="progressbar"
                    aria-label="Failure probability"
                    aria-valuemin="0"
                    aria-valuemax="100"
                    aria-valuenow={probabilityBarWidth}
                  >
                    <span style={{ width: `${probabilityBarWidth}%` }} />
                  </div>
                </div>
                <section className="readings-panel" aria-label="Analyzed Machine Readings">
                  <h4>Analyzed machine readings</h4>
                  <dl className="readings-grid">
                    <div><dt>Machine type</dt><dd>{analyzedReadings.machine_type}</dd></div>
                    <div><dt>Air temperature</dt><dd>{analyzedReadings.air_temperature} K</dd></div>
                    <div><dt>Process temperature</dt><dd>{analyzedReadings.process_temperature} K</dd></div>
                    <div><dt>Rotational speed</dt><dd>{analyzedReadings.rotational_speed} RPM</dd></div>
                    <div><dt>Torque</dt><dd>{analyzedReadings.torque} Nm</dd></div>
                    <div><dt>Tool wear</dt><dd>{analyzedReadings.tool_wear} minutes</dd></div>
                  </dl>
                </section>
                <div className="result-meta">
                  <p>Model: {result.model}</p>
                  <small className="result-disclaimer">
                    Experimental model output based on the AI4I 2020 synthetic dataset. Not validated for real-world industrial use.
                  </small>
                </div>
                <div className="report-actions">
                  <button
                    type="button"
                    className="download-report-btn"
                    onClick={handleDownloadReport}
                    onFocus={prepareReportDownload}
                    onPointerEnter={prepareReportDownload}
                  >
                    <span aria-hidden="true">↓</span>
                    Download PDF Report
                  </button>
                  <p className="report-status" role="status">
                    {reportSnapshot?.explanationStatus === 'available'
                      ? 'SHAP contributions verified and ready for the report.'
                      : reportSnapshot?.explanationStatus === 'loading'
                        ? 'SHAP explanation is pending. You can download now; the report will state if it is not yet available.'
                        : 'SHAP explanation unavailable. The PDF report is still available.'}
                  </p>
                  {reportFeedback && (
                    <p className="report-feedback" role="status">{reportFeedback}</p>
                  )}
                </div>
              </div>
            )}
          </section>

          <section
            className="simulator-section"
            id="what-if-simulator"
            aria-labelledby="simulator-title"
          >
            <div className="section-heading">
              <div>
                <p className="eyebrow">SCENARIO ANALYSIS</p>
                <h2 id="simulator-title">What-if simulator</h2>
                <p>Adjust readings to compare an experimental model estimate with your latest prediction.</p>
              </div>
              <span className="section-index">02</span>
            </div>

            {simulationBaseline ? (
              <div className="simulator-baseline-note">
                <strong>
                  Baseline: {simulationBaseline.prediction.result}
                  {' - '}
                  {(simulationBaseline.prediction.failure_probability * 100).toFixed(2)}%
                </strong>
                <span>Readings are copied from the latest successful prediction.</span>
              </div>
            ) : (
              <p className="simulator-baseline-note" role="status">
                Run a successful primary prediction to establish a baseline and enable simulations.
              </p>
            )}

            <form
              className="prediction-form simulator-form"
              onSubmit={handleSimulationSubmit}
              noValidate
              aria-busy={simulationLoading}
            >
              <div className="form-group">
                <label id="simulator-machine-type-label" htmlFor="simulator-machine-type">
                  Machine type
                </label>
                <MachineTypeDropdown
                  id="simulator-machine-type"
                  value={simulationReadings.machine_type}
                  onChange={(value) => updateSimulationReading('machine_type', value)}
                  labelledBy="simulator-machine-type-label"
                  describedBy={simulationErrors.machine_type
                    ? 'simulator-machine-type-error'
                    : undefined}
                  invalid={Boolean(simulationErrors.machine_type)}
                  disabled={simulationLoading}
                />
                {simulationErrors.machine_type && (
                  <span className="field-error" id="simulator-machine-type-error">
                    {simulationErrors.machine_type}
                  </span>
                )}
              </div>

              {SIMULATION_NUMERIC_FIELDS.map(({ field, label, unit, placeholder }) => (
                <div className="form-group" key={field}>
                  <label htmlFor={`simulator-${field}`}>
                    {label} <span>({unit})</span>
                  </label>
                  <input
                    id={`simulator-${field}`}
                    type="number"
                    step="any"
                    min="0"
                    max={field === 'tool_wear' ? '253' : undefined}
                    placeholder={placeholder}
                    name={field}
                    value={simulationReadings[field]}
                    onChange={handleSimulationChange}
                    disabled={simulationLoading}
                    required
                    aria-invalid={Boolean(simulationErrors[field])}
                    aria-describedby={simulationErrors[field]
                      ? `simulator-${field}-error`
                      : undefined}
                  />
                  {simulationErrors[field] && (
                    <span className="field-error" id={`simulator-${field}-error`}>
                      {simulationErrors[field]}
                    </span>
                  )}
                </div>
              ))}

              <button
                type="submit"
                className="predict-btn simulator-run-btn"
                disabled={!simulationBaseline || simulationLoading}
              >
                {simulationLoading ? (
                  <>
                    <span className="loading-indicator" aria-hidden="true" />
                    Running simulation...
                  </>
                ) : 'Run Simulation'}
                {!simulationLoading && <span aria-hidden="true">→</span>}
              </button>
            </form>

            {simulationError && (
              <div className="result-box error" role="alert">{simulationError}</div>
            )}

            {simulationResult && simulationBaseline && simulationDifference && (
              <div className="simulation-results" aria-live="polite">
                <div className="simulation-comparison">
                  <article className="simulation-outcome">
                    <p>Baseline prediction</p>
                    <h3>{simulationBaseline.prediction.result}</h3>
                    <strong>
                      {(simulationBaseline.prediction.failure_probability * 100).toFixed(2)}%
                    </strong>
                    <span>Latest successful primary prediction</span>
                  </article>
                  <article className="simulation-outcome">
                    <p>Simulated prediction</p>
                    <h3>{simulationResult.prediction.result}</h3>
                    <strong>
                      {(simulationResult.prediction.failure_probability * 100).toFixed(2)}%
                    </strong>
                    <span>Random Forest estimate for adjusted readings</span>
                  </article>
                </div>
                <div className={`simulation-difference is-${simulationDifference.direction}`}>
                  <span>{simulationDifference.label}</span>
                  <strong>{simulationDifference.display}</strong>
                </div>
                <p className="simulator-disclaimer">
                  Experimental estimates using the AI4I 2020 synthetic dataset; not real-world guarantees or causal explanations.
                </p>
              </div>
            )}
          </section>

          <section className="history-section" id="history" aria-labelledby="history-title">
            <div className="history-header">
              <div>
                <p className="eyebrow">LOCAL RECORDS</p>
                <h2 id="history-title" ref={historyTitleRef} tabIndex="-1">Recent prediction history</h2>
                <p>Latest successful predictions saved in this browser.</p>
              </div>
              <button
                type="button"
                className="clear-history-btn"
                onClick={handleClearHistory}
                disabled={predictionHistory.length === 0}
              >
                Clear history
              </button>
            </div>
            {historyState.error && (
              <p className="history-message" role="status">{historyState.error}</p>
            )}
            {recentHistory.length === 0 ? (
              <p className="history-empty">No prediction history yet. Successful predictions will appear here.</p>
            ) : (
              <div className="history-list">
                {recentHistory.map((entry, index) => (
                  <article className="history-item" key={`${entry.timestamp}-${index}`}>
                    <div className="history-item-header">
                      <span className={`history-status ${entry.prediction === 1 ? 'is-failure' : 'is-normal'}`}>
                        {entry.prediction === 1 ? 'Failure' : 'Normal'}
                      </span>
                      <time dateTime={entry.timestamp}>{new Date(entry.timestamp).toLocaleString()}</time>
                    </div>
                    <div className="history-readings">
                      <span>Type {entry.readings.machine_type}</span>
                      <span>Air {entry.readings.air_temperature} K</span>
                      <span>Process {entry.readings.process_temperature} K</span>
                      <span>Speed {entry.readings.rotational_speed} RPM</span>
                      <span>Torque {entry.readings.torque} Nm</span>
                      <span>Wear {entry.readings.tool_wear} min</span>
                    </div>
                    <p className="history-probability">
                      Failure probability: <strong>{(entry.failure_probability * 100).toFixed(2)}%</strong>
                    </p>
                  </article>
                ))}
              </div>
            )}
          </section>

          <dialog
            className="clear-history-dialog"
            ref={clearHistoryDialogRef}
            aria-labelledby="clear-history-dialog-title"
            aria-describedby="clear-history-dialog-description"
            onKeyDown={(event) => {
              if (event.key === 'Escape') {
                event.preventDefault();
                clearHistoryDialogRef.current?.close();
              }
            }}
            onCancel={(event) => {
              event.preventDefault();
              clearHistoryDialogRef.current?.close();
            }}
            onClose={() => historyTitleRef.current?.focus()}
          >
            <p className="eyebrow">CONFIRM ACTION</p>
            <h2 id="clear-history-dialog-title">Clear prediction history?</h2>
            <p id="clear-history-dialog-description">
              This removes all saved predictions from this browser. This action cannot be undone.
            </p>
            <div className="dialog-actions">
              <button
                type="button"
                className="clear-history-btn"
                autoFocus
                onClick={() => clearHistoryDialogRef.current?.close()}
              >
                Cancel
              </button>
              <button
                type="button"
                className="dialog-confirm-btn"
                onClick={confirmClearHistory}
              >
                Clear history
              </button>
            </div>
          </dialog>

          <footer className="footer">
            <p>PREDICORE <span>© 2026</span></p>
            <p className="footer-disclaimer">
              Experimental AI4I 2020 synthetic dataset. Predictions are not validated for real-world industrial use.
            </p>
          </footer>
        </div>
        </main>
      </div>
    </div>
  );
}

export default App;
