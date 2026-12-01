
import { useEffect, useState } from 'react'
import { apiFetch } from './api';
import NeuroConClassifier from './components/NeuroConClassifier';
import PatientManagement from './components/PatientManagement';
import {
  Activity,
  BrainCircuit,
  LayoutDashboard,
  ClipboardPlus,
  ChartNoAxesCombined,
  Info,
  Menu,
  X,
  ShieldCheck,
  HeartPulse,
  Microscope,
  ChevronRight,
  LoaderCircle,
  AlertCircle,
  CheckCircle2,
  Clock3,
  Database,
  Target,
  Sparkles,
} from 'lucide-react'

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Legend,
} from 'recharts'

import './App.css'

// ============================================================
// CONFIGURATION
// ============================================================

const HORIZON_METRICS = [
  { horizon: '24_months', label: '24 Months', mae: 8.829, participants: 106 },
  { horizon: '36_months', label: '36 Months', mae: 9.126, participants: 86 },
]

const benchmarkData = HORIZON_METRICS.map((item) => ({
  name: item.label,
  mae: item.mae,
}))

const navigation = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'prediction', label: 'Prediction', icon: BrainCircuit },
  { id: 'insights', label: 'Model Insights', icon: ChartNoAxesCombined },
  { id: 'about', label: 'About NEURAVIA', icon: Info },
]


// ============================================================
// REUSABLE COMPONENTS
// ============================================================

function MetricCard({ icon: Icon, label, value, detail, tone = 'purple' }) {
  return (
    <article className="metric-card">
      <div className={`metric-icon ${tone}`}>
        <Icon size={21} />
      </div>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-detail">{detail}</div>
    </article>
  )
}

function SectionHeading({ eyebrow, title, description, action }) {
  return (
    <div className="section-heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>
      {action}
    </div>
  )
}


// ============================================================
// DASHBOARD
// ============================================================

function Dashboard({ apiStatus, onNavigate }) {
  return (
    <>
      <SectionHeading
        eyebrow="RESEARCH OVERVIEW"
        title="Welcome to NEURAVIA."
        description="Your Parkinson's longitudinal research intelligence workspace."
        action={
          <button
            className="primary-button"
            onClick={() => onNavigate('assessment')}
          >
            <ClipboardPlus size={17} />
            New assessment
          </button>
        }
      />

      <div className="welcome-banner">
        <div className="welcome-copy">
          <div className="welcome-tag">
            <Sparkles size={14} />
            NEURAVIA RESEARCH PLATFORM
          </div>

          <h2>
            Understanding future
            <br />
            motor progression.
          </h2>

          <p>
            Explore longitudinal Parkinson's research data and estimate
            MDS-UPDRS Part III motor examination scores at approximately
            24 and 36 months.
          </p>

          <button
            className="banner-button"
            onClick={() => onNavigate('assessment')}
          >
            Start an assessment <ChevronRight size={16} />
          </button>
        </div>

        <div className="banner-art">
          <div className="art-orbit orbit-one" />
          <div className="art-orbit orbit-two" />
          <div className="art-core">
            <BrainCircuit size={58} strokeWidth={1.25} />
          </div>
          <div className="art-node node-one"><Activity size={19} /></div>
          <div className="art-node node-two"><HeartPulse size={19} /></div>
          <div className="art-node node-three"><Microscope size={19} /></div>
        </div>
      </div>

      <div className="section-subtitle">
        <h3>Long-term prediction models</h3>
        <span>PPMI longitudinal research cohort</span>
      </div>

      <div className="metrics-grid">
        <MetricCard
          icon={Database}
          label="24-month participants"
          value="106"
          detail="Longitudinal evaluation cohort"
          tone="purple"
        />

        <MetricCard
          icon={Activity}
          label="36-month participants"
          value="86"
          detail="Longitudinal evaluation cohort"
          tone="pink"
        />

        <MetricCard
          icon={Target}
          label="24-month MAE"
          value="8.83"
          detail="MDS-UPDRS III points"
          tone="blue"
        />

        <MetricCard
          icon={ChartNoAxesCombined}
          label="36-month MAE"
          value="9.13"
          detail="MDS-UPDRS III points"
          tone="orange"
        />
      </div>

      <div className="dashboard-grid">
        <section className="panel benchmark-panel">
          <div className="panel-heading">
            <div>
              <h3>Prediction model performance</h3>
              <p>Mean absolute error from participant-level cross-validation</p>
            </div>
            <span className="small-pill">Lower is better</span>
          </div>

          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={245}>
              <BarChart
                data={benchmarkData}
                layout="vertical"
                margin={{ top: 5, right: 24, left: 12, bottom: 5 }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  horizontal={false}
                  stroke="#eceaf3"
                />
                <XAxis
                  type="number"
                  domain={[0, 12]}
                  tick={{ fill: '#9290a3', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={100}
                  tick={{ fill: '#656378', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(value) => [
                    `${Number(value).toFixed(2)} points`,
                    'Mean absolute error',
                  ]}
                />
                <Bar
                  dataKey="mae"
                  fill="#9170e8"
                  radius={[0, 7, 7, 0]}
                  barSize={25}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <p className="chart-note">
            These are internal cross-validation results, not independent
            external validation results or individual prediction intervals.
          </p>
        </section>

        <section className="panel status-panel">
          <div className="panel-heading">
            <div>
              <h3>System status</h3>
              <p>Live application connectivity</p>
            </div>
            <span
              className={`status-dot ${
                apiStatus === 'online' ? 'online' : 'offline'
              }`}
            />
          </div>

          <div className="system-status-row">
            <div className="status-icon"><CheckCircle2 size={18} /></div>
            <div>
              <strong>Frontend</strong>
              <span>React application</span>
            </div>
            <span className="status-text online-text">Active</span>
          </div>

          <div className="system-status-row">
            <div className="status-icon"><Activity size={18} /></div>
            <div>
              <strong>Prediction API</strong>
              <span>FastAPI backend</span>
            </div>
            <span
              className={`status-text ${
                apiStatus === 'online' ? 'online-text' : 'offline-text'
              }`}
            >
              {apiStatus === 'online' ? 'Connected' : 'Unavailable'}
            </span>
          </div>

          <div className="system-status-row">
            <div className="status-icon"><BrainCircuit size={18} /></div>
            <div>
              <strong>ML models</strong>
              <span>24 and 36-month Ridge models</span>
            </div>
            <span className="status-text online-text">
              {apiStatus === 'online' ? 'Loaded' : 'Unknown'}
            </span>
          </div>

          <div className="status-footer">
            <ShieldCheck size={16} />
            Research prototype — not for clinical decisions
          </div>
        </section>
      </div>

      <div className="notice-card">
        <AlertCircle size={19} />
        <div>
          <strong>Research interpretation notice</strong>
          <p>
            NEURAVIA estimates future MDS-UPDRS Part III scores using
            baseline research data. Predictions are not diagnoses,
            guaranteed outcomes, or treatment recommendations.
          </p>
        </div>
      </div>
    </>
  )
}


// ============================================================
// PREDICTION RESULT CARD
// ============================================================

function PredictionCard({ prediction, title }) {
  const difference = prediction.predicted_change
  const direction =
    difference > 0.05
      ? 'Higher than baseline'
      : difference < -0.05
        ? 'Lower than baseline'
        : 'Similar to baseline'

  return (
    <section className="panel prediction-card">
      <div className="panel-heading">
        <div>
          <h3>{title}</h3>
          <p>Estimated future motor examination score</p>
        </div>
        <span className="small-pill">Research estimate</span>
      </div>

      <div className="result-overline">
        PREDICTED MDS-UPDRS PART III
      </div>

      <div className="result-score">
        {prediction.predicted_score.toFixed(2)}
      </div>

      <div className="result-comparison">
        <div>
          <span>Baseline score</span>
          <strong>{prediction.baseline_score.toFixed(0)}</strong>
        </div>

        <div>
          <span>Predicted change</span>
          <strong className={
            difference > 0
              ? 'difference-up'
              : difference < 0
                ? 'difference-down'
                : ''
          }>
            {difference > 0 ? '+' : ''}
            {difference.toFixed(2)}
          </strong>
        </div>
      </div>

      <div className="direction-note">
        {direction}. This difference is a model estimate and should not
        be interpreted as a clinically meaningful change.
      </div>

      <div className="result-meta">
        <span>Model: {prediction.model}</span>
        <span>Algorithm: {prediction.algorithm}</span>
      </div>

      <div className="result-meta">
        <span>Validation MAE: {prediction.evaluation_mae.toFixed(2)}</span>
        <span>Participants: {prediction.training_participants}</span>
      </div>
    </section>
  )
}


// ============================================================
// ASSESSMENT
// ============================================================

function Assessment({ apiStatus }) {
  const [partThree, setPartThree] = useState('36')
  const [partTwo, setPartTwo] = useState('')
  const [age, setAge] = useState('')
  const [diseaseDuration, setDiseaseDuration] = useState('')
  const [partOne, setPartOne] = useState('')
  const [partFour, setPartFour] = useState('')
  const [adl, setAdl] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function handleSubmit(event) {
    event.preventDefault()

    setError('')
    setResult(null)

    const baseline = Number(partThree)

    if (
      !Number.isFinite(baseline) ||
      baseline < 0 ||
      baseline > 132
    ) {
      setError('Enter a valid Part III score between 0 and 132.')
      return
    }

    if (partTwo.trim() !== '') {
      const score = Number(partTwo)
      if (!Number.isFinite(score) || score < 0 || score > 52) {
        setError('Enter a valid Part II score between 0 and 52.')
        return
      }
    }

    const optionalInputs = [
      ['Age', age, 18, 120],
      ['Disease duration', diseaseDuration, 0, 1200],
      ['Part I score', partOne, 0, 52],
      ['Part IV score', partFour, 0, 24],
      ['ADL score', adl, 0, 100],
    ]

    for (const [label, value, min, max] of optionalInputs) {
      if (value.trim() === '') continue

      const number = Number(value)
      if (!Number.isFinite(number) || number < min || number > max) {
        setError(`Enter a valid ${label} between ${min} and ${max}.`)
        return
      }
    }

    setLoading(true)

    try {
      const response = await apiFetch('/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          baseline_np3tot: baseline,
          ...(partTwo.trim() !== '' ? { np2ptot: Number(partTwo) } : {}),
          ...(age.trim() !== '' ? { age_at_visit: Number(age) } : {}),
          ...(diseaseDuration.trim() !== ''
            ? { disease_duration_months: Number(diseaseDuration) }
            : {}),
          ...(partOne.trim() !== '' ? { np1rtot: Number(partOne) } : {}),
          ...(partFour.trim() !== '' ? { np4tot: Number(partFour) } : {}),
          ...(adl.trim() !== '' ? { mseadlg: Number(adl) } : {}),
        }),
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          typeof data.detail === 'string'
            ? data.detail
            : 'The prediction request failed.'
        )
      }

      if (
        !data.predictions?.['12_months'] ||
        !data.predictions?.['24_months'] ||
        !data.predictions?.['36_months']
      ) {
        throw new Error('The API returned an incomplete prediction result.')
      }

      setResult(data)
    } catch (err) {
      setError(
        err.message || 'Unable to connect to the prediction API.'
      )
    } finally {
      setLoading(false)
    }
  }

  const predictions = result?.predictions

  const chartData = result
    ? [
        {
          time: 'Baseline',
          score: result.baseline_score,
        },
        {
          time: '12 Months',
          score: predictions['12_months'].predicted_score,
        },
        {
          time: '24 Months',
          score: predictions['24_months'].predicted_score,
        },
        {
          time: '36 Months',
          score: predictions['36_months'].predicted_score,
        },
      ]
    : []

  return (
    <>
      <SectionHeading
        eyebrow="LONGITUDINAL RESEARCH INPUT"
        title="Patient assessment"
        description="Submit one baseline assessment to generate 12-, 24- and 36-month estimates."
      />

      <div className="assessment-layout">
        <section className="panel form-panel">
          <div className="form-intro">
            <div className="form-icon">
              <ClipboardPlus size={22} />
            </div>
            <div>
              <h3>Baseline assessment</h3>
              <p>Enter the participant's baseline motor examination scores.</p>
            </div>
          </div>

          <form onSubmit={handleSubmit}>
            <div className="field-group">
              <label htmlFor="np3">
                MDS-UPDRS Part III total
                <span className="required">*</span>
              </label>

              <p className="field-help">
                Motor examination score · Range: 0–132
              </p>

              <input
                id="np3"
                type="number"
                min="0"
                max="132"
                step="1"
                required
                value={partThree}
                onChange={(event) => setPartThree(event.target.value)}
                placeholder="e.g. 36"
              />
            </div>

            <div className="field-group">
              <label htmlFor="np2">MDS-UPDRS Part II total (optional)</label>
              <p className="field-help">
                Daily living experiences · Range: 0–52
              </p>
              <input
                id="np2"
                type="number"
                min="0"
                max="52"
                step="1"
                value={partTwo}
                onChange={(event) => setPartTwo(event.target.value)}
                placeholder="Enter if available"
              />
            </div>

            <div className="field-group">
              <label htmlFor="age">Age at assessment (optional)</label>
              <p className="field-help">Participant age · Range: 18–120 years</p>
              <input
                id="age"
                type="number"
                min="18"
                max="120"
                step="1"
                value={age}
                onChange={(event) => setAge(event.target.value)}
                placeholder="e.g. 62"
              />
            </div>

            <div className="field-group">
              <label htmlFor="duration">Disease duration (optional)</label>
              <p className="field-help">Months since disease onset · Range: 0–1200</p>
              <input
                id="duration"
                type="number"
                min="0"
                max="1200"
                step="1"
                value={diseaseDuration}
                onChange={(event) => setDiseaseDuration(event.target.value)}
                placeholder="e.g. 48"
              />
            </div>

            <div className="field-group">
              <label htmlFor="np1">MDS-UPDRS Part I total (optional)</label>
              <p className="field-help">Non-motor experiences of daily living · Range: 0–52</p>
              <input
                id="np1"
                type="number"
                min="0"
                max="52"
                step="1"
                value={partOne}
                onChange={(event) => setPartOne(event.target.value)}
                placeholder="Enter if available"
              />
            </div>

            <div className="field-group">
              <label htmlFor="np4">MDS-UPDRS Part IV total (optional)</label>
              <p className="field-help">Motor complications · Range: 0–24</p>
              <input
                id="np4"
                type="number"
                min="0"
                max="24"
                step="1"
                value={partFour}
                onChange={(event) => setPartFour(event.target.value)}
                placeholder="Enter if available"
              />
            </div>

            <div className="field-group">
              <label htmlFor="adl">Schwab & England ADL score (optional)</label>
              <p className="field-help">Activities of daily living · Range: 0–100</p>
              <input
                id="adl"
                type="number"
                min="0"
                max="100"
                step="1"
                value={adl}
                onChange={(event) => setAdl(event.target.value)}
                placeholder="e.g. 80"
              />
            </div>

            {error && (
              <div className="form-error">
                <AlertCircle size={17} />
                {error}
              </div>
            )}

            <button
              className="primary-button submit-button"
              type="submit"
              disabled={loading || apiStatus !== 'online'}
            >
              {loading
                ? <LoaderCircle className="spin" size={18} />
                : <BrainCircuit size={18} />
              }

              {loading
                ? 'Generating predictions...'
                : 'Generate progression estimate'
              }
            </button>

            {apiStatus !== 'online' && (
              <p className="api-warning">
                Prediction API is offline. Start the FastAPI server to continue.
              </p>
            )}
          </form>

          <div className="form-disclaimer">
            <ShieldCheck size={16} />
            No patient name or direct identifier is requested by this form.
          </div>
        </section>

        <section className="panel result-panel">
          {!result ? (
            <div className="empty-result">
              <div className="empty-result-icon">
                <BrainCircuit size={34} />
              </div>

              <h3>Prediction results</h3>

              <p>
                Your 12-month, 24-month and 36-month estimates will appear
                here after you submit one baseline assessment.
              </p>

              <div className="result-hint">
                <Clock3 size={15} />
                Prediction horizons: 12, 24 and 36 months
              </div>
            </div>
          ) : (
            <div className="result-content">
              <div className="result-success">
                <CheckCircle2 size={16} />
                Predictions generated successfully
              </div>

              <div className="result-overline">
                BASELINE MDS-UPDRS PART III
              </div>

              <div className="result-score">
                {result.baseline_score.toFixed(2)}
              </div>

              <div className="result-hint">
                <CheckCircle2 size={15} />
                All three prediction horizons calculated
              </div>
            </div>
          )}
        </section>
      </div>

      {result && (
        <>
          <div className="section-subtitle">
            <h3>Long-term prediction results</h3>
            <span>Baseline versus estimated future scores</span>
          </div>

          <section className="panel progression-report">
            <div className="panel-heading">
              <div>
                <h3>Unified clinical progression report</h3>
                <p>Baseline and estimated future motor scores</p>
              </div>
            </div>

            <div className="progression-table-wrap">
              <table className="progression-table">
                <thead>
                  <tr>
                    <th>Assessment period</th>
                    <th>Estimated Part III score</th>
                    <th>Change from baseline</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th>Baseline</th>
                    <td>{Number(result.baseline_score).toFixed(2)}</td>
                    <td>Reference</td>
                  </tr>
                  {[
                    ['12 Months', '12_months'],
                    ['24 Months', '24_months'],
                    ['36 Months', '36_months'],
                  ].map(([label, key]) => {
                    const score = Number(predictions[key].predicted_score)
                    const change = score - Number(result.baseline_score)

                    return (
                      <tr key={key}>
                        <th>{label}</th>
                        <td>{score.toFixed(2)}</td>
                        <td>{change > 0 ? '+' : ''}{change.toFixed(2)} points</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel insights-panel">
            <div className="panel-heading">
              <div>
                <h3>Estimated motor score progression</h3>
                <p>
                  Baseline and model-estimated MDS-UPDRS Part III scores
                </p>
              </div>
            </div>

            <div className="chart-wrap large-chart">
              <ResponsiveContainer width="100%" height={300}>
                <LineChart
                  data={chartData}
                  margin={{ top: 15, right: 20, left: 5, bottom: 5 }}
                >
                  <CartesianGrid
                    strokeDasharray="3 3"
                    stroke="#eceaf3"
                  />

                  <XAxis
                    dataKey="time"
                    tick={{ fill: '#9290a3', fontSize: 12 }}
                    axisLine={false}
                    tickLine={false}
                  />

                  <YAxis
                    domain={[0, 132]}
                    tick={{ fill: '#9290a3', fontSize: 12 }}
                    axisLine={false}
                    tickLine={false}
                    label={{
                      value: 'Part III score',
                      angle: -90,
                      position: 'insideLeft',
                    }}
                  />

                  <Tooltip
                    formatter={(value) => [
                      `${Number(value).toFixed(2)} points`,
                      'Estimated score',
                    ]}
                  />

                  <Line
                    type="monotone"
                    dataKey="score"
                    stroke="#8061dc"
                    strokeWidth={3}
                    dot={{ r: 6 }}
                    activeDot={{ r: 8 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <p className="chart-note">
              The connecting line is a visual guide between the three
              estimates. It does not represent a separately trained
              continuous-time progression model.
            </p>
          </section>

          <section className="panel progression-report">
            <div className="panel-heading">
              <div>
                <h3>Baseline vs clinical-enriched models</h3>
                <p>Comparison of baseline and additional clinical features</p>
              </div>
            </div>

            <div className="progression-table-wrap">
              <table className="progression-table">
                <thead>
                  <tr>
                    <th>Horizon</th>
                    <th>Model</th>
                    <th>Predicted score</th>
                    <th>Evaluation MAE</th>
                    <th>Training participants</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ['24 Months', '24_months'],
                    ['36 Months', '36_months'],
                  ].flatMap(([label, key]) => [
                    {
                      label,
                      name: 'Baseline',
                      data: predictions[key],
                      id: `${key}-baseline`,
                    },
                    {
                      label,
                      name: 'Clinical-enriched',
                      data: result.clinical_enriched_predictions?.[key],
                      id: `${key}-enriched`,
                    },
                  ]).map((item) => (
                    <tr key={item.id}>
                      <th>{item.label}</th>
                      <td>{item.name}</td>
                      <td>
                        {item.data?.predicted_score != null
                          ? Number(item.data.predicted_score).toFixed(2)
                          : 'Unavailable'}
                      </td>
                      <td>
                        {item.data?.evaluation_mae != null
                          ? Number(item.data.evaluation_mae).toFixed(2)
                          : 'N/A'}
                      </td>
                      <td>{item.data?.training_participants ?? 'N/A'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <p className="chart-note">
              Clinical-enriched predictions are experimental comparisons.
              Historical MAE represents average cohort-level error, not an
              individual confidence interval. These models have not
              demonstrated statistically significant improvement over
              baseline models.
            </p>
          </section>

          <div className="notice-card">
            <AlertCircle size={19} />
            <div>
              <strong>Important prediction limitations</strong>
              <p>
                {result.disclaimer}
                {' '}
                The reported MAE values represent historical
                cross-validation errors, not individual confidence
                intervals. These estimates have not been externally
                validated and must not guide treatment decisions.
              </p>

              <ul>
                {result.limitations?.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          </div>
        </>
      )}
    </>
  )
}


// ============================================================
// MODEL INSIGHTS
// ============================================================

function Insights() {
  return (
    <>
      <SectionHeading
        eyebrow="MODEL EVALUATION"
        title="Model insights"
        description="Performance of the long-term prediction models."
      />

      <div className="metrics-grid insights-metrics">
        <MetricCard
          icon={Target}
          label="24-month MAE"
          value="8.83"
          detail="Mean absolute error"
          tone="purple"
        />

        <MetricCard
          icon={ChartNoAxesCombined}
          label="24-month RMSE"
          value="11.00"
          detail="Root mean squared error"
          tone="pink"
        />

        <MetricCard
          icon={Activity}
          label="36-month MAE"
          value="9.13"
          detail="Mean absolute error"
          tone="blue"
        />

        <MetricCard
          icon={Database}
          label="Validation folds"
          value="5"
          detail="GroupKFold by participant"
          tone="orange"
        />
      </div>

      <section className="panel insights-panel">
        <div className="panel-heading">
          <div>
            <h3>Prediction horizon comparison</h3>
            <p>
              Mean absolute error · Lower values indicate smaller
              average absolute errors
            </p>
          </div>
        </div>

        <div className="chart-wrap large-chart">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart
              data={benchmarkData}
              layout="vertical"
              margin={{ top: 10, right: 35, left: 15, bottom: 10 }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                horizontal={false}
                stroke="#eceaf3"
              />

              <XAxis
                type="number"
                domain={[0, 12]}
                tick={{ fill: '#9290a3', fontSize: 12 }}
                axisLine={false}
                tickLine={false}
              />

              <YAxis
                type="category"
                dataKey="name"
                width={120}
                tick={{ fill: '#656378', fontSize: 12 }}
                axisLine={false}
                tickLine={false}
              />

              <Tooltip
                formatter={(value) => [
                  `${Number(value).toFixed(3)} points`,
                  'MAE',
                ]}
              />

              <Bar
                dataKey="mae"
                fill="#9170e8"
                radius={[0, 8, 8, 0]}
                barSize={30}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="panel methodology-panel">
        <h3>Validation methodology</h3>

        <div className="method-grid">
          <div>
            <span>Algorithm</span>
            <strong>Ridge Regression</strong>
          </div>

          <div>
            <span>Default features</span>
            <strong>Baseline Part III total</strong>
          </div>

          <div>
            <span>Validation</span>
            <strong>GroupKFold</strong>
          </div>

          <div>
            <span>Outer folds</span>
            <strong>5</strong>
          </div>

          <div>
            <span>24-month cohort</span>
            <strong>106 participants</strong>
          </div>

          <div>
            <span>36-month cohort</span>
            <strong>86 participants</strong>
          </div>
        </div>
      </section>

      <div className="notice-card">
        <AlertCircle size={19} />
        <div>
          <strong>Interpreting model performance</strong>
          <p>
            Both models outperform the persistence benchmark in the
            internal evaluation. However, their predictive performance
            is modest and requires independent external validation.
            A cohort-level MAE does not establish the expected error
            for a particular participant.
          </p>
        </div>
      </div>
    </>
  )
}




// ============================================================
// MRI RESEARCH DASHBOARD
// ============================================================

function MRIUploadPanel() {
  const [file, setFile] = useState(null)
  const [scanId, setScanId] = useState('')
  const [processingStatus, setProcessingStatus] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function handleUpload(event) {
    event.preventDefault()
    if (import.meta.env.PROD) {
      setError(
        'MRI processing is currently unavailable on the deployed research platform.'
      )
      return
    }

    if (!file) {
      setError('Please select an MRI file first.')
      return
    }

    setBusy(true)
    setError('')
    setResult(null)
    setScanId('')
    setProcessingStatus('uploading')

    try {
      const formData = new FormData()
      formData.append('file', file)

      const uploadResponse = await fetch('/api/mri/upload', {
        method: 'POST',
        body: formData,
      })

      const uploadData = await uploadResponse.json()

      if (!uploadResponse.ok) {
        throw new Error(uploadData.detail || 'MRI upload failed.')
      }

      setScanId(uploadData.scan_id)

      const processResponse = await fetch(
        `/api/mri/process/${uploadData.scan_id}`,
        { method: 'POST' }
      )

      const processData = await processResponse.json()

      if (!processResponse.ok) {
        throw new Error(processData.detail || 'Could not start processing.')
      }

      setProcessingStatus('processing')
      setFile(null)

    } catch (err) {
      setProcessingStatus('failed')
      setError(err.message || 'Something went wrong.')
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    if (!scanId || processingStatus !== 'processing') return

    let cancelled = false
    let timer

    async function checkStatus() {
      try {
        const response = await fetch(`/api/mri/scans/${scanId}`)
        const data = await response.json()

        if (!response.ok) {
          throw new Error(data.detail || 'Unable to retrieve scan status.')
        }

        if (cancelled) return

        if (
          data.analysis_status ===
          'segmentation_completed_not_clinically_interpreted'
        ) {
          setResult(data)
          setProcessingStatus('success')
          return
        }

        if (data.analysis_status === 'processing_failed') {
          setProcessingStatus('failed')
          setError(data.message || 'MRI processing failed.')
          return
        }

        timer = setTimeout(checkStatus, 5000)

      } catch (err) {
        if (!cancelled) {
          setError(err.message)
          timer = setTimeout(checkStatus, 5000)
        }
      }
    }

    checkStatus()

    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [scanId, processingStatus])

  const statusLabels = {
    uploading: 'Uploading MRI...',
    processing: 'N4 correction and SynthSeg processing in progress...',
    success: 'MRI segmentation completed successfully.',
    failed: 'MRI processing failed.',
  }

  return (
    <section className="panel mri-upload-panel">
      <div className="mri-upload-heading">
        <div>
          <span className="small-pill">INDIVIDUAL MRI ANALYSIS</span>
          <h3>Upload and process an MRI scan</h3>
          <p>
            Upload a 3D structural MRI in NIfTI format to extract
            regional brain-volume measurements.
          </p>
        </div>
        <Microscope size={30} />
      </div>

      <form onSubmit={handleUpload} className="mri-upload-form">
        <label htmlFor="mri-file">
          Select structural MRI (.nii or .nii.gz)
        </label>

        <input
          id="mri-file"
          type="file"
          accept=".nii,.nii.gz"
          onChange={(event) => setFile(event.target.files?.[0] || null)}
          disabled={busy || processingStatus === 'processing'}
        />

        {file && (
          <p className="mri-selected-file">
            Selected: {file.name}
          </p>
        )}

        <button
          type="submit"
          disabled={!file || busy || processingStatus === 'processing'}
        >
          {busy ? 'Uploading...' : 'Upload and process MRI'}
        </button>
      </form>

      {scanId && (
        <p className="mri-scan-id">
          Scan ID: <code>{scanId}</code>
        </p>
      )}

      {processingStatus && (
        <div className={`mri-upload-status ${processingStatus}`}>
          {processingStatus === 'processing' && (
            <LoaderCircle className="spin" size={19} />
          )}

          {processingStatus === 'success' && (
            <CheckCircle2 size={19} />
          )}

          {processingStatus === 'failed' && (
            <AlertCircle size={19} />
          )}

          <span>{statusLabels[processingStatus]}</span>
        </div>
      )}

      {error && (
        <div className="notice-card mri-error">
          <AlertCircle size={18} />
          <p>{error}</p>
        </div>
      )}

      {result && (
        <div className="mri-patient-results">
          <h3>Individual MRI processing results</h3>

          <div className="mri-result-summary">
            <MetricCard
              icon={Database}
              label="Regional measurements"
              value={result.regional_volume_count}
              detail="SynthSeg anatomical measurements"
              tone="blue"
            />

            <MetricCard
              icon={ShieldCheck}
              label="QC measurements"
              value={Object.keys(result.quality_control).length}
              detail="Automated quality-control outputs"
              tone="blue"
            />
          </div>

          <h4>Image quality control</h4>

          <div className="mri-qc-grid">
            {Object.entries(result.quality_control).map(([name, value]) => (
              <div className="mri-qc-item" key={name}>
                <span>{name}</span>
                <strong>{Number(value).toFixed(4)}</strong>
              </div>
            ))}
          </div>

          <h4>Left-versus-right hemisphere comparison</h4>

          {(() => {
            const volumes = result.regional_volumes || {}
            const pairedRegions = Object.keys(volumes)
              .filter((name) => name.startsWith('left '))
              .map((leftName) => {
                const baseName = leftName.slice(5)
                const rightName = `right ${baseName}`
                const left = Number(volumes[leftName])
                const right = Number(volumes[rightName])

                if (!(rightName in volumes) ||
                    !Number.isFinite(left) ||
                    !Number.isFinite(right)) {
                  return null
                }

                const mean = (left + right) / 2
                const asymmetry = mean > 0
                  ? ((right - left) / mean) * 100
                  : null

                return {
                  region: baseName.replace(/\\b\\w/g, (letter) => letter.toUpperCase()),
                  left,
                  right,
                  asymmetry,
                }
              })
              .filter(Boolean)

            return pairedRegions.length > 0 ? (
              <>
                <section className="panel mri-hemisphere-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Paired regional volumes</h3>
                      <p>Left and right measurements from the same scan · mm³</p>
                    </div>
                    <span className="small-pill">
                      {pairedRegions.length} paired regions
                    </span>
                  </div>

                  <div className="chart-wrap mri-hemisphere-chart">
                    <ResponsiveContainer width="100%" height={Math.max(300, pairedRegions.length * 42)}>
                      <BarChart
                        data={pairedRegions}
                        layout="vertical"
                        margin={{ top: 8, right: 24, left: 12, bottom: 8 }}
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          horizontal={false}
                          stroke="#eceaf3"
                        />
                        <XAxis
                          type="number"
                          tick={{ fill: '#9290a3', fontSize: 11 }}
                          axisLine={false}
                          tickLine={false}
                          tickFormatter={(value) => Number(value).toLocaleString()}
                        />
                        <YAxis
                          type="category"
                          dataKey="region"
                          width={145}
                          tick={{ fill: '#656378', fontSize: 11 }}
                          axisLine={false}
                          tickLine={false}
                          interval={0}
                        />
                        <Tooltip
                          formatter={(value, name) => [
                            `${Number(value).toLocaleString(undefined, { maximumFractionDigits: 2 })} mm³`,
                            name === 'left' ? 'Left hemisphere' : 'Right hemisphere',
                          ]}
                        />
                        <Legend />
                        <Bar
                          dataKey="left"
                          name="Left"
                          fill="#9170e8"
                          radius={[0, 4, 4, 0]}
                          barSize={10}
                        />
                        <Bar
                          dataKey="right"
                          name="Right"
                          fill="#55a6d9"
                          radius={[0, 4, 4, 0]}
                          barSize={10}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </section>

                <div className="mri-table-scroll">
                  <table className="mri-results-table">
                    <thead>
                      <tr>
                        <th>Paired region</th>
                        <th>Left (mm³)</th>
                        <th>Right (mm³)</th>
                        <th>Right-vs-left asymmetry</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pairedRegions.map((region) => (
                        <tr key={region.region}>
                          <td>{region.region}</td>
                          <td>{region.left.toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                          <td>{region.right.toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                          <td>
                            {region.asymmetry === null
                              ? '—'
                              : `${region.asymmetry > 0 ? '+' : ''}${region.asymmetry.toFixed(2)}%`}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <p className="chart-note">
                  Asymmetry is calculated as 100 × (right − left) / the mean of
                  the two hemispheric volumes. It is a descriptive within-scan
                  comparison, not a validated abnormality threshold or diagnostic marker.
                </p>
              </>
            ) : (
              <p className="chart-note">
                No complete left/right regional pairs were available for this scan.
              </p>
            )
          })()}

          <h4>Regional brain volumes</h4>

          <div className="mri-table-scroll">
            <table className="mri-results-table">
              <thead>
                <tr>
                  <th>Brain region</th>
                  <th>Measured volume</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(result.regional_volumes).map(([name, value]) => (
                  <tr key={name}>
                    <td>{name}</td>
                    <td>{Number(value).toLocaleString(undefined, {
                      maximumFractionDigits: 2,
                    })}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="notice-card">
            <AlertCircle size={19} />
            <div>
              <strong>Research limitations</strong>
              <p>
                These are automated segmentation and quality-control
                measurements. They are not a Parkinson's diagnosis,
                validated biomarker, or individual progression prediction.
                No clinical interpretation is provided.
              </p>
            </div>
          </div>
        </div>
      )}

      <p className="mri-upload-warning">
        Research prototype only. Do not upload identifiable patient
        scans or sensitive clinical information. This development
        endpoint does not yet provide production-grade authentication,
        encryption, or patient-data access controls.
      </p>
    </section>
  )
}

function MRIResearch() {
  const [cohort, setCohort] = useState('full_cohort')
  const [summary, setSummary] = useState(null)
  const [regions, setRegions] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    if (import.meta.env.PROD) {
      setError(
        'MRI research data is currently unavailable on the deployed platform. Clinical prediction services remain available.'
      )
      setLoading(false)
      return
    }

    let cancelled = false

    async function loadMRIData() {
      setLoading(true)
      setError('')

      try {
        const [summaryResponse, regionsResponse] = await Promise.all([
          fetch('/api/mri/summary'),
          fetch(`/api/mri/regions?cohort=${cohort}`),
        ])

        if (!summaryResponse.ok || !regionsResponse.ok) {
          throw new Error('Unable to load MRI research data.')
        }

        const summaryData = await summaryResponse.json()
        const regionsData = await regionsResponse.json()

        if (summaryData.status !== 'success' ||
            regionsData.status !== 'success') {
          throw new Error('The MRI API returned an unsuccessful response.')
        }

        if (!cancelled) {
          setSummary(summaryData)
          setRegions(regionsData.regions || [])
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.message || 'Could not connect to the MRI API.')
        }
      } finally {
        if (!cancelled) {
          setLoading(false)
        }
      }
    }

    loadMRIData()

    return () => {
      cancelled = true
    }
  }, [cohort])

  const cohortData = cohort === 'qc_filtered'
    ? summary?.qc_filtered_cohort
    : summary?.full_cohort

  const chartData = regions.map((region) => ({
    ...region,
    chartLabel: region.label,
    effect: Number(region.adjusted_effect_percent),
  }))

  return (
    <>
      <SectionHeading
        eyebrow="STRUCTURAL NEUROIMAGING RESEARCH"
        title="MRI research analysis"
        description="Exploratory comparison of regional brain volumes between Parkinson's and control participants in the NeuroCon cohort."
      />

      <section className="panel mri-intro-panel">
        <div className="mri-intro-icon">
          <Microscope size={25} />
        </div>
        <div>
          <h3>NeuroCon structural MRI study</h3>
          <p>
            T1-weighted structural MRI data were processed to extract
            regional brain-volume measurements. The analysis compares
            Parkinson's participants with control participants.
          </p>
          <span className="small-pill">Cross-sectional research</span>
        </div>
      </section>

      <MRIUploadPanel />

      {error && (
        <div className="notice-card mri-error">
          <AlertCircle size={19} />
          <div>
            <strong>MRI data unavailable</strong>
            <p>{error} Check that the FastAPI backend is running.</p>
          </div>
        </div>
      )}

      {loading && (
        <section className="panel mri-loading">
          <LoaderCircle className="spin" size={24} />
          <span>Loading MRI research results...</span>
        </section>
      )}

      {!loading && summary && (
        <>
          <div className="mri-cohort-toolbar">
            <div>
              <h3>Study cohort</h3>
              <p>Select the population used in the regional analysis.</p>
            </div>

            <div className="mri-cohort-buttons">
              <button
                className={cohort === 'full_cohort' ? 'selected' : ''}
                onClick={() => setCohort('full_cohort')}
              >
                Full cohort
              </button>
              <button
                className={cohort === 'qc_filtered' ? 'selected' : ''}
                onClick={() => setCohort('qc_filtered')}
              >
                QC-filtered
              </button>
            </div>
          </div>

          <div className="metrics-grid mri-metrics">
            <MetricCard
              icon={Database}
              label="Participants"
              value={cohortData?.participants ?? '—'}
              detail="Selected MRI cohort"
              tone="purple"
            />

            <MetricCard
              icon={BrainCircuit}
              label="Parkinson's"
              value={cohortData?.parkinsons ?? '—'}
              detail="PD participants"
              tone="pink"
            />

            <MetricCard
              icon={HeartPulse}
              label="Controls"
              value={cohortData?.controls ?? '—'}
              detail="Control participants"
              tone="blue"
            />

            <MetricCard
              icon={Target}
              label="Regions tested"
              value={summary.analysis?.regions_tested ?? '—'}
              detail="Regional volume measures"
              tone="orange"
            />
          </div>

          <section className="panel mri-chart-panel">
            <div className="panel-heading">
              <div>
                <h3>Adjusted regional volume effects</h3>
                <p>
                  Estimated percentage difference associated with
                  Parkinson's status after allometric adjustment
                </p>
              </div>
              <span className="small-pill">Exploratory estimates</span>
            </div>

            <div className="chart-wrap mri-chart-wrap">
              <ResponsiveContainer width="100%" height={590}>
                <BarChart
                  data={chartData}
                  layout="vertical"
                  margin={{ top: 8, right: 30, left: 12, bottom: 8 }}
                >
                  <CartesianGrid
                    strokeDasharray="3 3"
                    horizontal={false}
                    stroke="#eceaf3"
                  />

                  <XAxis
                    type="number"
                    tick={{ fill: '#9290a3', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                    tickFormatter={(value) => `${value}%`}
                  />

                  <YAxis
                    type="category"
                    dataKey="chartLabel"
                    width={165}
                    tick={{ fill: '#656378', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                    interval={0}
                  />

                  <Tooltip
                    formatter={(value) => [
                      `${Number(value).toFixed(2)}%`,
                      'Adjusted effect',
                    ]}
                    labelFormatter={(label) => label}
                  />

                  <ReferenceLine
                    x={0}
                    stroke="#777489"
                    strokeWidth={1.5}
                  />

                  <Bar
                    dataKey="effect"
                    fill="#9170e8"
                    radius={[0, 5, 5, 0]}
                    barSize={17}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <p className="chart-note">
              Positive and negative values indicate estimated directions
              of association, not confirmed disease-related changes.
              The zero line represents no estimated difference.
            </p>
          </section>

          <section className="panel mri-table-panel">
            <div className="panel-heading">
              <div>
                <h3>Regional statistical results</h3>
                <p>
                  Permutation testing and wild bootstrap with
                  Benjamini-Hochberg false-discovery-rate correction
                </p>
              </div>
              <span className="small-pill">
                {regions.length} regions
              </span>
            </div>

            <div className="mri-table-scroll">
              <table className="mri-results-table">
                <thead>
                  <tr>
                    <th>Brain region</th>
                    <th>Adjusted effect</th>
                    <th>Permutation p</th>
                    <th>Permutation q</th>
                    <th>Bootstrap p</th>
                    <th>Bootstrap q</th>
                    <th>FDR result</th>
                  </tr>
                </thead>
                <tbody>
                  {regions.map((region) => (
                    <tr key={region.region}>
                      <td>{region.label}</td>
                      <td>
                        {Number(region.adjusted_effect_percent).toFixed(2)}%
                      </td>
                      <td>{Number(region.permutation_p).toFixed(4)}</td>
                      <td>{Number(region.permutation_q).toFixed(4)}</td>
                      <td>{Number(region.wild_bootstrap_p).toFixed(4)}</td>
                      <td>{Number(region.wild_bootstrap_q).toFixed(4)}</td>
                      <td>
                        <span className="mri-not-significant">
                          Not significant
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <div className="metrics-grid mri-summary-metrics">
            <MetricCard
              icon={Target}
              label="FDR-significant regions"
              value={summary.analysis?.fdr_significant_regions ?? 0}
              detail="After multiple-testing correction"
              tone="orange"
            />

            <MetricCard
              icon={Activity}
              label="Permutations"
              value={Number(summary.analysis?.permutations || 0).toLocaleString()}
              detail="Freedman-Lane procedure"
              tone="blue"
            />

            <MetricCard
              icon={ChartNoAxesCombined}
              label="Bootstrap replicates"
              value={Number(summary.analysis?.bootstrap_replicates || 0).toLocaleString()}
              detail="Wild bootstrap procedure"
              tone="purple"
            />
          </div>

          <div className="notice-card">
            <AlertCircle size={19} />
            <div>
              <strong>Scientific interpretation and limitations</strong>
              <p>
                No tested brain region passed false-discovery-rate
                correction. These findings do not establish a validated
                Parkinson's biomarker, diagnostic capability, individual
                prognosis, or future disease progression.
              </p>
              <ul>
                {(summary.limitations || []).map((item) => (
                  <li key={item}>{item}</li>
                ))}
                <li>
                  The MRI cohort is separate from the PPMI longitudinal
                  cohort used by the 24- and 36-month prediction models.
                </li>
              </ul>
            </div>
          </div>
        </>
      )}
    </>
  )
}


// ============================================================
// UNIFIED PREDICTION WORKSPACE
// ============================================================

function Prediction({ apiStatus }) {
  const [section, setSection] = useState('patient')

  const sections = [
    { id: 'patient', label: 'Patient Information' },
    { id: 'analysis', label: 'Unified Patient Analysis' },
  ]

  return (
    <>
      <SectionHeading
        eyebrow="PARKINSON'S RESEARCH WORKSPACE"
        title="Patient Analysis"
        description="Patient information, clinical progression and MRI analysis in one workspace."
      />

      <div className="mri-cohort-toolbar prediction-toolbar">
        <div>
          <h3>Patient analysis workflow</h3>
          <p>Select a workspace to continue.</p>
        </div>

        <div className="mri-cohort-buttons prediction-tabs">
          {sections.map((item) => (
            <button
              key={item.id}
              type="button"
              className={section === item.id ? 'selected' : ''}
              aria-pressed={section === item.id}
              onClick={() => setSection(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {section === 'patient' && <PatientManagement />}

      {section === 'analysis' && (
        <>
          <Assessment apiStatus={apiStatus} />


          <NeuroConClassifier />
        </>
      )}
    </>
  )
}


// ============================================================
// ABOUT
// ============================================================

function About({ modelInfo }) {
  return (
    <>
      <SectionHeading
        eyebrow="PROJECT INFORMATION"
        title="About NEURAVIA"
        description="A Parkinson's longitudinal research prediction prototype."
      />

      <section className="about-hero panel">
        <div className="about-logo">
          <BrainCircuit size={34} />
        </div>

        <div>
          <h2>NEURAVIA</h2>
          <p>Neurodegenerative research intelligence</p>
        </div>

        <span className="version-pill">Version 2.0</span>
      </section>

      <div className="about-grid">
        <section className="panel about-card">
          <Database size={23} />
          <h3>Research dataset</h3>
          <p>
            Longitudinal Parkinson's Progression Markers Initiative
            (PPMI) data.
          </p>
        </section>

        <section className="panel about-card">
          <BrainCircuit size={23} />
          <h3>Prediction model</h3>
          <p>
            Ridge Regression trained using baseline MDS-UPDRS Part III
            total scores.
          </p>
        </section>

        <section className="panel about-card">
          <Target size={23} />
          <h3>Prediction target</h3>
          <p>
            Future MDS-UPDRS Part III motor examination scores at
            approximately 24 and 36 months.
          </p>
        </section>
      </div>

      <section className="panel methodology-panel">
        <h3>Model configuration</h3>

        <div className="method-grid">
          <div>
            <span>Dataset</span>
            <strong>{modelInfo?.dataset || 'PPMI'}</strong>
          </div>

          <div>
            <span>Algorithm</span>
            <strong>{modelInfo?.algorithm || 'Ridge Regression'}</strong>
          </div>

          <div>
            <span>Model version</span>
            <strong>{modelInfo?.version || '2.0.0'}</strong>
          </div>

          <div>
            <span>24-month cohort</span>
            <strong>106 participants</strong>
          </div>

          <div>
            <span>36-month cohort</span>
            <strong>86 participants</strong>
          </div>

          <div>
            <span>Prediction horizons</span>
            <strong>24 and 36 months</strong>
          </div>
        </div>
      </section>

      <div className="notice-card">
        <ShieldCheck size={19} />
        <div>
          <strong>Research use only</strong>
          <p>
            NEURAVIA is an experimental research prototype. It is not
            a medical device, diagnostic system, or substitute for
            professional clinical assessment. Its estimates must not
            be used to make treatment decisions.
          </p>
        </div>
      </div>
    </>
  )
}


// ============================================================
// MAIN APPLICATION
// ============================================================

function App() {
  const [activePage, setActivePage] = useState('dashboard')
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [apiStatus, setApiStatus] = useState('checking')
  const [modelInfo, setModelInfo] = useState(null)

  useEffect(() => {
    let cancelled = false

    async function loadSystemInfo() {
      try {
        const [healthResponse, infoResponse] = await Promise.all([
          apiFetch('/api/health'),
          apiFetch('/api/model-info'),
        ])

        if (!healthResponse.ok || !infoResponse.ok) {
          throw new Error('API unavailable')
        }

        const health = await healthResponse.json()
        const info = await infoResponse.json()

        if (!cancelled) {
          setApiStatus(
            health.status === 'healthy' ? 'online' : 'offline'
          )
          setModelInfo(info)
        }
      } catch {
        if (!cancelled) {
          setApiStatus('offline')
        }
      }
    }

    loadSystemInfo()

    return () => {
      cancelled = true
    }
  }, [])

  function navigate(page) {
    setActivePage(page)
    setSidebarOpen(false)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const pageTitles = {
    dashboard: 'Dashboard',
    prediction: 'Prediction',
    insights: 'Model Insights',
    about: 'About NEURAVIA',
  }

  return (
    <div className="app-shell">
      {sidebarOpen && (
        <button
          className="mobile-overlay"
          aria-label="Close menu"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark">
            <BrainCircuit size={25} />
          </div>

          <div className="brand-name">
            NEURAVIA
            <span>RESEARCH INTELLIGENCE</span>
          </div>

          <button
            className="mobile-close"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close sidebar"
          >
            <X size={20} />
          </button>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav className="main-nav">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav-item ${
                activePage === id ? 'active' : ''
              }`}
              onClick={() => navigate(id)}
            >
              <Icon size={19} />
              <span>{label}</span>

              {activePage === id && (
                <span className="active-indicator" />
              )}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <div
              className={`status-dot ${
                apiStatus === 'online'
                  ? 'online'
                  : apiStatus === 'offline'
                    ? 'offline'
                    : ''
              }`}
            />

            <div>
              <strong>API connection</strong>
              <span>
                {apiStatus === 'online'
                  ? 'Connected'
                  : apiStatus === 'checking'
                    ? 'Checking...'
                    : 'Offline'}
              </span>
            </div>
          </div>

          <div className="sidebar-footer">
            <div className="footer-avatar">N</div>
            <div>
              <strong>NEURAVIA</strong>
              <span>Research workspace</span>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="menu-toggle"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open menu"
            >
              <Menu size={21} />
            </button>

            <div className="breadcrumb">
              Workspace
              <ChevronRight size={14} />
              <strong>{pageTitles[activePage]}</strong>
            </div>
          </div>

          <div className="topbar-right">
            <div
              className={`connection-chip ${
                apiStatus === 'online' ? 'connected' : ''
              }`}
            >
              <span className="status-dot" />

              {apiStatus === 'online'
                ? 'System online'
                : apiStatus === 'checking'
                  ? 'Checking API'
                  : 'API offline'}
            </div>

            <div className="topbar-avatar">N</div>
          </div>
        </header>

        <div className="page-content">
          {activePage === 'dashboard' && (
            <Dashboard
              apiStatus={apiStatus}
              onNavigate={navigate}
            />
          )}

          {activePage === 'prediction' && (
            <Prediction apiStatus={apiStatus} />
          )}

          {activePage === 'insights' && <Insights />}

          {activePage === 'about' && (
            <About modelInfo={modelInfo} />
          )}

          <footer className="app-footer">
            <span>
              © 2026 NEURAVIA · Parkinson's research prototype
            </span>
            <span>Not intended for clinical decision-making</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
