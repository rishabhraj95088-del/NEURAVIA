
import { useEffect, useState } from 'react'
import {
  Activity,
  BrainCircuit,
  LayoutDashboard,
  ClipboardPlus,
  ChartNoAxesCombined,
  Info,
  Settings,
  Bell,
  Search,
  Menu,
  X,
  ArrowUpRight,
  ArrowDownRight,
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
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts'
import './App.css'

const MODEL_METRICS = {
  participantMae: 7.343667,
  pooledMae: 7.305881,
  rmse: 9.527638,
  r2: 0.581413,
}

const benchmarkData = [
  { name: 'NEURAVIA model', mae: 7.343667 },
  { name: 'Baseline-only model', mae: 7.482193 },
  { name: 'Persistence benchmark', mae: 7.703237 },
]

const navigation = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'assessment', label: 'Patient Assessment', icon: ClipboardPlus },
  { id: 'insights', label: 'Model Insights', icon: ChartNoAxesCombined },
  { id: 'about', label: 'About NEURAVIA', icon: Info },
]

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

function Dashboard({ apiStatus, modelInfo, onNavigate }) {
  return (
    <>
      <SectionHeading
        eyebrow="RESEARCH OVERVIEW"
        title="Good to see you."
        description="Your Parkinson's research intelligence workspace."
        action={
          <button className="primary-button" onClick={() => onNavigate('assessment')}>
            <ClipboardPlus size={17} />
            New assessment
          </button>
        }
      />

      <div className="welcome-banner">
        <div className="welcome-copy">
          <div className="welcome-tag"><Sparkles size={14} /> NEURAVIA RESEARCH PLATFORM</div>
          <h2>Turning clinical data into<br />research insights.</h2>
          <p>
            Explore longitudinal Parkinson's research data and estimate
            approximately 12-month motor examination scores.
          </p>
          <button className="banner-button" onClick={() => onNavigate('assessment')}>
            Start an assessment <ChevronRight size={16} />
          </button>
        </div>
        <div className="banner-art">
          <div className="art-orbit orbit-one" />
          <div className="art-orbit orbit-two" />
          <div className="art-core"><BrainCircuit size={58} strokeWidth={1.25} /></div>
          <div className="art-node node-one"><Activity size={19} /></div>
          <div className="art-node node-two"><HeartPulse size={19} /></div>
          <div className="art-node node-three"><Microscope size={19} /></div>
        </div>
      </div>

      <div className="section-subtitle">
        <h3>Model at a glance</h3>
        <span>PPMI longitudinal research cohort</span>
      </div>

      <div className="metrics-grid">
        <MetricCard
          icon={Database}
          label="Training records"
          value={modelInfo?.training_records ?? '749'}
          detail="Exact 12-month cohort"
          tone="purple"
        />
        <MetricCard
          icon={Activity}
          label="Participants"
          value={modelInfo?.training_participants ?? '448'}
          detail="Unique research participants"
          tone="pink"
        />
        <MetricCard
          icon={Target}
          label="Participant MAE"
          value={MODEL_METRICS.participantMae.toFixed(2)}
          detail="Nested participant-level CV"
          tone="blue"
        />
        <MetricCard
          icon={ChartNoAxesCombined}
          label="Cross-validation R²"
          value={MODEL_METRICS.r2.toFixed(3)}
          detail="Pooled out-of-fold predictions"
          tone="orange"
        />
      </div>

      <div className="dashboard-grid">
        <section className="panel benchmark-panel">
          <div className="panel-heading">
            <div>
              <h3>Model benchmark</h3>
              <p>Participant-level mean absolute error</p>
            </div>
            <span className="small-pill">Lower is better</span>
          </div>
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={245}>
              <BarChart data={benchmarkData} layout="vertical" margin={{ top: 5, right: 24, left: 12, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#eceaf3" />
                <XAxis type="number" domain={[0, 9]} tick={{ fill: '#9290a3', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis type="category" dataKey="name" width={130} tick={{ fill: '#656378', fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip
                  formatter={(value) => [`${Number(value).toFixed(2)} points`, 'Participant MAE']}
                  contentStyle={{ borderRadius: 12, border: '1px solid #eeeaf5', fontSize: 12 }}
                />
                <Bar dataKey="mae" fill="#9170e8" radius={[0, 7, 7, 0]} barSize={22} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="chart-note">
            The expanded model's advantage over baseline-only was not statistically conclusive
            in paired bootstrap comparison.
          </p>
        </section>

        <section className="panel status-panel">
          <div className="panel-heading">
            <div>
              <h3>System status</h3>
              <p>Live application connectivity</p>
            </div>
            <span className={`status-dot ${apiStatus === 'online' ? 'online' : 'offline'}`} />
          </div>
          <div className="system-status-row">
            <div className="status-icon"><CheckCircle2 size={18} /></div>
            <div><strong>Frontend</strong><span>React application</span></div>
            <span className="status-text online-text">Active</span>
          </div>
          <div className="system-status-row">
            <div className="status-icon"><Activity size={18} /></div>
            <div><strong>Prediction API</strong><span>FastAPI backend</span></div>
            <span className={`status-text ${apiStatus === 'online' ? 'online-text' : 'offline-text'}`}>
              {apiStatus === 'online' ? 'Connected' : 'Unavailable'}
            </span>
          </div>
          <div className="system-status-row">
            <div className="status-icon"><BrainCircuit size={18} /></div>
            <div><strong>ML model</strong><span>Ridge Regression</span></div>
            <span className="status-text online-text">Loaded</span>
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
            NEURAVIA estimates a future MDS-UPDRS Part III score. It does not diagnose
            Parkinson's disease or establish an individual's disease progression.
            Model performance varies between participants.
          </p>
        </div>
      </div>
    </>
  )
}

function Assessment({ apiStatus }) {
  const [partThree, setPartThree] = useState('36')
  const [partTwo, setPartTwo] = useState('6')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function handleSubmit(event) {
    event.preventDefault()
    setError('')
    setResult(null)

    const baseline = Number(partThree)
    const partTwoValue = partTwo.trim() === '' ? null : Number(partTwo)

    if (!Number.isFinite(baseline) || baseline < 0 || baseline > 132) {
      setError('Enter a valid Part III score between 0 and 132.')
      return
    }

    if (partTwoValue !== null && (!Number.isFinite(partTwoValue) || partTwoValue < 0 || partTwoValue > 52)) {
      setError('Enter a valid Part II score between 0 and 52, or leave it blank.')
      return
    }

    setLoading(true)
    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          baseline_np3tot: baseline,
          np2ptot: partTwoValue,
        }),
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'The prediction request failed.')
      }
      setResult(data)
    } catch (err) {
      setError(err.message || 'Unable to connect to the prediction API.')
    } finally {
      setLoading(false)
    }
  }

  const difference = result?.estimated_score_difference
  const direction = difference > 0.05 ? 'higher' : difference < -0.05 ? 'lower' : 'similar'

  return (
    <>
      <SectionHeading
        eyebrow="CLINICAL RESEARCH INPUT"
        title="Patient assessment"
        description="Enter baseline MDS-UPDRS scores to request a model estimate."
      />

      <div className="assessment-layout">
        <section className="panel form-panel">
          <div className="form-intro">
            <div className="form-icon"><ClipboardPlus size={22} /></div>
            <div>
              <h3>Baseline assessment</h3>
              <p>Provide the participant's baseline total scores.</p>
            </div>
          </div>

          <form onSubmit={handleSubmit}>
            <div className="field-group">
              <label htmlFor="np3">MDS-UPDRS Part III total <span className="required">*</span></label>
              <p className="field-help">Motor examination score · Range: 0–132</p>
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
              <label htmlFor="np2">MDS-UPDRS Part II total <span className="optional">(Optional)</span></label>
              <p className="field-help">Motor experiences of daily living · Range: 0–52</p>
              <input
                id="np2"
                type="number"
                min="0"
                max="52"
                step="1"
                value={partTwo}
                onChange={(event) => setPartTwo(event.target.value)}
                placeholder="e.g. 6"
              />
              <span className="input-footnote">If omitted, the model's training median imputation is applied.</span>
            </div>

            {error && (
              <div className="form-error"><AlertCircle size={17} />{error}</div>
            )}

            <button className="primary-button submit-button" type="submit" disabled={loading || apiStatus !== 'online'}>
              {loading ? <LoaderCircle className="spin" size={18} /> : <BrainCircuit size={18} />}
              {loading ? 'Generating estimate...' : 'Generate research estimate'}
            </button>
            {apiStatus !== 'online' && <p className="api-warning">Prediction API is offline. Start the FastAPI server to continue.</p>}
          </form>

          <div className="form-disclaimer">
            <ShieldCheck size={16} />
            No patient name or direct identifier is requested or stored by this form.
          </div>
        </section>

        <section className="panel result-panel">
          {!result ? (
            <div className="empty-result">
              <div className="empty-result-icon"><BrainCircuit size={34} /></div>
              <h3>Prediction results</h3>
              <p>Your model estimate will appear here after you submit the baseline assessment.</p>
              <div className="result-hint"><Clock3 size={15} /> Approximate horizon: 12 months</div>
            </div>
          ) : (
            <div className="result-content">
              <div className="result-success"><CheckCircle2 size={16} /> Prediction generated successfully</div>
              <div className="result-overline">ESTIMATED FUTURE PART III SCORE</div>
              <div className="result-score">{Number(result.predicted_future_np3tot).toFixed(2)}</div>
              <div className="result-horizon"><Clock3 size={15} /> {result.prediction_horizon}</div>
              <div className="result-divider" />
              <div className="result-comparison">
                <div><span>Baseline score</span><strong>{Number(result.baseline_np3tot).toFixed(0)}</strong></div>
                <div><span>Estimated difference</span><strong className={difference > 0 ? 'difference-up' : difference < 0 ? 'difference-down' : ''}>
                  {difference > 0 ? '+' : ''}{Number(difference).toFixed(2)}
                </strong></div>
              </div>
              <div className="direction-note">
                The model estimate is {direction} than the supplied baseline score.
                This numerical difference should not be interpreted as a clinically meaningful
                change or a guaranteed individual outcome.
              </div>
              <div className="result-meta">
                <span>Model: {result.model_version}</span>
                <span>Algorithm: Ridge Regression</span>
              </div>
              <div className="result-limitations">
                <strong>Important limitations</strong>
                <ul>
                  {result.limitations?.map((item) => <li key={item}>{item}</li>)}
                </ul>
              </div>
            </div>
          )}
        </section>
      </div>
    </>
  )
}

function Insights() {
  return (
    <>
      <SectionHeading
        eyebrow="MODEL EVALUATION"
        title="Model insights"
        description="Performance from participant-level nested cross-validation."
      />
      <div className="metrics-grid insights-metrics">
        <MetricCard icon={Target} label="Participant MAE" value="7.34" detail="Mean absolute error" tone="purple" />
        <MetricCard icon={ChartNoAxesCombined} label="Pooled RMSE" value="9.53" detail="Root mean squared error" tone="pink" />
        <MetricCard icon={Activity} label="Pooled R²" value="0.581" detail="Out-of-fold predictions" tone="blue" />
        <MetricCard icon={Database} label="Outer folds" value="5" detail="GroupKFold by participant" tone="orange" />
      </div>
      <section className="panel insights-panel">
        <div className="panel-heading">
          <div><h3>Benchmark comparison</h3><p>Participant-level MAE · Lower values indicate smaller average absolute errors</p></div>
        </div>
        <div className="chart-wrap large-chart">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={benchmarkData} layout="vertical" margin={{ top: 10, right: 35, left: 15, bottom: 10 }}>
              <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#eceaf3" />
              <XAxis type="number" domain={[0, 9]} tick={{ fill: '#9290a3', fontSize: 12 }} axisLine={false} tickLine={false} />
              <YAxis type="category" dataKey="name" width={150} tick={{ fill: '#656378', fontSize: 12 }} axisLine={false} tickLine={false} />
              <Tooltip formatter={(value) => [`${Number(value).toFixed(3)} points`, 'Participant MAE']} />
              <Bar dataKey="mae" fill="#9170e8" radius={[0, 8, 8, 0]} barSize={30} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>
      <div className="notice-card">
        <AlertCircle size={19} />
        <div>
          <strong>Interpretation of model comparison</strong>
          <p>
            The selected model's improvement over the baseline-only model was not
            statistically conclusive in paired bootstrap testing. The comparison
            against the persistence benchmark did show a statistically supported
            improvement in the evaluated cohort. These are research validation results,
            not evidence of clinical readiness.
          </p>
        </div>
      </div>
      <section className="panel methodology-panel">
        <h3>Validation methodology</h3>
        <div className="method-grid">
          <div><span>Model</span><strong>Ridge Regression</strong></div>
          <div><span>Features</span><strong>Baseline Part III + Part II</strong></div>
          <div><span>Validation</span><strong>Nested GroupKFold</strong></div>
          <div><span>Grouping</span><strong>Participant-disjoint folds</strong></div>
          <div><span>Training cohort</span><strong>749 records · 448 participants</strong></div>
          <div><span>Prediction horizon</span><strong>Approximately 12 months</strong></div>
        </div>
      </section>
    </>
  )
}

function About({ modelInfo }) {
  return (
    <>
      <SectionHeading
        eyebrow="PROJECT INFORMATION"
        title="About NEURAVIA"
        description="A Parkinson's longitudinal research prediction prototype."
      />
      <section className="about-hero panel">
        <div className="about-logo"><BrainCircuit size={34} /></div>
        <div>
          <h2>NEURAVIA</h2>
          <p>Neurodegenerative research intelligence</p>
        </div>
        <span className="version-pill">Version 1.0</span>
      </section>
      <div className="about-grid">
        <section className="panel about-card">
          <Database size={23} />
          <h3>Research dataset</h3>
          <p>Longitudinal Parkinson's Progression Markers Initiative (PPMI) data.</p>
        </section>
        <section className="panel about-card">
          <BrainCircuit size={23} />
          <h3>Prediction model</h3>
          <p>Ridge Regression using baseline MDS-UPDRS Part III and Part II total scores.</p>
        </section>
        <section className="panel about-card">
          <Target size={23} />
          <h3>Prediction target</h3>
          <p>Future MDS-UPDRS Part III motor examination score at approximately 12 months.</p>
        </section>
      </div>
      <section className="panel methodology-panel">
        <h3>Model configuration</h3>
        <div className="method-grid">
          <div><span>Dataset</span><strong>{modelInfo?.dataset || 'PPMI'}</strong></div>
          <div><span>Algorithm</span><strong>{modelInfo?.algorithm || 'Ridge Regression'}</strong></div>
          <div><span>Model version</span><strong>{modelInfo?.model_version || '1.0'}</strong></div>
          <div><span>Training records</span><strong>{modelInfo?.training_records || 749}</strong></div>
          <div><span>Training participants</span><strong>{modelInfo?.training_participants || 448}</strong></div>
          <div><span>Prediction horizon</span><strong>Approximately 12 months</strong></div>
        </div>
      </section>
      <div className="notice-card">
        <ShieldCheck size={19} />
        <div>
          <strong>Research use only</strong>
          <p>
            NEURAVIA is an experimental research prototype. It is not a medical device,
            diagnostic system, or substitute for professional clinical assessment.
            Its estimates must not be used to make treatment decisions.
          </p>
        </div>
      </div>
    </>
  )
}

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
          fetch('/api/health'),
          fetch('/api/model-info'),
        ])
        if (!healthResponse.ok || !infoResponse.ok) throw new Error('API unavailable')
        const health = await healthResponse.json()
        const info = await infoResponse.json()
        if (!cancelled) {
          setApiStatus(health.status === 'healthy' ? 'online' : 'offline')
          setModelInfo(info)
        }
      } catch {
        if (!cancelled) setApiStatus('offline')
      }
    }

    loadSystemInfo()
    return () => { cancelled = true }
  }, [])

  function navigate(page) {
    setActivePage(page)
    setSidebarOpen(false)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const pageTitles = {
    dashboard: 'Dashboard',
    assessment: 'Patient Assessment',
    insights: 'Model Insights',
    about: 'About NEURAVIA',
  }

  return (
    <div className="app-shell">
      {sidebarOpen && <button className="mobile-overlay" aria-label="Close menu" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark"><BrainCircuit size={25} /></div>
          <div className="brand-name">NEURAVIA<span>RESEARCH INTELLIGENCE</span></div>
          <button className="mobile-close" onClick={() => setSidebarOpen(false)} aria-label="Close sidebar"><X size={20} /></button>
        </div>

        <div className="nav-label">WORKSPACE</div>
        <nav className="main-nav">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button key={id} className={`nav-item ${activePage === id ? 'active' : ''}`} onClick={() => navigate(id)}>
              <Icon size={19} />
              <span>{label}</span>
              {activePage === id && <span className="active-indicator" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <div className={`status-dot ${apiStatus === 'online' ? 'online' : apiStatus === 'offline' ? 'offline' : ''}`} />
            <div><strong>API connection</strong><span>{apiStatus === 'online' ? 'Connected' : apiStatus === 'checking' ? 'Checking...' : 'Offline'}</span></div>
          </div>
          <div className="sidebar-footer">
            <div className="footer-avatar">N</div>
            <div><strong>NEURAVIA</strong><span>Research workspace</span></div>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="menu-toggle" onClick={() => setSidebarOpen(true)} aria-label="Open menu"><Menu size={21} /></button>
            <div className="breadcrumb">Workspace <ChevronRight size={14} /> <strong>{pageTitles[activePage]}</strong></div>
          </div>
          <div className="topbar-right">
            <div className={`connection-chip ${apiStatus === 'online' ? 'connected' : ''}`}>
              <span className="status-dot" /> {apiStatus === 'online' ? 'System online' : apiStatus === 'checking' ? 'Checking API' : 'API offline'}
            </div>
            <div className="topbar-avatar">N</div>
          </div>
        </header>

        <div className="page-content">
          {activePage === 'dashboard' && <Dashboard apiStatus={apiStatus} modelInfo={modelInfo} onNavigate={navigate} />}
          {activePage === 'assessment' && <Assessment apiStatus={apiStatus} />}
          {activePage === 'insights' && <Insights />}
          {activePage === 'about' && <About modelInfo={modelInfo} />}
          <footer className="app-footer">
            <span>© 2026 NEURAVIA · Parkinson's research prototype</span>
            <span>Not intended for clinical decision-making</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
