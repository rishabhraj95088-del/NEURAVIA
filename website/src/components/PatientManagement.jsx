
import { useEffect, useMemo, useState } from 'react'
import NeuroConClassifier from './NeuroConClassifier'
import {
  login,
  registerAccount,
  logout,
  getCurrentUser,
  getPatients,
  registerPatient,
  getPatient,
} from '../api'
import {
  Users,
  UserPlus,
  Search,
  RefreshCw,
  LogOut,
  Eye,
  ArrowLeft,
  ShieldCheck,
  AlertCircle,
  CheckCircle2,
  LoaderCircle,
  ClipboardPlus,
} from 'lucide-react'

export default function PatientManagement() {
  const [user, setUser] = useState(null)
  const [initializing, setInitializing] = useState(true)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [authMode, setAuthMode] = useState('login')
  const [signupForm, setSignupForm] = useState({
    full_name: '',
    email: '',
    password: '',
    requested_role: 'patient',
  })
  const [patients, setPatients] = useState([])
  const [search, setSearch] = useState('')
  const [selectedPatient, setSelectedPatient] = useState(null)
  const [showRegistration, setShowRegistration] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [form, setForm] = useState({
    full_name: '',
    date_of_birth: '',
    gender: '',
    occupation: '',
    contact_number: '',
  })

  useEffect(() => {
    let cancelled = false

    async function restoreSession() {
      try {
        const currentUser = await getCurrentUser()

        if (!cancelled && currentUser) {
          setUser(currentUser)
        }
      } catch (err) {
        if (!cancelled) setError(err.message)
      } finally {
        if (!cancelled) setInitializing(false)
      }
    }

    restoreSession()

    return () => {
      cancelled = true
    }
  }, [])

  async function loadPatients() {
    setLoading(true)
    setError('')

    try {
      const result = await getPatients()
      setPatients(result.patients || [])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (user) loadPatients()
  }, [user])

  async function handleLogin(event) {
    event.preventDefault()
    setLoading(true)
    setError('')
    setSuccess('')

    try {
      const loggedInUser = await login(email.trim(), password)
      setUser(loggedInUser)
      setPassword('')
      setSuccess('Login successful.')
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function handleSignup(event) {
    event.preventDefault()
    setLoading(true)
    setError('')
    setSuccess('')

    try {
      const result = await registerAccount({
        full_name: signupForm.full_name.trim(),
        email: signupForm.email.trim(),
        password: signupForm.password,
        requested_role: signupForm.requested_role,
      })

      setEmail(signupForm.email.trim())
      setPassword('')
      setSignupForm({
        full_name: '',
        email: '',
        password: '',
        requested_role: 'patient',
      })

      // Registration now returns an authenticated session for both roles.
      setUser(result.user)
      setAuthMode('login')

      setSuccess(
        result.message ||
        'Account created successfully. You are now signed in.'
      )
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  function updateSignupField(event) {
    const { name, value } = event.target

    setSignupForm((previous) => ({
      ...previous,
      [name]: value,
    }))
  }

  function handleLogout() {
    logout()
    setUser(null)
    setPatients([])
    setSelectedPatient(null)
    setShowRegistration(false)
    setSuccess('')
    setError('')
  }

  function updateField(event) {
    const { name, value } = event.target

    setForm((previous) => ({
      ...previous,
      [name]: value,
    }))
  }

  async function handleRegistration(event) {
    event.preventDefault()
    setLoading(true)
    setError('')
    setSuccess('')

    const payload = {
      full_name: form.full_name.trim(),
      ...(form.date_of_birth && {
        date_of_birth: form.date_of_birth,
      }),
      ...(form.gender && { gender: form.gender }),
      ...(form.occupation.trim() && {
        occupation: form.occupation.trim(),
      }),
      ...(form.contact_number.trim() && {
        contact_number: form.contact_number.trim(),
      }),
    }

    try {
      const result = await registerPatient(payload)

      setSuccess(
        `${result.message} Patient code: ${result.patient.patient_code}`
      )

      setForm({
        full_name: '',
        date_of_birth: '',
        gender: '',
        occupation: '',
        contact_number: '',
      })

      setShowRegistration(false)
      await loadPatients()
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function openPatient(patientId) {
    setLoading(true)
    setError('')
    setSuccess('')

    try {
      const result = await getPatient(patientId)
      setSelectedPatient(result.patient)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const filteredPatients = useMemo(() => {
    const term = search.trim().toLowerCase()

    if (!term) return patients

    return patients.filter((patient) =>
      [
        patient.full_name,
        patient.patient_code,
        patient.gender,
        patient.occupation,
      ]
        .filter(Boolean)
        .some((value) => value.toLowerCase().includes(term))
    )
  }, [patients, search])

  if (initializing) {
    return (
      <section className="panel patient-loading">
        <LoaderCircle className="spin" size={25} />
        <p>Verifying your session...</p>
      </section>
    )
  }

  if (!user) {
    return (
      <section className="panel patient-auth-panel">
        <div className="form-intro">
          <div className="form-icon">
            <ShieldCheck size={23} />
          </div>
          <div>
          <h3>  {authMode === 'login'
          ? 'Welcome back'
          : 'Create your NEURAVIA account'}
          </h3>

          <p>
            {authMode === 'login'
            ? 'Sign in to access your research workspace.'
            : 'Register as a patient or healthcare professional.'}
          </p>
          </div>
        </div>

        {error && (
          <div className="form-error patient-message">
            <AlertCircle size={17} />
            {error}
          </div>
        )}

        {success && (
          <div className="patient-success patient-message">
            <CheckCircle2 size={17} />
            {success}
          </div>
        )}

        {authMode === 'login' ? (
          <form onSubmit={handleLogin} className="patient-form">
          <div className="field-group">
            <label htmlFor="patient-login-email">Email address</label>
            <input
              id="patient-login-email"
              type="email"
              autoComplete="username"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              placeholder="Enter your registered email"
              required
            />
          </div>

          <div className="field-group">
            <label htmlFor="patient-login-password">Password</label>
            <input
              id="patient-login-password"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              placeholder="Enter your password"
              required
            />
          </div>

          <button
            type="submit"
            className="primary-button submit-button"
            disabled={loading}
          >
            {loading ? 'Signing in...' : 'Sign in securely'}
          </button>

          <button
            type="button"
            className="patient-secondary-button"
            onClick={() => {
              setAuthMode('signup')
              setError('')
              setSuccess('')
            }}
          >
            <UserPlus size={16} />
            Create an account
          </button>
        </form>
        ) : (
          <form onSubmit={handleSignup} className="patient-form">
            <div className="field-group">
              <label htmlFor="signup-full-name">Full name</label>
              <input
                id="signup-full-name"
                name="full_name"
                type="text"
                autoComplete="name"
                value={signupForm.full_name}
                onChange={updateSignupField}
                placeholder="Enter your full name"
                maxLength={150}
                required
              />
            </div>

            <div className="field-group">
              <label htmlFor="signup-email">Email address</label>
              <input
                id="signup-email"
                name="email"
                type="email"
                autoComplete="email"
                value={signupForm.email}
                onChange={updateSignupField}
                placeholder="Enter your email"
                required
              />
            </div>

            <div className="field-group">
              <label htmlFor="signup-password">Password</label>
              <input
                id="signup-password"
                name="password"
                type="password"
                autoComplete="new-password"
                value={signupForm.password}
                onChange={updateSignupField}
                placeholder="At least 12 characters"
                minLength={12}
                required
              />
              <small>Use at least 12 characters.</small>
            </div>

            <div className="field-group">
              <label htmlFor="signup-role">Account type</label>
              <select
                id="signup-role"
                name="requested_role"
                value={signupForm.requested_role}
                onChange={updateSignupField}
              >
                <option value="patient">Patient</option>
                <option value="doctor">Doctor</option>
              </select>
            </div>

            <button
              type="submit"
              className="primary-button submit-button"
              disabled={loading}
            >
              {loading ? 'Creating account...' : 'Create account'}
            </button>

            <button
              type="button"
              className="patient-secondary-button"
              onClick={() => {
                setAuthMode('login')
                setError('')
                setSuccess('')
              }}
            >
              Already have an account? Sign in
            </button>

            <div className="form-disclaimer">
              <ShieldCheck size={15} />
              Patient and doctor accounts are activated immediately after registration.
            </div>
          </form>
        )}

        {authMode === 'login' && (
          <div className="form-disclaimer">
            <ShieldCheck size={15} />
            Sign in with an active authorized account.
          </div>
        )}
      </section>
    )
  }

  return (
    <div className="patient-management">
      <section className="panel patient-toolbar">
        <div className="patient-user-info">
          <div className="form-icon">
            <ShieldCheck size={22} />
          </div>
          <div>
            <h3>{user.full_name}</h3>
            <p>
              {user.role === 'admin' ? 'Administrator' : 'Doctor'}
              {' · '}
              {user.email}
            </p>
          </div>
        </div>

        <button
          type="button"
          className="patient-secondary-button"
          onClick={handleLogout}
        >
          <LogOut size={16} />
          Logout
        </button>
      </section>

      {error && (
        <div className="form-error patient-message">
          <AlertCircle size={17} />
          {error}
        </div>
      )}

      {success && (
        <div className="patient-success patient-message">
          <CheckCircle2 size={17} />
          {success}
        </div>
      )}

      {selectedPatient ? (
        <section className="panel patient-profile">
          <button
            className="patient-back-button"
            type="button"
            onClick={() => setSelectedPatient(null)}
          >
            <ArrowLeft size={16} />
            Back to directory
          </button>

          <div className="patient-profile-heading">
            <div className="patient-profile-avatar">
              {selectedPatient.full_name.charAt(0).toUpperCase()}
            </div>
            <div>
              <h3>{selectedPatient.full_name}</h3>
              <p>{selectedPatient.patient_code}</p>
            </div>
          </div>

          <div className="patient-details-grid">
            <div>
              <span>Patient ID</span>
              <strong>{selectedPatient.id}</strong>
            </div>
            <div>
              <span>Date of birth</span>
              <strong>
                {selectedPatient.date_of_birth || 'Not provided'}
              </strong>
            </div>
            <div>
              <span>Age at registration</span>
              <strong>
                {selectedPatient.age_at_registration ?? 'Not provided'}
              </strong>
            </div>
            <div>
              <span>Gender</span>
              <strong>{selectedPatient.gender || 'Not provided'}</strong>
            </div>
            <div>
              <span>Occupation</span>
              <strong>{selectedPatient.occupation || 'Not provided'}</strong>
            </div>
            <div>
              <span>Contact number</span>
              <strong>
                {selectedPatient.contact_number || 'Not provided'}
              </strong>
            </div>
            <div>
              <span>Assigned doctor ID</span>
              <strong>
                {selectedPatient.assigned_doctor_id ?? 'Unassigned'}
              </strong>
            </div>
            <div>
              <span>Registration date</span>
              <strong>
                {selectedPatient.created_at
                  ? new Date(selectedPatient.created_at).toLocaleDateString()
                  : 'Not available'}
              </strong>
            </div>
          </div>

          <div className="patient-neurocon-workspace">
            <NeuroConClassifier patientId={selectedPatient.id} />
          </div>
        </section>
      ) : showRegistration ? (
        <section className="panel patient-registration">
          <button
            type="button"
            className="patient-back-button"
            onClick={() => setShowRegistration(false)}
          >
            <ArrowLeft size={16} />
            Back to directory
          </button>

          <div className="form-intro">
            <div className="form-icon">
              <UserPlus size={22} />
            </div>
            <div>
              <h3>Register a patient</h3>
              <p>Create a new patient record in NEURAVIA.</p>
            </div>
          </div>

          <form onSubmit={handleRegistration}>
            <div className="patient-form-grid">
              <div className="field-group">
                <label htmlFor="patient-name">
                  Full name <span className="required">*</span>
                </label>
                <input
                  id="patient-name"
                  name="full_name"
                  value={form.full_name}
                  onChange={updateField}
                  minLength={2}
                  maxLength={150}
                  placeholder="Patient's full name"
                  required
                />
              </div>

              <div className="field-group">
                <label htmlFor="patient-dob">Date of birth</label>
                <input
                  id="patient-dob"
                  type="date"
                  name="date_of_birth"
                  value={form.date_of_birth}
                  max={new Date().toISOString().split('T')[0]}
                  onChange={updateField}
                />
                <span className="input-footnote">
                  Patients must be at least 18 years old.
                </span>
              </div>

              <div className="field-group">
                <label htmlFor="patient-gender">Gender</label>
                <select
                  id="patient-gender"
                  name="gender"
                  value={form.gender}
                  onChange={updateField}
                >
                  <option value="">Select gender</option>
                  <option value="male">Male</option>
                  <option value="female">Female</option>
                  <option value="other">Other</option>
                  <option value="prefer_not_to_say">
                    Prefer not to say
                  </option>
                </select>
              </div>

              <div className="field-group">
                <label htmlFor="patient-occupation">Occupation</label>
                <input
                  id="patient-occupation"
                  name="occupation"
                  value={form.occupation}
                  onChange={updateField}
                  maxLength={150}
                  placeholder="Occupation"
                />
              </div>

              <div className="field-group">
                <label htmlFor="patient-contact">Contact number</label>
                <input
                  id="patient-contact"
                  type="tel"
                  name="contact_number"
                  value={form.contact_number}
                  onChange={updateField}
                  maxLength={30}
                  placeholder="Contact number"
                />
              </div>
            </div>

            <button
              type="submit"
              className="primary-button submit-button"
              disabled={loading}
            >
              {loading ? 'Registering...' : 'Register patient'}
            </button>
          </form>

          <div className="form-disclaimer">
            <ShieldCheck size={15} />
            Patient information is stored in the protected backend database.
          </div>
        </section>
      ) : (
        <>
          <div className="patient-stats-grid">
            <div className="panel patient-stat-card">
              <Users size={21} />
              <span>Total accessible patients</span>
              <strong>{patients.length}</strong>
            </div>

            <div className="panel patient-stat-card">
              <ClipboardPlus size={21} />
              <span>Account role</span>
              <strong>{user.role === 'admin' ? 'Admin' : 'Doctor'}</strong>
            </div>
          </div>

          <section className="panel patient-directory">
            <div className="patient-directory-heading">
              <div>
                <h3>Patient directory</h3>
                <p>Search and access registered patient records.</p>
              </div>

              <div className="patient-directory-actions">
                <button
                  type="button"
                  className="patient-secondary-button"
                  onClick={loadPatients}
                  disabled={loading}
                  aria-label="Refresh patients"
                >
                  <RefreshCw size={16} />
                  Refresh
                </button>

                <button
                  type="button"
                  className="primary-button patient-add-button"
                  onClick={() => {
                    setError('')
                    setSuccess('')
                    setShowRegistration(true)
                  }}
                >
                  <UserPlus size={16} />
                  Add patient
                </button>
              </div>
            </div>

            <div className="patient-search">
              <Search size={17} />
              <input
                aria-label="Search patients"
                placeholder="Search by name, patient code, gender or occupation..."
                value={search}
                onChange={(event) => setSearch(event.target.value)}
              />
            </div>

            {loading && (
              <div className="patient-loading">
                <LoaderCircle className="spin" size={22} />
                Loading patient records...
              </div>
            )}

            {!loading && filteredPatients.length === 0 && (
              <div className="patient-empty">
                <Users size={27} />
                <h3>No patients found</h3>
                <p>
                  {search
                    ? 'Try a different search term.'
                    : 'Register your first patient to get started.'}
                </p>
              </div>
            )}

            {!loading && filteredPatients.length > 0 && (
              <div className="patient-table-wrap">
                <table className="patient-table">
                  <thead>
                    <tr>
                      <th>Patient</th>
                      <th>Patient code</th>
                      <th>Age</th>
                      <th>Gender</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredPatients.map((patient) => (
                      <tr key={patient.id}>
                        <td>{patient.full_name}</td>
                        <td>{patient.patient_code}</td>
                        <td>
                          {patient.age_at_registration ?? '—'}
                        </td>
                        <td>{patient.gender || '—'}</td>
                        <td>
                          <button
                            type="button"
                            className="patient-view-button"
                            onClick={() => openPatient(patient.id)}
                          >
                            <Eye size={15} />
                            View
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <p className="patient-directory-footer">
              Showing {filteredPatients.length} of {patients.length} accessible records.
            </p>
          </section>
        </>
      )}
    </div>
  )
}
