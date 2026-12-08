
const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || ''
).replace(/\/+$/, '');

// ==========================================
// AUTHENTICATION TOKEN MANAGEMENT
// ==========================================

const TOKEN_KEY = 'neuravia_access_token';

function getAccessToken() {
  try {
    return sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

function saveAccessToken(token) {
  try {
    sessionStorage.setItem(TOKEN_KEY, token);
  } catch {
    throw new Error('Unable to save your login session.');
  }
}

export function logout() {
  try {
    sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    // Session storage may be unavailable.
  }
}

// ==========================================
// BASE API CLIENT
// ==========================================

export async function apiFetch(path, options = {}) {
  const normalizedPath = path.startsWith('/')
    ? path
    : `/${path}`;

  const apiPath = API_BASE_URL
    ? normalizedPath.replace(/^\/api(?=\/|$)/, '')
    : normalizedPath;

  const headers = new Headers(options.headers || {});
  const token = getAccessToken();

  if (token) {
    headers.set('Authorization', `Bearer ${token}`);
  }

  return fetch(`${API_BASE_URL}${apiPath}`, {
    ...options,
    headers,
  });
}

async function parseAPIResponse(response, fallbackMessage) {
  const result = await response.json().catch(() => ({}));

  if (!response.ok) {
    const message =
      typeof result.detail === 'string'
        ? result.detail
        : result.detail?.message || fallbackMessage;

    throw new Error(message);
  }

  return result;
}

// ==========================================
// AUTHENTICATION API
// ==========================================

export async function login(email, password) {
  const response = await apiFetch('/api/auth/login', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ email, password }),
  });

  const result = await parseAPIResponse(
    response,
    'Login failed. Please check your credentials.'
  );

  if (!result.access_token) {
    throw new Error('The server did not return an access token.');
  }

  saveAccessToken(result.access_token);

  return result.user;
}

export async function registerAccount(accountData) {
  const response = await apiFetch('/api/auth/register', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(accountData),
  });

  const result = await parseAPIResponse(
    response,
    'Account registration failed.'
  );

  if (!result.access_token || !result.user) {
    throw new Error('Registration succeeded, but the server did not return a login session.');
  }

  saveAccessToken(result.access_token);

  return result;
}

export async function getCurrentUser() {
  if (!getAccessToken()) {
    return null;
  }

  try {
    const response = await apiFetch('/api/auth/me');

    if (response.status === 401 || response.status === 403) {
      logout();
      return null;
    }

    return await parseAPIResponse(
      response,
      'Unable to verify your account.'
    );
  } catch (error) {
    if (error.message.includes('Authentication')) {
      logout();
      return null;
    }

    throw error;
  }
}

// ==========================================
// PATIENT MANAGEMENT API
// ==========================================

export async function getPatients() {
  const response = await apiFetch('/api/patients');

  return parseAPIResponse(
    response,
    'Unable to retrieve patients.'
  );
}

export async function registerPatient(patientData) {
  const response = await apiFetch('/api/patients', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(patientData),
  });

  return parseAPIResponse(
    response,
    'Patient registration failed.'
  );
}

export async function getPatient(patientId) {
  const response = await apiFetch(
    `/api/patients/${encodeURIComponent(patientId)}`
  );

  return parseAPIResponse(
    response,
    'Unable to retrieve patient details.'
  );
}

// ==========================================
// NEUROCON API
// ==========================================

export async function getNeuroConModelInfo() {
  const response = await apiFetch('/neurocon/model-info');

  if (!response.ok) {
    throw new Error('Unable to load NeuroCon model information.');
  }

  return response.json();
}

export async function predictNeuroCon(payload) {
  const response = await apiFetch('/neurocon/predict', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });

  const result = await response.json();

  if (!response.ok) {
    throw new Error(
      result.detail?.message ||
      result.detail ||
      'NeuroCon prediction failed.'
    );
  }

  return result;
}

export async function getPatientNeuroConPredictions(patientId) {
  if (!patientId) {
    throw new Error('A patient ID is required to retrieve prediction history.');
  }

  const response = await apiFetch(
    `/neurocon/patients/${encodeURIComponent(patientId)}/predictions`
  );

  const result = await response.json();

  if (!response.ok) {
    const detail = result.detail;
    throw new Error(
      typeof detail === 'string'
        ? detail
        : detail?.message || 'Unable to retrieve patient prediction history.'
    );
  }

  return result;
}

// ==========================================
// MRI UPLOAD AND PROCESSING API
// ==========================================

async function parseMRIResponse(response, fallbackMessage) {
  const result = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(
      typeof result.detail === 'string'
        ? result.detail
        : fallbackMessage
    );
  }

  return result;
}

export async function uploadMRI(file, patientId) {
  if (!file) {
    throw new Error('Please select an MRI file.');
  }

  if (!patientId) {
    throw new Error('Please select a patient.');
  }

  const formData = new FormData();
  formData.append('file', file);
  formData.append('patient_id', String(patientId));

  const response = await apiFetch('/mri/upload', {
    method: 'POST',
    body: formData,
  });

  return parseMRIResponse(response, 'MRI upload failed.');
}

export async function startMRIProcessing(scanId) {
  const response = await apiFetch(
    `/mri/process/${encodeURIComponent(scanId)}`,
    {
      method: 'POST',
    }
  );

  return parseMRIResponse(
    response,
    'Unable to start MRI processing.'
  );
}

export async function getMRIScanResults(scanId) {
  const response = await apiFetch(
    `/mri/scans/${encodeURIComponent(scanId)}`
  );

  return parseMRIResponse(
    response,
    'Unable to retrieve MRI processing results.'
  );
}
