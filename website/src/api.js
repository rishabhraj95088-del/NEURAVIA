
const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || ''
).replace(/\/+$/, '');

export async function apiFetch(path, options = {}) {
  const normalizedPath = path.startsWith('/')
    ? path
    : `/${path}`;

  const apiPath = API_BASE_URL
    ? normalizedPath.replace(/^\/api(?=\/|$)/, '')
    : normalizedPath;

  return fetch(`${API_BASE_URL}${apiPath}`, options);
}
