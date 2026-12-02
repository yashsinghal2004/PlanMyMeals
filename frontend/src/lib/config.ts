export const BACKEND_URL = (process.env.BACKEND_URL ?? "http://localhost:8000").replace(/\/$/, "");
export const SESSION_COOKIE = "pmm_session";
export const SESSION_MAX_AGE_S = 60 * 60 * 12; // matches the backend's 12 h JWT lifetime
