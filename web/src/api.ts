// Thin client for the step endpoints in api/index.py.

const PROVIDER_STORAGE = "eazapply.provider";
const keyStorage = (provider: string) => `eazapply.key.${provider}`;

export interface ProviderInfo {
  id: string;
  label: string;
  model: string;
  shared_key: boolean;
  key_url: string;
}

export function getProvider(): string | null {
  return localStorage.getItem(PROVIDER_STORAGE);
}

export function setProvider(provider: string): void {
  localStorage.setItem(PROVIDER_STORAGE, provider);
}

/** The visitor's own key for a provider; kept only in this browser. */
export function getKey(provider: string): string {
  return localStorage.getItem(keyStorage(provider)) ?? "";
}

export function setKey(provider: string, key: string): void {
  if (key.trim()) localStorage.setItem(keyStorage(provider), key.trim());
  else localStorage.removeItem(keyStorage(provider));
}

export async function fetchProviders(): Promise<{ default: string; providers: ProviderInfo[] }> {
  const response = await request("/api/providers", { method: "GET" });
  return response.json();
}

export class ApiError extends Error {
  constructor(
    public code: string,
    message: string,
    public status: number,
    public log?: string,
  ) {
    super(message);
  }
}

function headers(json: boolean): HeadersInit {
  const result: Record<string, string> = {};
  if (json) result["Content-Type"] = "application/json";
  const provider = getProvider();
  if (provider) {
    result["X-LLM-Provider"] = provider;
    const key = getKey(provider);
    if (key) result["X-LLM-Key"] = key;
  }
  return result;
}

async function request(path: string, init: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError("network", "Couldn't reach the server. Check your connection and retry.", 0);
  }
  if (response.ok) return response;

  let body: { error?: { code?: string; message?: string; log?: string } } = {};
  try {
    body = await response.json();
  } catch {
    // Platform errors (e.g. a function timeout) don't return our JSON shape.
  }
  const error = body.error;
  if (error?.code) throw new ApiError(error.code, error.message ?? "Request failed.", response.status, error.log);
  if (response.status === 413) throw new ApiError("too_large", "That upload is too large.", 413);
  if (response.status === 429) {
    // Vercel's firewall rate limit on the shared key answers without our JSON body.
    throw new ApiError("rate_limited", "The shared key's limit is used up for now. Add your own API key for unlimited runs.", 429);
  }
  if (response.status === 504) throw new ApiError("timeout", "That step took too long. Retry it.", 504);
  throw new ApiError("server", `The server returned an error (HTTP ${response.status}). Retry.`, response.status);
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await request(path, { method: "POST", headers: headers(true), body: JSON.stringify(body) });
  return response.json() as Promise<T>;
}

export interface SourcesResult {
  source_text: string;
  files: { name: string; chars: number }[];
}

export async function uploadSources(files: File[]): Promise<SourcesResult> {
  const form = new FormData();
  for (const file of files) form.append("files", file, file.name);
  const response = await request("/api/sources", { method: "POST", body: form });
  return response.json();
}

export const fetchJd = (url: string) => postJson<{ jd: string }>("/api/jd", { url });

export const draftResume = (body: { jd: string; source_text: string; resume_text: string; feedback: string[] }) =>
  postJson<{ resume_text: string }>("/api/draft", body);

export interface ScoreResult {
  score: number;
  feedback: string[];
  score_history: number[];
  next: "revise" | "finish";
  stop_reason: string | null;
}

export const scoreResume = (body: { jd: string; resume_text: string; score_history: number[] }) =>
  postJson<ScoreResult>("/api/score", body);

export const layoutLatex = (body: { jd: string; resume_text: string }) =>
  postJson<{ latex: string; filename: string }>("/api/latex", body);

export const repairLatex = (body: { latex: string; log: string }) =>
  postJson<{ latex: string }>("/api/repair", body);

export async function compilePdf(latex: string): Promise<Blob> {
  const response = await request("/api/compile", { method: "POST", headers: headers(true), body: JSON.stringify({ latex }) });
  return response.blob();
}
