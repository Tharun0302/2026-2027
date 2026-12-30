import { useState, useEffect } from "react";
export type Reading = {
  id: number;
  created: string;
  quality: string;
  identifiable?: boolean;
  bpm: number | null;
  note: string;
  retained: boolean;
  reason: string;
  model: string;
  duration: number;
  step: number;
  raw: number[];
  filtered: number[];
  envelope: number[];
  events: { kind: string; t: number; amplitude?: number }[];
  trace_times?: Record<string, number[]>;
  sample_rate?: number;
  sample_count?: number;
  peak?: number;
  rms?: number;
  clipped?: number;
  hum_removed_hz?: number[];
  listening_wav?: string | null;
  band_fraction?: number;
  cycles?: number;
  median_interval?: number;
  matched_seconds?: number;
  windows_used?: number;
  windows_total?: number;
  audio_sha256?: string;
  detector?: string;
  verified?: boolean;
  reference?: string;
  sqi?: number;
};
export let csrf = "";
export const setToken = (token: string) => {
  csrf = token;
};
export const root = "/api/v1";
export async function api(path: string, options: RequestInit = {}) {
  let r: Response;
  try {
    r = await fetch(root + path, {
      ...options,
      headers: { "X-CardioSense": "1", "X-CSRF": csrf, ...options.headers },
    });
  } catch {
    throw Error(
      "Cannot reach CardioSense. Check the connection and try again.",
    );
  }
  const body = await r.json().catch(() => ({}));
  if (!r.ok)
    throw Error(
      typeof body.detail === "string"
        ? body.detail
        : Array.isArray(body.detail)
          ? body.detail[0].msg
          : "Request failed. Try again.",
    );
  return body;
}
export function post(path: string, body: object = {}) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}
export function useLoad<T>(path: string) {
  const [state, set] = useState<{ path: string; data?: T; error?: string }>({
    path: "",
  });
  useEffect(() => {
    let active = true;
    if (path)
      api(path).then(
        (data) => {
          if (active) set({ path, data });
        },
        (e) => {
          if (active) set({ path, error: e.message });
        },
      );
    return () => {
      active = false;
    };
  }, [path]);
  return state.path === path ? state : { data: undefined, error: undefined };
}
export const stamp = (s: string) =>
  new Date(s).toLocaleString(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
export const bpm = (v: number | null) =>
  v == null ? "Unavailable" : v + " BPM";
export const offset = -new Date().getTimezoneOffset();
export function day(d: Date) {
  return new Date(d.getTime() - d.getTimezoneOffset() * 60000)
    .toISOString()
    .slice(0, 10);
}
export function ago(n: number) {
  const d = new Date();
  d.setDate(d.getDate() - n);
  return day(d);
}
export function average(rs: Reading[]) {
  const usable = rs.filter((r) => r.bpm != null);
  return {
    count: usable.length,
    mean: usable.length
      ? Number(
          (usable.reduce((a, r) => a + r.bpm!, 0) / usable.length).toFixed(1),
        )
      : null,
  };
}
