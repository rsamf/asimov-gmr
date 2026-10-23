import type { ClipsResponse } from "@/types"

export async function fetchClips(): Promise<ClipsResponse> {
  const r = await fetch("/api/clips")
  if (!r.ok) throw new Error(`GET /api/clips failed (${r.status})`)
  return r.json()
}

/** Clip video paths contain spaces/commas — encode per path segment. */
export const encodeVideoPath = (name: string) =>
  name.split("/").map(encodeURIComponent).join("/")

export const videoUrl = (video: string) => `/video/${encodeVideoPath(video)}`
