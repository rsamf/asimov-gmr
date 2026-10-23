import { useEffect, useState } from "react"
import { fetchClips } from "@/lib/api"
import type { ClipsResponse } from "@/types"

// One payload per session (~2 MB, rebuilt server-side on every request).
let cache: ClipsResponse | null = null

export interface ClipsState {
  data: ClipsResponse | null
  loading: boolean
  error: string | null
}

export function useClipsData(): ClipsState {
  const [state, setState] = useState<ClipsState>(() => ({
    data: cache,
    loading: cache === null,
    error: null,
  }))

  useEffect(() => {
    if (cache) {
      setState({ data: cache, loading: false, error: null })
      return
    }
    let alive = true
    setState({ data: null, loading: true, error: null })
    fetchClips()
      .then((d) => {
        cache = d
        if (alive) setState({ data: d, loading: false, error: null })
      })
      .catch((e: unknown) => {
        if (alive) setState({ data: null, loading: false, error: String(e) })
      })
    return () => {
      alive = false
    }
  }, [])

  return state
}
