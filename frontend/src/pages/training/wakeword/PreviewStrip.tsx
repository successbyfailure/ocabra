import { useState } from "react"
import { Headphones, Loader2 } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { WakewordPreviewClip, WakewordPreviewRequest } from "@/types/wakeword"
import { PlayButton } from "./wakewordFormat"

/**
 * Botón «Escuchar» / «Generar y escuchar N»: pide clips al backend (una o
 * varias peticiones) y los deja listos para reproducir; el primero suena solo.
 */
export function PreviewStrip({
  label,
  requests,
  disabled,
}: {
  label: string
  requests: () => WakewordPreviewRequest[]
  disabled?: boolean
}) {
  const [busy, setBusy] = useState(false)
  const [clips, setClips] = useState<WakewordPreviewClip[]>([])

  const run = async () => {
    setBusy(true)
    try {
      const results = await Promise.allSettled(requests().map((r) => api.training.wakeword.preview(r)))
      const all = results.flatMap((r) => (r.status === "fulfilled" ? r.value : []))
      const ok = all.filter((c) => c.src && !c.error)
      const clipErrors = all.filter((c) => c.error)
      if (clipErrors.length) toast.warning(`${clipErrors.length} clip(s) sin generar: ${clipErrors[0].label}: ${clipErrors[0].error}`)
      const failed = results.filter((r): r is PromiseRejectedResult => r.status === "rejected")
      if (failed.length) {
        const reason = failed[0].reason
        toast.error(reason instanceof Error ? reason.message : "No se pudo generar la muestra")
      }
      setClips(ok)
      if (ok[0]) void new Audio(ok[0].src).play().catch(() => undefined)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <button
        type="button"
        disabled={busy || disabled}
        onClick={() => void run()}
        className="inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1 text-xs hover:bg-muted disabled:opacity-50"
      >
        {busy ? <Loader2 size={12} className="animate-spin" /> : <Headphones size={12} />} {label}
      </button>
      {clips.map((c, i) => (
        <PlayButton key={`${c.label}-${i}`} src={c.src} label={c.label} />
      ))}
    </div>
  )
}
