import { Play } from "lucide-react"
import { useRef } from "react"
import type { WakewordJobStatus } from "@/types/wakeword"

export const ACTIVE_WAKEWORD: WakewordJobStatus[] = ["queued", "preparing", "training"]

const LABELS: Record<WakewordJobStatus, [string, string]> = {
  queued: ["En cola", "bg-muted text-muted-foreground"],
  preparing: ["Preparando", "bg-blue-500/15 text-blue-300"],
  training: ["Entrenando", "bg-blue-500/15 text-blue-300"],
  completed: ["Terminado", "bg-emerald-500/15 text-emerald-300"],
  failed: ["Fallido", "bg-red-500/15 text-red-300"],
  cancelled: ["Cancelado", "bg-amber-500/15 text-amber-300"],
}

export function WakewordStatusBadge({ status }: { status: WakewordJobStatus }) {
  const [text, cls] = LABELS[status] ?? [status, "bg-muted"]
  return <span className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${cls}`}>{text}</span>
}

/** Idiomas: el español es el probado; el resto, experimental. */
export const LANGUAGES: { code: string; label: string }[] = [
  { code: "es", label: "Español" },
  { code: "en", label: "Inglés" },
  { code: "ca", label: "Catalán" },
  { code: "gl", label: "Gallego" },
  { code: "eu", label: "Euskera" },
  { code: "pt", label: "Portugués" },
  { code: "fr", label: "Francés" },
  { code: "it", label: "Italiano" },
  { code: "de", label: "Alemán" },
]

export function languageLabel(code: string): string {
  return LANGUAGES.find((l) => l.code === code)?.label ?? code
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null) return "—"
  const units = ["B", "KB", "MB", "GB", "TB"]
  let v = bytes
  let i = 0
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i++
  }
  return `${v.toLocaleString(undefined, { maximumFractionDigits: v < 10 ? 1 : 0 })} ${units[i]}`
}

export function pct(v: number | null | undefined, digits = 0): string {
  return v == null ? "—" : `${(v * 100).toLocaleString(undefined, { maximumFractionDigits: digits })} %`
}

export function LicenseBadge({ license, nonCommercial }: { license: string | null; nonCommercial?: boolean }) {
  if (!license) return null
  return (
    <span
      className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${nonCommercial ? "bg-amber-500/15 text-amber-300" : "bg-muted text-muted-foreground"}`}
      title={nonCommercial ? "Uso no comercial: el modelo resultante hereda esa restricción" : undefined}
    >
      {license}
    </span>
  )
}

/** Botón compacto que reproduce un clip. */
export function PlayButton({ src, label }: { src: string; label: string }) {
  const ref = useRef<HTMLAudioElement | null>(null)
  return (
    <button
      type="button"
      onClick={() => {
        if (!ref.current) ref.current = new Audio(src)
        ref.current.currentTime = 0
        void ref.current.play().catch(() => undefined)
      }}
      className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted"
      title={`Escuchar ${label}`}
    >
      <Play size={11} /> {label}
    </button>
  )
}
