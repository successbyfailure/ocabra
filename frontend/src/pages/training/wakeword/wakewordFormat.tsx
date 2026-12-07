import { Play } from "lucide-react"
import { useRef } from "react"
import type { WakewordJobStatus } from "@/types/wakeword"
import { StatusBadge } from "../common/StatusBadge"

export const ACTIVE_WAKEWORD: WakewordJobStatus[] = ["queued", "preparing", "training"]

/** Alias del badge común (mismo lenguaje que los LoRA). */
export function WakewordStatusBadge({ status, waiting }: { status: WakewordJobStatus; waiting?: boolean }) {
  return <StatusBadge status={status} waiting={waiting} />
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

export { formatBytes, pct } from "../common/format"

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
