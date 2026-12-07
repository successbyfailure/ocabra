import { StyledSelect } from "@/components/common/StyledSelect"
import type { TrainingOptions } from "@/types"

export type GpuInfo = TrainingOptions["gpus"][number]

export function gpuLabel(g: GpuInfo): string {
  const free = Number.isFinite(g.freeVramMb) ? (g.freeVramMb / 1024).toFixed(1) : "?"
  return `GPU ${g.index} · ${g.name} · ${free} de ${(g.totalVramMb / 1024).toFixed(0)} GB libres`
}

/** Selector de GPU local mostrando la VRAM libre en este momento. */
export function GpuPicker({
  gpus,
  value,
  onChange,
  loading,
  id,
  needGib,
}: {
  gpus: GpuInfo[]
  value: number | null
  onChange: (index: number) => void
  loading?: boolean
  id?: string
  /** Memoria que necesita el trabajo: avisa si la GPU elegida no la tiene libre ahora. */
  needGib?: number | null
}) {
  const current = gpus.find((g) => g.index === value)
  const short = current && needGib != null && current.freeVramMb / 1024 < needGib
  return (
    <div id={id}>
      <StyledSelect
        value={value === null ? "" : String(value)}
        onValueChange={(v) => v !== "" && onChange(Number(v))}
        placeholder={loading ? "Cargando…" : "Sin GPU disponible"}
        className="w-full"
        options={gpus.map((g) => ({ value: String(g.index), label: gpuLabel(g) }))}
      />
      {short && (
        <p className="mt-1 text-xs text-amber-300">
          Ahora mismo tiene {(current.freeVramMb / 1024).toFixed(1)} GB libres y hacen falta ~{needGib.toFixed(1)} GB: esperará
          a que se libere o hará sitio, según la política elegida.
        </p>
      )}
    </div>
  )
}
