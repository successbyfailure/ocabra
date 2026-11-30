import type { GPUState, PlacementBudget } from "@/types"

/** What the install dialog can say before the file exists: a rough check from
 * the download size. The real plan (context per rung, MoE experts in RAM) is
 * computed by the server after the download, from llama.cpp's projection. */
export type PlacementVerdict =
  | "unknown"
  | "fits_one"
  | "split"
  | "needs_cpu"
  | "cpu_only"
  | "too_big"
  | "nothing"

export interface PlacementAssessment {
  verdict: PlacementVerdict
  message: string
  /** False only when no device is chosen. The rest is a size-based guess
   *  (the real plan comes from llama.cpp after the download), so it warns
   *  and lets the download start: it blocked a 2.4 GB model on a 6 GB card. */
  canInstall: boolean
  /** The guess says it may not fit (shown as a warning, not a block). */
  warning?: boolean
}

type GpuLike = Pick<GPUState, "index" | "name" | "totalVramMb">

// Weights plus the smallest useful context and CUDA buffers.
const OVERHEAD_FACTOR = 1.08
const MIN_CONTEXT_MB = 1024
// RAM the system and the api keep for themselves when weights spill to RAM.
const RAM_MARGIN_MB = 2048

export function neededMb(sizeGb: number): number {
  return sizeGb * 1024 * OVERHEAD_FACTOR + MIN_CONTEXT_MB
}

/** VRAM one new model can use on a GPU: the server's budget (free if every
 * oCabra model left, minus buffers and memory oCabra does not own, such as a
 * desktop) when known, else the card's total. */
export function gpuCapacityMb(gpu: GpuLike, budget?: PlacementBudget | null): number {
  const fromServer = budget?.gpus.find((g) => g.index === gpu.index)
  return fromServer ? fromServer.budgetMb : gpu.totalVramMb
}

/** RAM available for offloaded weights, or null when the server did not say. */
export function ramCapacityMb(budget?: PlacementBudget | null): number | null {
  if (!budget || !(budget.ramAvailableMb > 0)) return null
  return Math.max(0, budget.ramAvailableMb - RAM_MARGIN_MB)
}

const gb = (mb: number) => (mb / 1024).toFixed(mb < 10240 ? 1 : 0)

export function assessPlacement(
  sizeGb: number | null | undefined,
  gpus: GpuLike[],
  selected: number[],
  cpu: boolean,
  budget?: PlacementBudget | null,
): PlacementAssessment {
  const chosen = gpus.filter((g) => selected.includes(g.index))
  const ram = ramCapacityMb(budget)
  if (chosen.length === 0 && !cpu) {
    return { verdict: "nothing", message: "Elige al menos una GPU o la CPU.", canInstall: false }
  }
  if (chosen.length === 0) {
    if (sizeGb && ram !== null && neededMb(sizeGb) > ram) {
      return {
        verdict: "too_big",
        message: `Según la estimación no cabe en la RAM libre (${gb(ram)} GB): puede que no cargue. Mejor una variante más pequeña.`,
        canInstall: true,
        warning: true,
      }
    }
    return {
      verdict: "cpu_only",
      message: "Solo CPU: funcionará, pero mucho más lento que en GPU.",
      canInstall: true,
    }
  }
  if (!sizeGb) {
    return {
      verdict: "unknown",
      message: "Tras la descarga se calculan los peldaños con lo que de verdad ocupa.",
      canInstall: true,
    }
  }
  const needMb = neededMb(sizeGb)
  const capacity = (g: GpuLike) => gpuCapacityMb(g, budget)
  const biggest = chosen.reduce((a, b) => (capacity(b) > capacity(a) ? b : a))
  const sum = chosen.reduce((acc, g) => acc + capacity(g), 0)
  if (needMb <= capacity(biggest)) {
    return {
      verdict: "fits_one",
      message:
        chosen.length > 1
          ? `Cabe en la ${biggest.name}: un peldaño ahí con todo el contexto que quepa y otro en las ${chosen.length} GPU para más contexto.`
          : `Cabe en la ${biggest.name}: un peldaño con todo el contexto que quepa.`,
      canInstall: true,
    }
  }
  if (needMb <= sum) {
    return {
      verdict: "split",
      message: `No cabe en una sola GPU: se repartirá entre las ${chosen.length} elegidas.`,
      canInstall: true,
    }
  }
  if (ram !== null && needMb > sum + ram) {
    return {
      verdict: "too_big",
      message: `Según la estimación no cabe ni usando la RAM (~${gb(needMb)} GB para ${gb(sum)} GB de VRAM + ${gb(ram)} GB de RAM libres): puede que no cargue. Mejor una variante más pequeña.`,
      canInstall: true,
      warning: true,
    }
  }
  if (!cpu) {
    return {
      verdict: "needs_cpu",
      message:
        "Según la estimación puede que no quepa en la GPU (o solo con poco contexto). Tras la descarga se calcula con lo que ocupa de verdad; marca la CPU si quieres que pueda usar RAM.",
      canInstall: true,
      warning: true,
    }
  }
  return {
    verdict: "needs_cpu",
    message:
      "Parte irá a RAM (más lento): en los MoE solo los expertos que haga falta, en los densos las capas que no quepan.",
    canInstall: true,
  }
}

/** Where a variant of this size would run on this machine, with every GPU. */
export type VariantFit = "gpu" | "split" | "ram" | "too_big" | "unknown"

export function variantFit(
  sizeGb: number | null | undefined,
  gpus: GpuLike[],
  budget?: PlacementBudget | null,
): VariantFit {
  if (!sizeGb) return "unknown"
  const need = neededMb(sizeGb)
  if (gpus.length === 0) {
    // CPU-only server: everything runs in RAM.
    const ram = ramCapacityMb(budget)
    if (ram === null) return "unknown"
    return need <= ram ? "ram" : "too_big"
  }
  const caps = gpus.map((g) => gpuCapacityMb(g, budget))
  if (need <= Math.max(...caps)) return "gpu"
  const sum = caps.reduce((a, b) => a + b, 0)
  if (need <= sum) return "split"
  const ram = ramCapacityMb(budget)
  if (ram !== null && need > sum + ram) return "too_big"
  return "ram"
}

export const VARIANT_FIT_LABEL: Record<VariantFit, string> = {
  gpu: "cabe en GPU",
  split: "repartido entre GPU",
  ram: "necesita RAM",
  too_big: "no cabe",
  unknown: "",
}

// Full-precision GGUFs: twice the size of Q8 for no practical gain in serving.
const FULL_PRECISION = /(^|[^a-z0-9])(f16|bf16|f32|fp16|fp32)([^a-z0-9]|$)/i
// Room left for a useful context (~32k on a mid-size model) when choosing a
// quant: the largest file that merely fits would leave almost none.
const CONTEXT_HEADROOM_MB = 2048

export interface VariantCandidate {
  id: string
  sizeGb?: number | null
  quantization?: string | null
  isDefault?: boolean
  eligible?: boolean
}

/** Variant to preselect for this hardware: the largest (non full-precision)
 * one that fits the biggest GPU with room for context; else the server's
 * default if it runs with RAM; else the largest that runs with RAM; else the
 * server's default. Null when there is nothing to judge with. */
export function pickBestVariant(
  variants: VariantCandidate[],
  gpus: GpuLike[],
  budget?: PlacementBudget | null,
): string | null {
  const known = variants.filter((v) => v.eligible !== false && v.sizeGb && v.sizeGb > 0)
  if (known.length === 0) return null
  const fallback = variants.find((v) => v.isDefault)?.id ?? null
  if (gpus.length === 0) {
    // CPU only: the default if it fits in RAM (smaller is faster on a CPU),
    // else the largest that does.
    const ram = ramCapacityMb(budget)
    if (ram === null) return null
    const fitsRam = (v: VariantCandidate) => neededMb(v.sizeGb ?? 0) <= ram
    const def = known.find((v) => v.id === fallback)
    if (def && fitsRam(def)) return def.id
    return [...known].sort((a, b) => (b.sizeGb ?? 0) - (a.sizeGb ?? 0)).find(fitsRam)?.id ?? fallback
  }
  const quantised = known.filter((v) => !FULL_PRECISION.test(`${v.quantization ?? ""} ${v.id}`))
  const pool = quantised.length > 0 ? quantised : known
  const biggestGpu = Math.max(...gpus.map((g) => gpuCapacityMb(g, budget)))
  const bySizeDesc = [...pool].sort((a, b) => (b.sizeGb ?? 0) - (a.sizeGb ?? 0))
  const onGpu = bySizeDesc.find((v) => neededMb(v.sizeGb ?? 0) + CONTEXT_HEADROOM_MB <= biggestGpu)
  if (onGpu) return onGpu.id
  const runs = (v: VariantCandidate) => {
    const fit = variantFit(v.sizeGb, gpus, budget)
    return fit !== "too_big" && fit !== "unknown"
  }
  const def = pool.find((v) => v.id === fallback)
  if (def && runs(def)) return def.id
  return bySizeDesc.find(runs)?.id ?? fallback
}

interface Props {
  gpus: GpuLike[]
  budget?: PlacementBudget | null
  selected: number[]
  cpu: boolean
  onChange: (next: { selected: number[]; cpu: boolean }) => void
  assessment: PlacementAssessment
}

export function DevicePlacementPicker({ gpus, budget, selected, cpu, onChange, assessment }: Props) {
  const toggle = (index: number, on: boolean) =>
    onChange({
      selected: on ? [...selected, index].sort((a, b) => a - b) : selected.filter((g) => g !== index),
      cpu,
    })
  const tone = !assessment.canInstall
    ? "text-destructive"
    : assessment.warning || assessment.verdict === "needs_cpu" || assessment.verdict === "cpu_only"
      ? "text-amber-500"
      : "text-muted-foreground"
  return (
    <fieldset className="block text-sm text-muted-foreground" data-testid="device-placement">
      <legend className="mb-1">Dónde correrá</legend>
      <div className="flex flex-wrap gap-2">
        {gpus.map((g) => (
          <label
            key={g.index}
            className="flex items-center gap-1.5 rounded-md border border-border px-2 py-1 text-xs text-foreground"
          >
            <input
              type="checkbox"
              checked={selected.includes(g.index)}
              onChange={(e) => toggle(g.index, e.target.checked)}
            />
            #{g.index} {g.name.replace(/^NVIDIA (GeForce )?/, "")} · {(g.totalVramMb / 1024).toFixed(0)} GB
            {budget?.gpus.some((b) => b.index === g.index) && (
              <span className="text-muted-foreground">({gb(gpuCapacityMb(g, budget))} GB libres)</span>
            )}
          </label>
        ))}
        <label className="flex items-center gap-1.5 rounded-md border border-border px-2 py-1 text-xs text-foreground">
          <input
            type="checkbox"
            checked={cpu}
            onChange={(e) => onChange({ selected, cpu: e.target.checked })}
          />
          CPU (RAM)
          {ramCapacityMb(budget) !== null && (
            <span className="text-muted-foreground">({gb(ramCapacityMb(budget) ?? 0)} GB libres)</span>
          )}
        </label>
      </div>
      <span className={`mt-1 block text-xs ${tone}`} data-testid="device-placement-verdict">
        {assessment.message}
      </span>
    </fieldset>
  )
}
