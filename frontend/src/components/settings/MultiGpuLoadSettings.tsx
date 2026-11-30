import { useEffect, useState } from "react"
import { toast } from "sonner"
import type { GPUState, ServerConfig } from "@/types"

interface Props {
  gpus: GPUState[]
  config: ServerConfig
  onSave: (patch: Partial<ServerConfig>) => Promise<void>
}

/**
 * How llama.cpp models split across several GPUs start: the MB each GPU
 * keeps free for what lives there (whisper, an embedding model…) and how long
 * after growing a model goes back to that starting context. Was only an env
 * variable (LLAMA_CPP_MULTI_GPU_RESERVE_MB) with the hub's value baked in.
 */
export function MultiGpuLoadSettings({ gpus, config, onSave }: Props) {
  const [reserve, setReserve] = useState<Record<string, number>>(config.llamaCppMultiGpuReserveMb ?? {})
  const [returnS, setReturnS] = useState(config.llamaCppReturnToInitialSeconds ?? 120)

  useEffect(() => {
    setReserve(config.llamaCppMultiGpuReserveMb ?? {})
    setReturnS(config.llamaCppReturnToInitialSeconds ?? 120)
  }, [config.llamaCppMultiGpuReserveMb, config.llamaCppReturnToInitialSeconds])

  if (gpus.length < 2) return null

  const save = async () => {
    const cleaned = Object.fromEntries(
      Object.entries(reserve).filter(([, mb]) => Number.isFinite(mb) && mb > 0),
    )
    try {
      await onSave({ llamaCppMultiGpuReserveMb: cleaned, llamaCppReturnToInitialSeconds: returnS })
      toast.success("Carga multi-GPU guardada")
    } catch {
      // page-level toast is shown in Settings
    }
  }

  return (
    <section className="space-y-3 rounded-lg border border-border bg-card p-4" data-testid="multi-gpu-load">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-muted-foreground">Carga multi-GPU</h2>
      <p className="text-xs text-muted-foreground">
        Un modelo de llama.cpp repartido entre varias GPUs arranca con el contexto que deja libres estos MB en cada
        una, para lo que vive ahí fijo (whisper, un modelo de embeddings…), y crece hasta su máximo solo cuando una
        petición lo necesita. 0 = sin reserva. Cada preset puede tener la suya en su política de runtime.
      </p>
      <div className="grid gap-2 md:grid-cols-2">
        {gpus.map((gpu) => (
          <label key={gpu.index} className="text-sm text-muted-foreground">
            Reserva en GPU {gpu.index} · {gpu.name.replace(/^NVIDIA (GeForce )?/, "")} (MB)
            <input
              type="number"
              min={0}
              step={100}
              aria-label={`Reserva GPU ${gpu.index}`}
              value={reserve[String(gpu.index)] ?? 0}
              onChange={(event) => setReserve({ ...reserve, [String(gpu.index)]: Number(event.target.value) })}
              className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
            />
          </label>
        ))}
        <label className="text-sm text-muted-foreground">
          Volver al contexto inicial tras (s sin uso)
          <input
            type="number"
            min={0}
            aria-label="Volver al contexto inicial"
            value={returnS}
            onChange={(event) => setReturnS(Number(event.target.value))}
            className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
          />
        </label>
      </div>
      <button
        type="button"
        onClick={() => void save()}
        className="rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground"
      >
        Guardar carga multi-GPU
      </button>
    </section>
  )
}
