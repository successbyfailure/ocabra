import { useEffect, useMemo, useState } from "react"
import * as Dialog from "@radix-ui/react-dialog"
import { AlertTriangle, Cloud, Cpu, Loader2 } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { StyledSelect } from "@/components/common/StyledSelect"
import type { CloudGpuType, TrainingBaseModel, TrainingDataset, TrainingJob, TrainingOptions, TrainingParams } from "@/types"
import { Field, Hint, NumberField, inputCls, labelCls } from "./common/fields"
import { GpuPicker } from "./common/GpuPicker"
import {
  CLOUD_LABELS,
  durationText,
  estimateLoraDuration,
  formFromJob,
  formFromParams,
  paramsFromForm,
  type Cloud as CloudKind,
  type LoraForm,
} from "./loraLogic"

interface Props {
  open: boolean
  onOpenChange: (open: boolean) => void
  options: TrainingOptions | null
  datasets: TrainingDataset[]
  onCreated: (job: TrainingJob) => void
  /** Trabajo del que se parte («Duplicar con cambios»): el formulario se rellena con lo que usó. */
  initial?: TrainingJob | null
  /** Trabajos anteriores, para estimar la duración. */
  history?: TrainingJob[]
}

/** Coste máximo de un pod: precio por hora × tope de horas. */
export function podCostCap(gpu: CloudGpuType | undefined, cloud: "SECURE" | "COMMUNITY", hours: number): number | null {
  const price = cloud === "SECURE" ? gpu?.price_secure : gpu?.price_community
  return price ? price * hours : null
}

/** Memoria estimada y batch por GPU que cabría, o null si esa combinación no está medida. */
export function estimateMemory(
  base: TrainingBaseModel | undefined,
  opts: { fourBit: boolean; checkpointing: boolean; seq: number; effective: number; auto: boolean; batch: number },
  gpuGiB: number | null,
): { gib: number; batch: number; fits: boolean } | null {
  const m = base?.memory?.qlora_gc
  if (!m || !opts.fourBit || !opts.checkpointing) return null
  const at = (b: number) => m.fixed_gib + m.per_1k_tokens_gib * ((b * opts.seq) / 1000)
  if (!opts.auto) {
    const gib = at(opts.batch)
    return { gib, batch: opts.batch, fits: gpuGiB === null || gib <= gpuGiB * 0.9 }
  }
  const candidates = Array.from({ length: opts.effective }, (_, i) => opts.effective - i).filter((b) => opts.effective % b === 0)
  const best = candidates.find((b) => gpuGiB === null || at(b) <= gpuGiB * 0.9) ?? 1
  return { gib: at(best), batch: best, fits: gpuGiB === null || at(best) <= gpuGiB * 0.9 }
}

export function TrainingJobDialog({ open, onOpenChange, options, datasets, onCreated, initial, history = [] }: Props) {
  const ready = datasets.filter((d) => d.status === "ready")
  const bases = options?.baseModels ?? []
  const defaults = useMemo<TrainingParams>(() => options?.defaults ?? {}, [options])
  const [form, setForm] = useState<LoraForm>(() => formFromParams({}))
  const [gpuTypes, setGpuTypes] = useState<CloudGpuType[]>([])
  const [busy, setBusy] = useState(false)
  const set = (patch: Partial<LoraForm>) => setForm((f) => ({ ...f, ...patch }))

  // Al abrir: valores por defecto del servidor, o lo que usó el trabajo que se duplica.
  useEffect(() => {
    if (!open) return
    if (initial) {
      setForm(formFromJob(initial, defaults))
      return
    }
    const biggest = [...(options?.gpus ?? [])].sort((a, b) => b.totalVramMb - a.totalVramMb)[0]
    setForm(
      formFromParams(defaults, {
        datasetId: ready[0]?.id ?? "",
        served: bases[0]?.served_model_id ?? "",
        baseModel: bases[0]?.base_model ?? "",
        gpu: biggest?.index ?? null,
      }),
    )
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, options, initial])

  const base = bases.find((b) => b.served_model_id === form.served)
  const pickServed = (served: string) => {
    const b = bases.find((x) => x.served_model_id === served)
    set({ served, ...(b ? { baseModel: b.base_model, experts: b.lora?.experts !== false } : {}) })
  }

  useEffect(() => {
    if (!open || form.target !== "pod" || gpuTypes.length || !options?.pods.available) return
    api.federation.cloud
      .gpuTypes()
      .then((types) => {
        const usable = types
          .filter((t) => (t.memory_gb ?? 0) >= 24 && t.availability !== "NONE")
          .sort((a, b) => (a.price_secure ?? 99) - (b.price_secure ?? 99))
        setGpuTypes(usable)
        setForm((f) => (f.podGpu || !usable[0] ? f : { ...f, podGpu: usable[0].id }))
      })
      .catch((e: unknown) => toast.error(e instanceof Error ? e.message : "No se pudo leer el catálogo de RunPod"))
  }, [open, form.target, gpuTypes.length, options])

  const podType = gpuTypes.find((t) => t.id === form.podGpu)
  const cap = podCostCap(podType, form.cloud, form.maxHours)
  const localGpu = options?.gpus.find((g) => g.index === form.gpu)
  const gpuGiB = form.target === "local" ? (localGpu ? localGpu.totalVramMb / 1024 : null) : (podType?.memory_gb ?? null)
  const estimate = estimateMemory(
    base,
    { fourBit: form.fourBit, checkpointing: form.checkpointing, seq: form.seq, effective: form.effective, auto: form.autoBatch, batch: form.batch },
    gpuGiB,
  )
  const dataset = datasets.find((d) => d.id === form.datasetId)
  const duration = estimateLoraDuration(history, {
    served: form.served,
    target: form.target,
    gpu: form.gpu,
    examples: dataset?.trainExamples ?? null,
    epochs: form.epochs,
    maxSteps: form.maxSteps,
    effective: form.autoBatch ? form.effective : form.batch * form.accum,
  })
  const price = podType ? (form.cloud === "SECURE" ? podType.price_secure : podType.price_community) : null

  const submit = async () => {
    if (!form.name.trim() || !form.datasetId || !form.baseModel.trim()) {
      toast.error("Faltan el nombre, el dataset o el modelo base")
      return
    }
    setBusy(true)
    try {
      const job = await api.training.jobs.create({
        name: form.name.trim(),
        dataset_id: form.datasetId,
        base_model: form.baseModel.trim(),
        served_model_id: form.served || null,
        params: paramsFromForm(form, base, defaults),
        target: form.target,
        target_spec:
          form.target === "local"
            ? { gpu: form.gpu ?? 0 }
            : { gpu_type_id: form.podGpu, cloud: form.cloud, max_hours: form.maxHours },
      })
      toast.success(form.target === "local" ? "Entrenamiento en cola" : "Lanzando el pod")
      onCreated(job)
      onOpenChange(false)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo crear el entrenamiento")
    } finally {
      setBusy(false)
    }
  }

  const datasetOptions = (initial && dataset && dataset.status !== "ready" ? [dataset, ...ready] : ready).map((d) => ({
    value: d.id,
    label: `${d.name} · ${(d.trainExamples ?? 0).toLocaleString()} ejemplos`,
  }))

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 max-h-[90vh] w-[95vw] max-w-2xl -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-lg border border-border bg-card p-5">
          <Dialog.Title className="text-lg font-semibold">{initial ? `Duplicar «${initial.name}» con cambios` : "Nuevo entrenamiento"}</Dialog.Title>
          <Dialog.Description className="mt-1 text-sm text-muted-foreground">
            {initial
              ? "El formulario lleva la configuración que usó ese entrenamiento: cambia lo que quieras probar."
              : "LoRA/QLoRA con Unsloth sobre los pesos originales; el resultado se sirve como perfil sobre el modelo instalado."}
          </Dialog.Description>

          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <Field label="Nombre" className="sm:col-span-2">
              {(id) => <input id={id} className={inputCls} value={form.name} onChange={(e) => set({ name: e.target.value })} placeholder="gemma4-12b-tools-v1" />}
            </Field>
            <div className="sm:col-span-2">
              <span className={labelCls}>Dataset</span>
              <StyledSelect
                value={form.datasetId}
                onValueChange={(datasetId) => set({ datasetId })}
                className="w-full"
                placeholder={ready.length ? "Elige un dataset" : "No hay datasets construidos"}
                options={datasetOptions}
              />
            </div>
            <div>
              <span className={labelCls}>
                Modelo servido <Hint text="El modelo de oCabra sobre el que se aplicará el LoRA al servirlo." />
              </span>
              <StyledSelect
                value={form.served}
                onValueChange={pickServed}
                className="w-full"
                options={bases.map((b) => ({ value: b.served_model_id, label: b.served_model_id }))}
              />
            </div>
            <Field label="Pesos que se entrenan (Hugging Face)" hint="Repositorio con los pesos originales (no el GGUF cuantizado que se sirve).">
              {(id) => <input id={id} className={inputCls} value={form.baseModel} onChange={(e) => set({ baseModel: e.target.value })} />}
            </Field>
            {base?.notes && <p className="text-xs text-muted-foreground sm:col-span-2">{base.notes}</p>}
          </div>

          <fieldset className="mt-4">
            <legend className={labelCls}>Dónde</legend>
            <div className="flex gap-2" role="radiogroup">
              <button
                type="button"
                role="radio"
                aria-checked={form.target === "local"}
                onClick={() => set({ target: "local" })}
                className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-sm ${form.target === "local" ? "border-primary bg-primary/10" : "border-border"}`}
              >
                <Cpu size={14} /> GPU de este nodo
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={form.target === "pod"}
                disabled={!options?.pods.available}
                title={options?.pods.reason ?? undefined}
                onClick={() => set({ target: "pod" })}
                className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-sm disabled:opacity-50 ${form.target === "pod" ? "border-primary bg-primary/10" : "border-border"}`}
              >
                <Cloud size={14} /> Pod de RunPod
              </button>
            </div>
            {form.target === "local" ? (
              <div className="mt-3 space-y-2">
                <GpuPicker gpus={options?.gpus ?? []} value={form.gpu} onChange={(gpu) => set({ gpu })} loading={!options} needGib={estimate?.gib ?? null} />
                <p className="flex items-start gap-1.5 text-xs text-amber-300">
                  <AlertTriangle size={13} className="mt-0.5 shrink-0" />
                  Mientras dure, la GPU {localGpu?.index ?? ""} queda reservada: se descargan sus modelos (también los
                  fijados blandos) y no se carga nada más en ella. Un entrenamiento local a la vez.
                </p>
              </div>
            ) : (
              <div className="mt-3 grid gap-3 sm:grid-cols-3">
                <div className="sm:col-span-3">
                  <StyledSelect
                    value={form.podGpu}
                    onValueChange={(podGpu) => set({ podGpu })}
                    className="w-full"
                    placeholder="Cargando catálogo…"
                    options={gpuTypes.map((t) => ({
                      value: t.id,
                      label: `${t.name} · ${t.memory_gb} GB · ${(form.cloud === "SECURE" ? t.price_secure : t.price_community) ?? "?"} $/h · ${t.availability}`,
                    }))}
                  />
                </div>
                <div>
                  <span className={labelCls}>
                    Tipo de nube <Hint text={`${CLOUD_LABELS.SECURE.hint} ${CLOUD_LABELS.COMMUNITY.hint}`} />
                  </span>
                  <StyledSelect
                    value={form.cloud}
                    onValueChange={(v) => set({ cloud: v as CloudKind })}
                    className="w-full"
                    options={(Object.keys(CLOUD_LABELS) as CloudKind[]).map((k) => ({ value: k, label: CLOUD_LABELS[k].label }))}
                  />
                </div>
                <NumberField label="Tope de horas" min={1} max={72} value={form.maxHours} onChange={(v) => set({ maxHours: v ?? 6 })}
                  hint="El pod se termina al acabar o al llegar a este tope, lo que ocurra antes." />
                <div className="text-xs text-muted-foreground">
                  <span className={labelCls}>Coste máximo</span>
                  {cap !== null ? `${cap.toFixed(2)} $` : "—"}
                  {price ? <p>{price} $/h mientras esté encendido.</p> : null}
                </div>
              </div>
            )}
          </fieldset>

          <div className="mt-3 space-y-1 text-xs">
            <p className={estimate && !estimate.fits ? "text-red-300" : "text-muted-foreground"}>
              {estimate
                ? `Memoria estimada: ~${estimate.gib.toFixed(1)} GiB con batch ${estimate.batch} por GPU${gpuGiB ? ` (de ${gpuGiB.toFixed(0)} GiB)` : ""}${estimate.fits ? "" : ": no cabe, baja el batch o la longitud"}.`
                : "Memoria: sin medidas para esta combinación; con batch automático el entrenador elige el batch al empezar según la GPU."}
              {form.autoBatch ? " El batch real lo fija el entrenador probando en la GPU." : ""}
            </p>
            <p className="text-muted-foreground" data-testid="lora-duration">
              {durationText(duration)}
              {duration && form.target === "pod" && price ? ` Coste aproximado: ~${((duration.seconds / 3600) * price).toFixed(2)} $.` : ""}
            </p>
          </div>

          <details className="mt-4 rounded-md border border-border px-3 py-2" open={!!initial}>
            <summary className="cursor-pointer text-sm font-medium">Hiperparámetros</summary>
            <div className="mt-3 grid gap-3 sm:grid-cols-4">
              <NumberField label="Épocas" min={1} value={form.epochs} onChange={(v) => set({ epochs: v ?? 1 })}
                hint="Cuántas veces se recorre el dataset entero." />
              <NumberField label="Pasos máximos" min={1} value={form.maxSteps} placeholder="sin límite" onChange={(maxSteps) => set({ maxSteps })}
                hint="Corta el entrenamiento a ese número de pasos aunque no se hayan completado las épocas. Vacío = sin límite." />
              <NumberField label="Ritmo de aprendizaje" step={0.00001} value={form.lr} onChange={(v) => set({ lr: v ?? 0.0002 })}
                hint="Learning rate: cuánto se mueven los pesos en cada paso. 0,0002 es lo habitual en LoRA." />
              <NumberField label="Rango LoRA" min={1} value={form.rank} onChange={(v) => set({ rank: v ?? 16 })}
                hint="Tamaño del adaptador (r = alpha): más rango aprende más, ocupa más y se sobreajusta antes." />
              {form.autoBatch ? (
                <NumberField label="Ejemplos por paso" min={1} value={form.effective} onChange={(v) => set({ effective: v ?? 8 })}
                  hint="Batch efectivo: ejemplos que se promedian en cada paso de optimización." />
              ) : (
                <>
                  <NumberField label="Batch por GPU" min={1} value={form.batch} onChange={(v) => set({ batch: v ?? 2 })} />
                  <NumberField label="Acumulación" min={1} value={form.accum} onChange={(v) => set({ accum: v ?? 4 })}
                    hint="Pasos de batch que se suman antes de actualizar los pesos (batch efectivo = batch × acumulación)." />
                </>
              )}
              <NumberField label="Longitud máx. (tokens)" min={256} step={256} value={form.seq} onChange={(v) => set({ seq: v ?? 4096 })}
                hint="Los ejemplos más largos se recortan. Más longitud = más memoria." />
              <NumberField label="Checkpoint cada (pasos)" min={0} value={form.ckpt} onChange={(v) => set({ ckpt: v ?? 0 })}
                hint="Guarda (y sube al hub) el estado cada N pasos para poder reanudar si se corta. 0 = nunca." />
              <label className="flex items-center gap-2 text-xs sm:col-span-4">
                <input type="checkbox" checked={form.autoBatch} onChange={(e) => set({ autoBatch: e.target.checked })} />
                Batch automático: al empezar prueba el mayor que cabe en la GPU y ajusta la acumulación para mantener los ejemplos por paso.
              </label>
              <label className="flex items-center gap-2 text-xs sm:col-span-4">
                <input type="checkbox" checked={form.fourBit} onChange={(e) => set({ fourBit: e.target.checked })} />
                Pesos en 4 bits (QLoRA): cabe en GPUs más pequeñas. Sin cuantizar entrena más rápido si hay memoria de sobra.
              </label>
              <label className="flex items-center gap-2 text-xs sm:col-span-4">
                <input type="checkbox" checked={form.checkpointing} onChange={(e) => set({ checkpointing: e.target.checked })} />
                Ahorrar memoria recalculando activaciones (gradient checkpointing): más lento, cabe más. Desmárcalo si la GPU va sobrada.
              </label>
              <label className="flex items-center gap-2 text-xs sm:col-span-4">
                <input type="checkbox" checked={form.experts} onChange={(e) => set({ experts: e.target.checked })} />
                LoRA también en los expertos (modelos MoE). Un LoRA de expertos aún no se puede convertir a GGUF para servirlo.
              </label>
            </div>
          </details>

          <div className="mt-5 flex justify-end gap-2">
            <Dialog.Close className="rounded-md border border-border px-4 py-2 text-sm hover:bg-muted">Cancelar</Dialog.Close>
            <button
              type="button"
              disabled={busy || !datasetOptions.length}
              onClick={() => void submit()}
              className="inline-flex items-center gap-1.5 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50"
            >
              {busy && <Loader2 size={14} className="animate-spin" />} {form.target === "pod" ? "Lanzar el pod" : "Entrenar"}
            </button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
