import { useEffect, useMemo, useState } from "react"
import * as Dialog from "@radix-ui/react-dialog"
import { AlertTriangle, Cloud, Cpu, Loader2 } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { StyledSelect } from "@/components/common/StyledSelect"
import type { CloudGpuType, TrainingBaseModel, TrainingDataset, TrainingJob, TrainingOptions, TrainingParams } from "@/types"

interface Props {
  open: boolean
  onOpenChange: (open: boolean) => void
  options: TrainingOptions | null
  datasets: TrainingDataset[]
  onCreated: (job: TrainingJob) => void
}

const input = "w-full rounded-md border border-border bg-background px-2 py-1.5 text-sm"
const label = "mb-1 block text-xs font-medium text-muted-foreground"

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

function num(value: string, fallback: number): number {
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : fallback
}

export function TrainingJobDialog({ open, onOpenChange, options, datasets, onCreated }: Props) {
  const ready = datasets.filter((d) => d.status === "ready")
  const bases = options?.baseModels ?? []
  const defaults = useMemo<TrainingParams>(() => options?.defaults ?? {}, [options])
  const [name, setName] = useState("")
  const [datasetId, setDatasetId] = useState("")
  const [served, setServed] = useState(bases[0]?.served_model_id ?? "")
  const [baseModel, setBaseModel] = useState(bases[0]?.base_model ?? "")
  const [target, setTarget] = useState<"local" | "pod">("local")
  const [gpu, setGpu] = useState<number | null>(null)
  const [podGpu, setPodGpu] = useState("")
  const [cloud, setCloud] = useState<"SECURE" | "COMMUNITY">("SECURE")
  const [maxHours, setMaxHours] = useState(6)
  const [gpuTypes, setGpuTypes] = useState<CloudGpuType[]>([])
  const [epochs, setEpochs] = useState("1")
  const [maxSteps, setMaxSteps] = useState("-1")
  const [lr, setLr] = useState("0.0002")
  const [rank, setRank] = useState("16")
  const [batch, setBatch] = useState("2")
  const [accum, setAccum] = useState("4")
  const [seq, setSeq] = useState("4096")
  const [ckpt, setCkpt] = useState("200")
  const [autoBatch, setAutoBatch] = useState(true)
  const [effective, setEffective] = useState("8")
  const [experts, setExperts] = useState(true)
  const [fourBit, setFourBit] = useState(true)
  const [checkpointing, setCheckpointing] = useState(true)
  const [busy, setBusy] = useState(false)

  const base = bases.find((b) => b.served_model_id === served)
  useEffect(() => {
    if (!open) return
    const d = defaults.train ?? {}
    setEpochs(String(d.epochs ?? 1))
    setMaxSteps(String(d.max_steps ?? -1))
    setLr(String(d.learning_rate ?? 0.0002))
    setRank(String(defaults.lora?.r ?? 16))
    setBatch(String(d.batch_size ?? 2))
    setAccum(String(d.grad_accum ?? 4))
    setSeq(String(d.max_seq_len ?? 4096))
    setCkpt(String(d.checkpoint_steps ?? 200))
    setAutoBatch(d.batch_size === "auto" || d.batch_size === undefined)
    setEffective(String(d.effective_batch ?? 8))
    if (!datasetId && ready[0]) setDatasetId(ready[0].id)
    if (gpu === null && options?.gpus.length) {
      const biggest = [...options.gpus].sort((a, b) => b.totalVramMb - a.totalVramMb)[0]
      setGpu(biggest.index)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, options])

  useEffect(() => {
    if (base) {
      setBaseModel(base.base_model)
      setExperts(base.lora?.experts !== false)
    }
  }, [base])

  useEffect(() => {
    if (!open || target !== "pod" || gpuTypes.length || !options?.pods.available) return
    api.federation.cloud
      .gpuTypes()
      .then((types) => {
        const usable = types
          .filter((t) => (t.memory_gb ?? 0) >= 24 && t.availability !== "NONE")
          .sort((a, b) => (a.price_secure ?? 99) - (b.price_secure ?? 99))
        setGpuTypes(usable)
        if (!podGpu && usable[0]) setPodGpu(usable[0].id)
      })
      .catch((e: unknown) => toast.error(e instanceof Error ? e.message : "No se pudo leer el catálogo de RunPod"))
  }, [open, target, gpuTypes.length, options, podGpu])

  const podType = gpuTypes.find((t) => t.id === podGpu)
  const cap = podCostCap(podType, cloud, maxHours)
  const localGpu = options?.gpus.find((g) => g.index === gpu)
  const gpuGiB = target === "local" ? (localGpu ? localGpu.totalVramMb / 1024 : null) : (podType?.memory_gb ?? null)
  const estimate = estimateMemory(
    base,
    { fourBit, checkpointing, seq: num(seq, 4096), effective: num(effective, 8), auto: autoBatch, batch: num(batch, 2) },
    gpuGiB,
  )

  const params = useMemo<TrainingParams>(
    () => ({
      chat_template: base?.chat_template ?? defaults.chat_template ?? "gemma-4",
      lora: {
        ...defaults.lora,
        r: num(rank, 16),
        alpha: num(rank, 16),
        ...(experts ? {} : { experts: false }),
        load_in_4bit: fourBit,
        ...(checkpointing ? {} : { gradient_checkpointing: false }),
      },
      train: {
        ...defaults.train,
        epochs: num(epochs, 1),
        max_steps: num(maxSteps, -1),
        learning_rate: num(lr, 0.0002),
        ...(autoBatch
          ? { batch_size: "auto" as const, effective_batch: num(effective, 8), grad_accum: 1 }
          : { batch_size: num(batch, 2), grad_accum: num(accum, 4) }),
        max_seq_len: num(seq, 4096),
        checkpoint_steps: num(ckpt, 200),
      },
      gguf: { convert: true },
    }),
    [base, defaults, rank, experts, fourBit, checkpointing, epochs, maxSteps, lr, batch, accum, seq, ckpt, autoBatch, effective],
  )

  const submit = async () => {
    if (!name.trim() || !datasetId || !baseModel.trim()) {
      toast.error("Faltan el nombre, el dataset o el modelo base")
      return
    }
    setBusy(true)
    try {
      const job = await api.training.jobs.create({
        name: name.trim(),
        dataset_id: datasetId,
        base_model: baseModel.trim(),
        served_model_id: served || null,
        params,
        target,
        target_spec:
          target === "local"
            ? { gpu: gpu ?? 0 }
            : { gpu_type_id: podGpu, cloud, max_hours: maxHours },
      })
      toast.success(target === "local" ? "Entrenamiento en cola" : "Lanzando el pod")
      onCreated(job)
      onOpenChange(false)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo crear el entrenamiento")
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 max-h-[90vh] w-[95vw] max-w-2xl -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-lg border border-border bg-card p-5">
          <Dialog.Title className="text-lg font-semibold">Nuevo entrenamiento</Dialog.Title>
          <Dialog.Description className="mt-1 text-sm text-muted-foreground">
            LoRA/QLoRA con Unsloth sobre los pesos originales; el resultado se sirve como perfil sobre el modelo
            instalado.
          </Dialog.Description>

          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <div className="sm:col-span-2">
              <label className={label} htmlFor="tj-name">Nombre</label>
              <input id="tj-name" className={input} value={name} onChange={(e) => setName(e.target.value)} placeholder="gemma4-12b-tools-v1" />
            </div>
            <div className="sm:col-span-2">
              <label className={label}>Dataset</label>
              <StyledSelect
                value={datasetId}
                onValueChange={setDatasetId}
                placeholder={ready.length ? "Elige un dataset" : "No hay datasets construidos"}
                options={ready.map((d) => ({ value: d.id, label: `${d.name} · ${(d.trainExamples ?? 0).toLocaleString()} ejemplos` }))}
              />
            </div>
            <div>
              <label className={label}>Modelo servido (donde se aplicará el LoRA)</label>
              <StyledSelect
                value={served}
                onValueChange={setServed}
                options={bases.map((b) => ({ value: b.served_model_id, label: b.served_model_id }))}
              />
            </div>
            <div>
              <label className={label} htmlFor="tj-base">Pesos que se entrenan (Hugging Face)</label>
              <input id="tj-base" className={input} value={baseModel} onChange={(e) => setBaseModel(e.target.value)} />
            </div>
            {base?.notes && <p className="text-xs text-muted-foreground sm:col-span-2">{base.notes}</p>}
          </div>

          <fieldset className="mt-4">
            <legend className={label}>Dónde</legend>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => setTarget("local")}
                className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-sm ${target === "local" ? "border-primary bg-primary/10" : "border-border"}`}
              >
                <Cpu size={14} /> GPU de este nodo
              </button>
              <button
                type="button"
                disabled={!options?.pods.available}
                title={options?.pods.reason ?? undefined}
                onClick={() => setTarget("pod")}
                className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-sm disabled:opacity-50 ${target === "pod" ? "border-primary bg-primary/10" : "border-border"}`}
              >
                <Cloud size={14} /> Pod de RunPod
              </button>
            </div>
            {target === "local" ? (
              <div className="mt-3 space-y-2">
                <StyledSelect
                  value={gpu === null ? "" : String(gpu)}
                  onValueChange={(v) => setGpu(Number(v))}
                  options={(options?.gpus ?? []).map((g) => ({
                    value: String(g.index),
                    label: `GPU ${g.index} · ${g.name} · ${(g.totalVramMb / 1024).toFixed(0)} GB`,
                  }))}
                />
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
                    value={podGpu}
                    onValueChange={setPodGpu}
                    placeholder="Cargando catálogo…"
                    options={gpuTypes.map((t) => ({
                      value: t.id,
                      label: `${t.name} · ${t.memory_gb} GB · ${(cloud === "SECURE" ? t.price_secure : t.price_community) ?? "?"} $/h · ${t.availability}`,
                    }))}
                  />
                </div>
                <div>
                  <label className={label}>Nube</label>
                  <StyledSelect
                    value={cloud}
                    onValueChange={(v) => setCloud(v as "SECURE" | "COMMUNITY")}
                    options={[{ value: "SECURE", label: "Secure" }, { value: "COMMUNITY", label: "Community" }]}
                  />
                </div>
                <div>
                  <label className={label} htmlFor="tj-hours">Tope de horas</label>
                  <input id="tj-hours" type="number" min={1} max={72} className={input} value={maxHours} onChange={(e) => setMaxHours(num(e.target.value, 6))} />
                </div>
                <div className="text-xs text-muted-foreground">
                  <span className={label}>Coste máximo</span>
                  {cap !== null ? `${cap.toFixed(2)} $` : "—"}
                  <p>El pod se termina al acabar o al llegar al tope.</p>
                </div>
              </div>
            )}
          </fieldset>

          <p className={`mt-3 text-xs ${estimate && !estimate.fits ? "text-red-300" : "text-muted-foreground"}`}>
            {estimate
              ? `Memoria estimada: ~${estimate.gib.toFixed(1)} GiB con batch ${estimate.batch} por GPU${gpuGiB ? ` (de ${gpuGiB.toFixed(0)} GiB)` : ""}${estimate.fits ? "" : ": no cabe, baja el batch o la longitud"}.`
              : "Memoria: sin medidas para esta combinación; con batch automático el entrenador elige el batch al empezar según la GPU."}
            {autoBatch ? " El batch real lo fija el entrenador probando en la GPU." : ""}
          </p>

          <details className="mt-4 rounded-md border border-border px-3 py-2">
            <summary className="cursor-pointer text-sm font-medium">Hiperparámetros</summary>
            <div className="mt-3 grid gap-3 sm:grid-cols-4">
              {[
                ["Épocas", epochs, setEpochs],
                ["Pasos máx. (-1 = por épocas)", maxSteps, setMaxSteps],
                ["Learning rate", lr, setLr],
                ["Rango LoRA (r = alpha)", rank, setRank],
                ...(autoBatch
                  ? [["Batch efectivo (por paso)", effective, setEffective]]
                  : [["Batch por GPU", batch, setBatch], ["Acumulación", accum, setAccum]]),
                ["Longitud máx. (tokens)", seq, setSeq],
                ["Checkpoint cada (pasos, 0 = no)", ckpt, setCkpt],
              ].map(([text, value, set]) => (
                <div key={text as string}>
                  <label className={label}>{text as string}</label>
                  <input className={input} value={value as string} onChange={(e) => (set as (v: string) => void)(e.target.value)} />
                </div>
              ))}
              <label className="flex items-center gap-2 text-xs sm:col-span-4">
                <input type="checkbox" checked={autoBatch} onChange={(e) => setAutoBatch(e.target.checked)} />
                Batch automático: al empezar prueba el mayor que cabe en la GPU y ajusta la acumulación para mantener el efectivo.
              </label>
              <label className="flex items-center gap-2 text-xs sm:col-span-4">
                <input type="checkbox" checked={fourBit} onChange={(e) => setFourBit(e.target.checked)} />
                Pesos en 4 bits (QLoRA). Desmárcalo en GPUs grandes: sin cuantizar entrena más rápido.
              </label>
              <label className="flex items-center gap-2 text-xs sm:col-span-4">
                <input type="checkbox" checked={checkpointing} onChange={(e) => setCheckpointing(e.target.checked)} />
                Gradient checkpointing (ahorra memoria, cuesta tiempo). Desmárcalo si la GPU va sobrada.
              </label>
              <label className="flex items-center gap-2 text-xs sm:col-span-4">
                <input type="checkbox" checked={experts} onChange={(e) => setExperts(e.target.checked)} />
                LoRA también en los expertos (MoE). Desmárcalo en la 26b: el de los expertos aún no se puede servir.
              </label>
            </div>
          </details>

          <div className="mt-5 flex justify-end gap-2">
            <Dialog.Close className="rounded-md border border-border px-4 py-2 text-sm hover:bg-muted">Cancelar</Dialog.Close>
            <button
              type="button"
              disabled={busy || !ready.length}
              onClick={() => void submit()}
              className="inline-flex items-center gap-1.5 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50"
            >
              {busy && <Loader2 size={14} className="animate-spin" />} Entrenar
            </button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
