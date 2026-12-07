import { useCallback, useEffect, useState } from "react"
import * as Dialog from "@radix-ui/react-dialog"
import { ChevronDown, ChevronRight, Home, Info, Loader2, Mic, Plus, RefreshCw } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { WakewordEstimate, WakewordJob, WakewordSampleSet } from "@/types/wakeword"
import { formatSeconds } from "../common/format"
import { Hint } from "../common/fields"
import { SampleSetEditor } from "./SampleSetPanel"
import {
  defaultPositiveSetName,
  estimateBasisText,
  fmtInt,
  isActiveJob,
  iteratePayload,
  iteratedConfig,
  matchAmbientSet,
  matchPositiveSet,
  newTakes,
  usedUserTakes,
} from "./wakewordLogic"

export interface ImproveSets {
  sets: WakewordSampleSet[]
  positive: WakewordSampleSet | null
  ambient: WakewordSampleSet | null
  loaded: boolean
  reload: () => Promise<void>
  /** Devuelve el conjunto (creándolo si no existe). */
  ensure: (kind: "positive" | "ambient") => Promise<WakewordSampleSet>
  /** Cambia cuando se suben tomas desde fuera del editor (p. ej. «Probar con tu voz»). */
  reloadToken: number
  /** Sube una toma a uno de los dos conjuntos (lo crea si hace falta). */
  addTake: (kind: "positive" | "ambient", blob: Blob, filename: string) => Promise<void>
}

/** Conjuntos de tomas de esta palabra (positivo) y de audio de la casa del idioma. */
export function useImproveSets(job: WakewordJob): ImproveSets {
  const [sets, setSets] = useState<WakewordSampleSet[]>([])
  const [loaded, setLoaded] = useState(false)
  const [reloadToken, setReloadToken] = useState(0)
  const reload = useCallback(async () => {
    try {
      setSets((await api.training.wakeword.sampleSets.list()) ?? [])
    } catch {
      // Sin conjuntos (p. ej. 403 en modo 0 data): el panel lo ofrece igual.
    } finally {
      setLoaded(true)
    }
  }, [])
  useEffect(() => {
    void reload()
  }, [reload, job.id])

  const positive = matchPositiveSet(sets, job)
  const ambient = matchAmbientSet(sets, job)

  const ensure = useCallback(
    async (kind: "positive" | "ambient") => {
      const found = kind === "positive" ? positive : ambient
      if (found) return found
      const set = await api.training.wakeword.sampleSets.create(
        kind === "positive"
          ? { name: defaultPositiveSetName(job.wakeWord), kind, language: job.language, phrase: job.wakeWord }
          : { name: "Audio de la casa", kind, language: job.language, phrase: null },
      )
      setSets((prev) => [...prev, set])
      return set
    },
    [positive, ambient, job.wakeWord, job.language],
  )

  const addTake = useCallback(
    async (kind: "positive" | "ambient", blob: Blob, filename: string) => {
      const set = await ensure(kind)
      const result = await api.training.wakeword.sampleSets.upload(set.id, [blob], kind === "positive" ? "pruebas" : null, filename)
      if (result.rejected.length) throw new Error(`${result.rejected[0].name}: ${result.rejected[0].reason}`)
      setReloadToken((n) => n + 1)
      await reload()
    },
    [ensure, reload],
  )

  return { sets, positive, ambient, loaded, reload, ensure, reloadToken, addTake }
}

const btn = "inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1.5 text-xs hover:bg-muted disabled:opacity-50"

/**
 * «Mejora el modelo con tu voz»: sigue grabando o subiendo tomas de la
 * palabra (y audio de la casa) y reentrena reutilizando las voces sintéticas
 * ya generadas. Visible con el trabajo en marcha y terminado.
 */
export function ImproveWithVoice({
  job,
  improve,
  onOpenJob,
}: {
  job: WakewordJob
  improve: ImproveSets
  onOpenJob?: (id: string) => void
}) {
  const { positive, ambient, sets } = improve
  const active = isActiveJob(job)
  const [open, setOpen] = useState<"positive" | "ambient" | null>(null)
  const [creating, setCreating] = useState<"positive" | "ambient" | null>(null)
  const [useAmbient, setUseAmbient] = useState(true)
  const [confirm, setConfirm] = useState(false)
  const [estimate, setEstimate] = useState<WakewordEstimate | null>(null)
  const [estimating, setEstimating] = useState(false)
  const [launching, setLaunching] = useState(false)

  const usedSets = job.config.sources?.user_sets ?? []
  const used = usedUserTakes(job)
  const fresh = positive ? newTakes(positive, sets, job) : null
  const ambientNew = ambient && ambient.sampleCount > 0 && !(job.config.negatives?.ambient_sets ?? []).includes(ambient.id)
  const includeAmbient = !!ambient && ambient.sampleCount > 0 && useAmbient
  const payload = iteratePayload(job, positive?.id ?? null, includeAmbient ? ambient!.id : null)

  const openEditor = async (kind: "positive" | "ambient") => {
    if (open === kind) return setOpen(null)
    setCreating(kind)
    try {
      await improve.ensure(kind)
      setOpen(kind)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo crear el conjunto")
    } finally {
      setCreating(null)
    }
  }

  const askRetrain = async () => {
    setConfirm(true)
    setEstimate(null)
    setEstimating(true)
    try {
      setEstimate(await api.training.wakeword.estimate({ config: iteratedConfig(job, payload), gpu: job.gpu, language: job.language }))
    } catch {
      setEstimate(null)
    } finally {
      setEstimating(false)
    }
  }

  const retrain = async () => {
    setLaunching(true)
    try {
      const created = await api.training.wakeword.jobs.iterate(job.id, payload)
      toast.success("Reentrenamiento en cola: solo se rehacen la preparación y el entrenamiento")
      setConfirm(false)
      onOpenJob?.(created.id)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo reentrenar")
    } finally {
      setLaunching(false)
    }
  }

  const retrainBlocker = active
    ? "Espera a que termine este entrenamiento; mientras, puedes seguir grabando."
    : !positive || positive.sampleCount === 0
      ? "Graba o sube primero algunas tomas."
      : null
  const freshText =
    fresh == null
      ? null
      : fresh > 0
        ? `${fmtInt(fresh)} toma${fresh === 1 ? "" : "s"} que este modelo aún no ha usado`
        : "Este modelo ya usó todas tus tomas: reentrenar sin añadir más apenas cambia nada"

  return (
    <section id="ww-improve" className="space-y-3 rounded-md border border-border p-3" data-testid="ww-improve">
      <div>
        <h4 className="flex items-center gap-1.5 text-sm font-medium">
          <Mic size={14} /> Mejora el modelo con tu voz
        </h4>
        <p className="text-xs text-muted-foreground">
          Las voces sintéticas enseñan la palabra; tus tomas le enseñan cómo suena en tu casa (vuestras voces, vuestro
          micrófono, vuestra distancia). Puedes seguir grabando {active ? "mientras entrena" : "cuando quieras"} y reentrenar:
          se reutilizan las voces ya generadas y solo se rehacen la preparación y el entrenamiento.
        </p>
      </div>

      <p className="flex items-start gap-1.5 rounded-md bg-primary/10 p-2 text-xs">
        <Info size={13} className="mt-0.5 shrink-0 text-primary" />
        Recomendado: entre 50 y 200 tomas de varias personas, a distintas distancias (cerca, al otro lado de la habitación) y
        con volumen normal, bajo y alto. La grabación guiada te lo va pidiendo.
      </p>

      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <span className="flex-1">
            {positive ? (
              <>
                <strong>{positive.name}</strong>: {fmtInt(positive.sampleCount)} toma{positive.sampleCount === 1 ? "" : "s"}
                {positive.speakers.length ? ` de ${positive.speakers.length} persona${positive.speakers.length === 1 ? "" : "s"}` : ""}
              </>
            ) : improve.loaded ? (
              <span className="text-muted-foreground">Aún no tienes tomas de «{job.wakeWord}».</span>
            ) : (
              <span className="text-muted-foreground">Buscando tus tomas…</span>
            )}
          </span>
          <button type="button" className={btn} disabled={creating != null} onClick={() => void openEditor("positive")} aria-expanded={open === "positive"}>
            {creating === "positive" ? <Loader2 size={12} className="animate-spin" /> : open === "positive" ? <ChevronDown size={12} /> : positive ? <ChevronRight size={12} /> : <Plus size={12} />}
            {positive ? "Grabar o subir tomas" : `Crear «${defaultPositiveSetName(job.wakeWord)}» y grabar`}
          </button>
        </div>
        <p className="text-xs text-muted-foreground" data-testid="ww-improve-used">
          {used != null
            ? `Este modelo usó ${fmtInt(used)} toma${used === 1 ? "" : "s"} tuya${used === 1 ? "" : "s"}`
            : usedSets.length
              ? `Este modelo usa ${usedSets.length} conjunto${usedSets.length === 1 ? "" : "s"} de tomas tuyas`
              : "Este modelo no usó tomas tuyas"}
          {freshText ? ` · ${freshText}.` : "."}
        </p>
        {open === "positive" && positive && (
          <SampleSetEditor set={positive} kind="positive" onChanged={() => void improve.reload()} idPrefix="improve" reloadToken={improve.reloadToken} />
        )}
      </div>

      <div className="space-y-2 border-t border-border pt-2">
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <Home size={14} className="text-muted-foreground" />
          <span className="flex-1">
            Audio de la casa
            <span className="ml-1 text-xs text-muted-foreground">
              {ambient ? `· ${ambient.name}: ${fmtInt(ambient.sampleCount)} clip${ambient.sampleCount === 1 ? "" : "s"}, ${Math.round(ambient.totalSeconds / 60)} min` : "· sin grabar"}
            </span>
          </span>
          <button type="button" className={btn} disabled={creating != null} onClick={() => void openEditor("ambient")} aria-expanded={open === "ambient"}>
            {creating === "ambient" ? <Loader2 size={12} className="animate-spin" /> : open === "ambient" ? <ChevronDown size={12} /> : ambient ? <ChevronRight size={12} /> : <Plus size={12} />}
            {ambient ? "Grabar o subir audio" : "Crear y grabar"}
          </button>
        </div>
        <p className="text-xs text-muted-foreground">
          Minutos de tele, conversación o cocina donde va a estar el aparato, sin decir la palabra: le enseñan lo que no debe
          activarlo y miden las falsas activaciones reales.
        </p>
        {open === "ambient" && ambient && (
          <SampleSetEditor set={ambient} kind="ambient" onChanged={() => void improve.reload()} idPrefix="improve" reloadToken={improve.reloadToken} />
        )}
      </div>

      <div className="flex flex-wrap items-center gap-3 border-t border-border pt-2">
        <button
          type="button"
          disabled={!!retrainBlocker}
          onClick={() => void askRetrain()}
          className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50"
          data-testid="ww-retrain"
        >
          <RefreshCw size={14} /> Reentrenar con mis tomas
        </button>
        {ambient && ambient.sampleCount > 0 && (
          <label className="inline-flex items-center gap-1.5 text-xs">
            <input type="checkbox" checked={useAmbient} onChange={(e) => setUseAmbient(e.target.checked)} />
            Incluir el audio de la casa{ambientNew ? " (nuevo)" : ""}
          </label>
        )}
        <span className="text-xs text-muted-foreground">{retrainBlocker ?? "Crea un trabajo nuevo; este se queda como está para comparar."}</span>
      </div>

      <Dialog.Root open={confirm} onOpenChange={setConfirm}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[95vw] max-w-md -translate-x-1/2 -translate-y-1/2 space-y-3 rounded-lg border border-border bg-card p-5">
            <Dialog.Title className="text-lg font-semibold">Reentrenar con tus tomas</Dialog.Title>
            <Dialog.Description className="text-sm text-muted-foreground">
              Se crea un trabajo nuevo con la misma configuración que este, añadiendo «{positive?.name}» ({fmtInt(positive?.sampleCount ?? 0)} tomas)
              {includeAmbient ? ` y «${ambient!.name}»` : ""}. Las voces sintéticas y los clones ya generados se reutilizan; se
              rehacen la preparación, el entrenamiento y la comprobación. La URL de ESPHome del modelo nuevo será otra.
            </Dialog.Description>
            <div className="rounded-md border border-border p-2 text-sm" data-testid="ww-retrain-estimate">
              {estimating ? (
                <span className="inline-flex items-center gap-1.5 text-muted-foreground">
                  <Loader2 size={14} className="animate-spin" /> Calculando cuánto tardará…
                </span>
              ) : estimate?.totalSeconds != null ? (
                <>
                  Tardará ≈ <strong>{formatSeconds(estimate.totalSeconds)}</strong>
                  <span className="ml-1 inline-flex align-middle">
                    <Hint text={`Con ${estimateBasisText(estimate)}. Más si la GPU tiene tráfico de usuarios: el entrenamiento cede el turno.`} />
                  </span>
                </>
              ) : (
                <span className="text-muted-foreground">No se pudo estimar la duración.</span>
              )}
            </div>
            <div className="flex justify-end gap-2">
              <Dialog.Close className="rounded-md border border-border px-4 py-2 text-sm hover:bg-muted">Cancelar</Dialog.Close>
              <button
                type="button"
                disabled={launching}
                onClick={() => void retrain()}
                className="inline-flex items-center gap-1.5 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50"
              >
                {launching && <Loader2 size={14} className="animate-spin" />} Reentrenar
              </button>
            </div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </section>
  )
}
