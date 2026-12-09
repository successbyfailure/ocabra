import { useCallback, useEffect, useMemo, useState } from "react"
import * as Dialog from "@radix-ui/react-dialog"
import { ArrowRight, Ban, BookOpen, Home, Loader2, Mic, Plus, RefreshCw, Users, X, Zap } from "lucide-react"
import { SectionCard, StatusChip } from "@/components/common/SectionCard"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { WakewordEstimate, WakewordJob, WakewordSampleSet } from "@/types/wakeword"
import { formatSeconds } from "../common/format"
import { Hint } from "../common/fields"
import { SampleSetEditor } from "./SampleSetPanel"
import { basicNearPhrases, loadPhrases } from "./NearMissPhrases"
import {
  AMBIENT_TARGET_MIN,
  contributionStatus,
  countTakes,
  nearMissScript,
  positiveScript,
  promptFromFilename,
  type BlockState,
} from "./recordingQuality"
import {
  defaultPositiveSetName,
  estimateBasisText,
  fmtInt,
  isActiveJob,
  iteratePayload,
  iteratedConfig,
  matchAmbientSet,
  matchNearSet,
  matchPositiveSet,
  newTakes,
  retrainReasons,
  usedUserTakes,
} from "./wakewordLogic"

export type ImproveKind = "positive" | "ambient" | "near_miss"

export interface ImproveSets {
  sets: WakewordSampleSet[]
  positive: WakewordSampleSet | null
  ambient: WakewordSampleSet | null
  /** Frases parecidas de esta palabra (bloque D del guion). */
  near: WakewordSampleSet | null
  loaded: boolean
  reload: () => Promise<void>
  /** Devuelve el conjunto (creándolo si no existe). */
  ensure: (kind: ImproveKind) => Promise<WakewordSampleSet>
  /** Cambia cuando se suben tomas desde fuera del editor (p. ej. «Probar con tu voz»). */
  reloadToken: number
  /** Sube una toma a uno de los dos conjuntos (lo crea si hace falta). */
  addTake: (kind: ImproveKind, blob: Blob, filename: string) => Promise<void>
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
  const near = matchNearSet(sets, job)

  const ensure = useCallback(
    async (kind: ImproveKind) => {
      const found = kind === "positive" ? positive : kind === "near_miss" ? near : ambient
      if (found) return found
      const set = await api.training.wakeword.sampleSets.create(
        kind === "positive"
          ? { name: defaultPositiveSetName(job.wakeWord), kind, language: job.language, phrase: job.wakeWord }
          : kind === "near_miss"
            ? { name: `${job.wakeWord.trim()} — frases parecidas`, kind, language: job.language, phrase: job.wakeWord }
            : { name: "Audio de la casa", kind, language: job.language, phrase: null },
      )
      setSets((prev) => [...prev, set])
      return set
    },
    [positive, ambient, near, job.wakeWord, job.language],
  )

  const addTake = useCallback(
    async (kind: ImproveKind, blob: Blob, filename: string) => {
      const set = await ensure(kind)
      const result = await api.training.wakeword.sampleSets.upload(set.id, [blob], kind === "positive" ? "pruebas" : null, filename)
      if (result.rejected.length) throw new Error(`${result.rejected[0].name}: ${result.rejected[0].reason}`)
      setReloadToken((n) => n + 1)
      await reload()
    },
    [ensure, reload],
  )

  return { sets, positive, ambient, near, loaded, reload, ensure, reloadToken, addTake }
}

/** Evento con el id del trabajo: abre «Reentrenar» de su ficha. */
export const RETRAIN_EVENT = "ocabra:wakeword-retrain"

/** «Conviene reentrenar»: arriba de la ficha, con los motivos y el botón. */
export function RetrainNotice({ job, improve }: { job: WakewordJob; improve: ImproveSets }) {
  const reasons = retrainReasons(job, { positive: improve.positive, near: improve.near, ambient: improve.ambient, all: improve.sets })
  if (!improve.loaded || reasons.length === 0) return null
  return (
    <section className="flex flex-wrap items-start gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4" data-testid="ww-retrain-notice" role="status">
      <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-amber-500/20 text-amber-200">
        <RefreshCw size={18} />
      </span>
      <div className="min-w-0 flex-1">
        <h2 className="text-base font-semibold">Conviene reentrenar</h2>
        <ul className="mt-1 list-disc space-y-0.5 pl-5 text-sm">
          {reasons.map((r) => (
            <li key={r.kind + r.text}>{r.text}</li>
          ))}
        </ul>
        <p className="mt-1 text-xs text-muted-foreground">Se reutiliza lo ya generado: solo se rehacen la preparación y el entrenamiento. Este modelo se queda para comparar.</p>
      </div>
      <button
        type="button"
        onClick={() => window.dispatchEvent(new CustomEvent(RETRAIN_EVENT, { detail: job.id }))}
        className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground"
      >
        <RefreshCw size={14} /> Reentrenar
      </button>
    </section>
  )
}

const btn = "inline-flex items-center gap-1.5 rounded-md border border-border px-2.5 py-1.5 text-xs hover:bg-muted disabled:opacity-50"

const STATE_CHIP: Record<BlockState | "ambient-done", { tone: "ok" | "warn" | "bad" | "idle"; text: string }> = {
  done: { tone: "ok", text: "Completado" },
  "ambient-done": { tone: "ok", text: "Completado" },
  partial: { tone: "warn", text: "En marcha" },
  todo: { tone: "bad", text: "Pendiente" },
  optional: { tone: "idle", text: "Opcional" },
}

/** Tomas por persona e indicación de un conjunto (para el estado del guion). */
function useTakeCounts(set: WakewordSampleSet | null, reloadToken: number) {
  const [counts, setCounts] = useState<Record<string, Record<string, number>>>({})
  useEffect(() => {
    if (!set || set.sampleCount === 0) {
      setCounts({})
      return
    }
    let alive = true
    void api.training.wakeword.sampleSets
      .files(set.id)
      .then((files) => {
        if (alive) setCounts(countTakes(files.map((f) => ({ speaker: f.speaker || "sin nombre", prompt: promptFromFilename(f.name) ?? "otras" }))))
      })
      .catch(() => undefined)
    return () => {
      alive = false
    }
  }, [set?.id, set?.sampleCount, reloadToken]) // eslint-disable-line react-hooks/exhaustive-deps
  return counts
}

/**
 * «Vuestras grabaciones»: qué parte del guion de grabación está hecha (por
 * bloque y persona), qué falta, si ya lo usa este modelo, la guía para grabar
 * y reentrenar con lo nuevo. Visible con el trabajo en marcha y terminado.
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
  const { positive, ambient, near, sets } = improve
  const active = isActiveJob(job)
  const [guide, setGuide] = useState<ImproveKind | null>(null)
  const [creating, setCreating] = useState(false)
  const [useAmbient, setUseAmbient] = useState(true)
  const [useNear, setUseNear] = useState(true)
  const [confirm, setConfirm] = useState(false)
  const [estimate, setEstimate] = useState<WakewordEstimate | null>(null)
  const [estimating, setEstimating] = useState(false)
  const [launching, setLaunching] = useState(false)

  const usedSets = job.config.sources?.user_sets ?? []
  const used = usedUserTakes(job)
  const fresh = positive ? newTakes(positive, sets, job) : null
  const ambientNew = ambient && ambient.sampleCount > 0 && !(job.config.negatives?.ambient_sets ?? []).includes(ambient.id)
  const nearNew = near && near.sampleCount > 0 && !(job.config.negatives?.near_miss_sets ?? []).includes(near.id)
  const includeAmbient = !!ambient && ambient.sampleCount > 0 && useAmbient
  const includeNear = !!near && near.sampleCount > 0 && useNear
  const payload = iteratePayload(job, positive?.id ?? null, includeAmbient ? ambient!.id : null, includeNear ? near!.id : null)

  const positiveCounts = useTakeCounts(positive, improve.reloadToken)
  const nearCounts = useTakeCounts(near, improve.reloadToken)
  const nearPhrases = useMemo(() => (near ? loadPhrases(near.id) : null) ?? basicNearPhrases(job.wakeWord), [near, job.wakeWord])
  const blocks = contributionStatus(positiveCounts, nearCounts, positiveScript(job.wakeWord), nearMissScript(nearPhrases))
  const ambientMin = ambient ? ambient.totalSeconds / 60 : 0
  const ambientState: BlockState | "ambient-done" = ambientMin >= AMBIENT_TARGET_MIN ? "ambient-done" : ambientMin > 0 ? "partial" : "todo"
  const nextBlock = blocks.find((b) => !b.optional && b.state !== "done")
  const nextStep = nextBlock
    ? `Siguiente: ${nextBlock.title}${nextBlock.state === "partial" ? " (está a medias)" : ""}.`
    : ambientState !== "ambient-done"
      ? `Siguiente: ${AMBIENT_TARGET_MIN} minutos de ruido de la casa.`
      : "Guion completo. Más personas o más ruido de la casa siguen ayudando."

  const openGuide = async (kind: ImproveKind) => {
    setCreating(true)
    try {
      await improve.ensure(kind)
      setGuide(kind)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo crear el conjunto")
    } finally {
      setCreating(false)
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

  const hasSomething = (positive?.sampleCount ?? 0) > 0 || includeNear || includeAmbient
  const retrainBlocker = active
    ? "Espera a que termine este entrenamiento; mientras, podéis seguir grabando."
    : !hasSomething
      ? "Graba o sube primero algunas tomas."
      : null

  // El aviso «Conviene reentrenar» de arriba de la ficha abre esta misma confirmación.
  useEffect(() => {
    const onAsk = (e: Event) => {
      if ((e as CustomEvent<string>).detail !== job.id || retrainBlocker) return
      document.getElementById("ww-improve")?.scrollIntoView({ behavior: "smooth", block: "start" })
      void askRetrain()
    }
    window.addEventListener(RETRAIN_EVENT, onAsk)
    return () => window.removeEventListener(RETRAIN_EVENT, onAsk)
  })
  const freshText =
    fresh == null
      ? null
      : fresh > 0
        ? `${fmtInt(fresh)} toma${fresh === 1 ? "" : "s"} que este modelo aún no ha usado`
        : "Este modelo ya usó todas vuestras tomas: reentrenar sin añadir más apenas cambia nada"

  return (
    <div id="ww-improve" data-testid="ww-improve">
      <SectionCard
        icon={Users}
        tone="emerald"
        title="Vuestras grabaciones"
        description="Las voces sintéticas enseñan la palabra; vuestras tomas le enseñan cómo suena en casa. El guion va por bloques: hacedlo cada persona."
        actions={
          positive ? (
            <button type="button" disabled={creating} onClick={() => void openGuide("positive")} className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50">
              <BookOpen size={14} /> Ver la guía y grabar
            </button>
          ) : (
            <button type="button" disabled={creating || !improve.loaded} onClick={() => void openGuide("positive")} className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50">
              {creating ? <Loader2 size={14} className="animate-spin" /> : <Plus size={14} />} Crear «{defaultPositiveSetName(job.wakeWord)}» y grabar
            </button>
          )
        }
      >
        <p className="text-sm">
          {positive ? (
            <>
              <strong>{positive.name}</strong>: {fmtInt(positive.sampleCount)} toma{positive.sampleCount === 1 ? "" : "s"}
              {positive.speakers.length ? ` de ${positive.speakers.length} persona${positive.speakers.length === 1 ? "" : "s"}` : ""}
            </>
          ) : improve.loaded ? (
            <span className="text-muted-foreground">Aún no hay tomas vuestras de «{job.wakeWord}».</span>
          ) : (
            <span className="text-muted-foreground">Buscando vuestras tomas…</span>
          )}
        </p>

        <ul className="divide-y divide-border rounded-lg border border-border" data-testid="ww-contribution">
          {blocks.map((b) => {
            const chip = STATE_CHIP[b.state]
            const kind: ImproveKind = b.block === "D" ? "near_miss" : "positive"
            return (
              <li key={b.block} className="flex flex-wrap items-center gap-x-3 gap-y-1.5 px-3 py-2">
                <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-muted text-sm font-semibold">{b.block}</span>
                <span className="min-w-40 flex-1">
                  <span className="block text-sm font-medium">{b.title.replace(/^[A-Z] · /, "")}</span>
                  <span className="block text-xs text-muted-foreground">
                    {b.people.length ? b.people.map((p) => `${p.speaker} ${p.done}/${p.target}${p.done >= p.target ? " ✓" : ""}`).join(" · ") : "Nadie lo ha grabado aún"}
                  </span>
                </span>
                <StatusChip tone={chip.tone}>{chip.text}</StatusChip>
                <button type="button" disabled={creating} onClick={() => void openGuide(kind)} className={btn}>
                  {b.state === "done" ? "Otra persona" : "Grabar"}
                </button>
              </li>
            )
          })}
          <li className="flex flex-wrap items-center gap-x-3 gap-y-1.5 px-3 py-2">
            <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-muted text-sm font-semibold">E</span>
            <span className="min-w-40 flex-1">
              <span className="block text-sm font-medium">Ruido de la casa</span>
              <span className="block text-xs text-muted-foreground">
                {Math.round(ambientMin)} de {AMBIENT_TARGET_MIN} minutos{ambient ? ` · ${ambient.name}` : ""}
              </span>
            </span>
            <StatusChip tone={STATE_CHIP[ambientState].tone}>{STATE_CHIP[ambientState].text}</StatusChip>
            <button type="button" disabled={creating} onClick={() => void openGuide("ambient")} className={btn}>
              Grabar
            </button>
          </li>
        </ul>

        <p className="flex items-start gap-1.5 rounded-md bg-primary/10 p-2 text-sm" data-testid="ww-next-step">
          <ArrowRight size={15} className="mt-0.5 shrink-0 text-primary" /> {nextStep}
        </p>

        <p className="text-xs text-muted-foreground" data-testid="ww-improve-used">
          {used != null
            ? `Este modelo usó ${fmtInt(used)} toma${used === 1 ? "" : "s"} vuestra${used === 1 ? "" : "s"}`
            : usedSets.length
              ? `Este modelo usa ${usedSets.length} conjunto${usedSets.length === 1 ? "" : "s"} de tomas vuestras`
              : "Este modelo no usó tomas vuestras"}
          {freshText ? ` · ${freshText}.` : "."}
        </p>

        <div className="flex flex-wrap items-center gap-3 border-t border-border pt-3">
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
              Incluir el ruido de la casa{ambientNew ? " (nuevo)" : ""}
            </label>
          )}
          {near && near.sampleCount > 0 && (
            <label className="inline-flex items-center gap-1.5 text-xs">
              <input type="checkbox" checked={useNear} onChange={(e) => setUseNear(e.target.checked)} />
              Incluir las frases parecidas{nearNew ? " (nuevo)" : ""}
            </label>
          )}
          <span className="text-xs text-muted-foreground">{retrainBlocker ?? "Crea un trabajo nuevo; este se queda como está para comparar."}</span>
        </div>
      </SectionCard>

      <GuideDialog
        open={guide != null}
        tab={guide ?? "positive"}
        onTab={setGuide}
        onClose={() => setGuide(null)}
        job={job}
        improve={improve}
      />

      <Dialog.Root open={confirm} onOpenChange={setConfirm}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[95vw] max-w-md -translate-x-1/2 -translate-y-1/2 space-y-3 rounded-lg border border-border bg-card p-5">
            <Dialog.Title className="text-lg font-semibold">Reentrenar con vuestras tomas</Dialog.Title>
            <Dialog.Description className="text-sm text-muted-foreground">
              Se crea un trabajo nuevo con la misma configuración que este, añadiendo «{positive?.name}» ({fmtInt(positive?.sampleCount ?? 0)} tomas)
              {includeNear ? `, «${near!.name}»` : ""}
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
    </div>
  )
}

const GUIDE_TABS: { id: ImproveKind; label: string; icon: typeof Mic }[] = [
  { id: "positive", label: "La palabra (A, B, F)", icon: Mic },
  { id: "near_miss", label: "Frases parecidas (D)", icon: Ban },
  { id: "ambient", label: "Ruido de la casa (E)", icon: Home },
]

/** La guía de grabación y los grabadores de los tres conjuntos de esta palabra. */
function GuideDialog({
  open,
  tab,
  onTab,
  onClose,
  job,
  improve,
}: {
  open: boolean
  tab: ImproveKind
  onTab: (t: ImproveKind) => void
  onClose: () => void
  job: WakewordJob
  improve: ImproveSets
}) {
  const set = tab === "positive" ? improve.positive : tab === "near_miss" ? improve.near : improve.ambient
  const [creating, setCreating] = useState(false)
  const choose = async (t: ImproveKind) => {
    setCreating(true)
    try {
      await improve.ensure(t)
      onTab(t)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo crear el conjunto")
    } finally {
      setCreating(false)
    }
  }
  return (
    <Dialog.Root open={open} onOpenChange={(o) => !o && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 max-h-[92vh] w-[96vw] max-w-3xl -translate-x-1/2 -translate-y-1/2 space-y-4 overflow-y-auto rounded-xl border border-border bg-card p-5" data-testid="ww-guide">
          <div className="flex items-start justify-between gap-2">
            <div>
              <Dialog.Title className="text-lg font-semibold">Guía de grabación de «{job.wakeWord}»</Dialog.Title>
              <Dialog.Description className="text-sm text-muted-foreground">
                Cada persona de la casa hace los bloques A, B y D. Mejor con el dispositivo remoto donde va a estar (es el micrófono que escuchará la
                palabra); si no, con el móvil o el ordenador.
              </Dialog.Description>
            </div>
            <Dialog.Close className="rounded p-1 text-muted-foreground hover:bg-muted" aria-label="Cerrar">
              <X size={16} />
            </Dialog.Close>
          </div>
          <ol className="grid gap-2 text-sm sm:grid-cols-2">
            <li className="rounded-md border border-border p-2.5"><strong>A · De cerca (1 m)</strong>: 10 veces variando el tono (normal, como pregunta, deprisa, cansado, llamando).</li>
            <li className="rounded-md border border-border p-2.5"><strong>B · De lejos (3 m)</strong>: 7 veces normal y 3 un poco más alto.</li>
            <li className="rounded-md border border-border p-2.5"><strong>D · Frases parecidas</strong>: cada una una vez, con naturalidad. Igual de importantes que A y B.</li>
            <li className="rounded-md border border-border p-2.5"><strong>E · Ruido de la casa</strong>: {AMBIENT_TARGET_MIN}–30 minutos de vida normal donde va a estar el aparato.</li>
            <li className="rounded-md border border-border p-2.5 text-muted-foreground"><strong>F · Susurrando</strong> (opcional): 5 veces.</li>
            <li className="flex items-start gap-1.5 rounded-md border border-border p-2.5 text-muted-foreground">
              <Zap size={14} className="mt-0.5 shrink-0 text-amber-300" />
              <span>
                <strong>No grabes la palabra seguida de una orden</strong> («{job.wakeWord}, enciende la luz»). El modelo se fija en el final de cada
                toma: con una orden detrás, aprendería «enciende la luz» en vez de la palabra. Para comprobar que funciona en una frase así, dila en
                «Probar» con un dispositivo remoto.
              </span>
            </li>
          </ol>
          <nav className="flex flex-wrap gap-1 border-b border-border" aria-label="Qué grabar">
            {GUIDE_TABS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                disabled={creating}
                onClick={() => void choose(id)}
                aria-current={tab === id ? "page" : undefined}
                className={`-mb-px inline-flex items-center gap-1.5 border-b-2 px-3 py-2 text-sm ${tab === id ? "border-primary font-semibold text-foreground" : "border-transparent text-muted-foreground hover:text-foreground"}`}
              >
                <Icon size={15} /> {label}
              </button>
            ))}
          </nav>
          {set ? (
            <SampleSetEditor key={set.id} set={set} kind={tab} onChanged={() => void improve.reload()} idPrefix="guide" reloadToken={improve.reloadToken} />
          ) : (
            <p className="flex items-center gap-1.5 text-sm text-muted-foreground"><Loader2 size={14} className="animate-spin" /> Preparando el conjunto…</p>
          )}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
