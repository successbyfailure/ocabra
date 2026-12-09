import { useCallback, useEffect, useMemo, useState } from "react"
import * as Dialog from "@radix-ui/react-dialog"
import { AlertTriangle, ArrowLeft, ArrowRight, Loader2, Rocket } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { TrainingOptions } from "@/types"
import type { WakewordConfig, WakewordJob, WakewordResources, WakewordSampleSet } from "@/types/wakeword"
import { clearDraft, loadDraft, saveDraft } from "../common/draft"
import { StepNegatives } from "./steps/StepNegatives"
import { StepPhrase } from "./steps/StepPhrase"
import { StepSamples } from "./steps/StepSamples"
import { StepTrain } from "./steps/StepTrain"
import { StepVoices } from "./steps/StepVoices"
import {
  LAST_WIZARD_STEP,
  buildConfig,
  defaultWizardState,
  stepBlocker,
  suggestNearMisses,
  wizardFromJob,
  type WizardState,
} from "./wakewordLogic"
import { Stepper, type StepProps } from "./wizardShared"

export { ChipInput } from "./wizardShared"

/** Borrador del asistente en sessionStorage (sobrevive a cambiar de pestaña o recargar). */
export const WIZARD_DRAFT_KEY = "ocabra.training.wakeword.wizard"

export interface WizardDraft {
  /** «new» o el id del trabajo que se mejora. */
  base: string
  state: WizardState
  step: number
  maxReached: number
  nearTouched: boolean
  savedAt: number
}

export function readWizardDraft(): WizardDraft | null {
  const d = loadDraft<WizardDraft>(WIZARD_DRAFT_KEY)
  return d && typeof d === "object" && d.state && typeof d.base === "string" ? d : null
}

interface Props {
  /** Trabajo del que se parte («Mejorar»): el asistente se rellena con su config. */
  baseJob?: WakewordJob | null
  onClose: () => void
  onCreated: (job: WakewordJob) => void
}

export function WakewordWizard({ baseJob, onClose, onCreated }: Props) {
  const baseKey = baseJob?.id ?? "new"
  const initial = useMemo(() => (baseJob ? wizardFromJob(baseJob) : defaultWizardState()), [baseJob])
  const [restored] = useState(() => {
    const d = readWizardDraft()
    return d && d.base === baseKey ? d : null
  })
  const [state, setState] = useState<WizardState>(() => restored?.state ?? initial)
  const [step, setStep] = useState(restored?.step ?? (baseJob ? 1 : 0))
  const [maxReached, setMaxReached] = useState(restored?.maxReached ?? (baseJob ? LAST_WIZARD_STEP : 0))
  const [nearTouched, setNearTouched] = useState(restored?.nearTouched ?? !!baseJob)
  const [resources, setResources] = useState<WakewordResources | null>(null)
  const [resourcesError, setResourcesError] = useState<string | null>(null)
  const [sets, setSets] = useState<WakewordSampleSet[]>([])
  const [options, setOptions] = useState<TrainingOptions | null>(null)
  const [busy, setBusy] = useState(false)
  const [confirmClose, setConfirmClose] = useState(false)
  // Solo cuenta como borrador lo que toca el usuario (no los valores por defecto que se rellenan solos).
  const [dirty, setDirty] = useState(!!restored)

  useEffect(() => {
    if (restored) toast.info("Borrador recuperado: sigues donde lo dejaste")
  }, [restored])

  // Guarda el borrador en cada cambio (solo si hay algo que guardar).
  useEffect(() => {
    if (!dirty) return
    saveDraft(WIZARD_DRAFT_KEY, { base: baseKey, state, step, maxReached, nearTouched, savedAt: Date.now() } satisfies WizardDraft)
  }, [dirty, baseKey, state, step, maxReached, nearTouched])

  const setConfig = useCallback((fn: (c: WakewordConfig) => WakewordConfig) => setState((s) => ({ ...s, config: fn(s.config) })), [])
  const userSetState: typeof setState = useCallback((v) => {
    setDirty(true)
    setState(v)
  }, [])
  const userSetConfig = useCallback((fn: (c: WakewordConfig) => WakewordConfig) => {
    setDirty(true)
    setConfig(fn)
  }, [setConfig])
  const setSources = useCallback(
    (patch: Partial<WakewordConfig["sources"]>) => userSetConfig((c) => ({ ...c, sources: { ...c.sources, ...patch } })),
    [userSetConfig],
  )

  useEffect(() => {
    let alive = true
    setResourcesError(null)
    api.training.wakeword
      .resources(state.language)
      .then((r) => alive && setResources(r))
      .catch((e: unknown) => alive && setResourcesError(e instanceof Error ? e.message : "No se pudo leer el catálogo"))
    return () => {
      alive = false
    }
  }, [state.language])

  const loadSets = useCallback(() => {
    api.training.wakeword.sampleSets
      .list()
      .then(setSets)
      .catch(() => setSets([]))
  }, [])

  useEffect(() => {
    loadSets()
    api.training
      .options()
      .then((o) => {
        setOptions(o)
        setState((s) => {
          if (s.gpu !== null || !o.gpus.length) return s
          // Por defecto la GPU con más memoria libre ahora mismo.
          const best = [...o.gpus].sort((a, b) => b.freeVramMb - a.freeVramMb)[0]
          return { ...s, gpu: best.index }
        })
      })
      .catch(() => setOptions(null))
  }, [loadSets])

  // Al cambiar el idioma o tener el catálogo, motores y corpus por defecto (si no se tocaron).
  useEffect(() => {
    if (!resources || baseJob) return
    setConfig((c) => {
      const clones = c.sources.clones
      if (clones.engines.length || clones.corpora.length) return c
      const corpora = resources.corpora.filter((x) => !x.language || x.language === state.language).map((x) => x.id)
      return {
        ...c,
        sources: {
          ...c.sources,
          clones: { ...clones, engines: resources.cloneEngines.map((e) => e.modelId), corpora, enabled: corpora.length > 0 && resources.cloneEngines.length > 0 },
          libritts: { ...c.sources.libritts, enabled: c.sources.libritts.enabled && resources.libritts.available },
        },
      }
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resources])

  const setWakeWord = (wakeWord: string) =>
    userSetState((s) => ({
      ...s,
      wakeWord,
      config: nearTouched ? s.config : { ...s.config, adversarial_phrases: suggestNearMisses(wakeWord) },
    }))

  const blocker = stepBlocker(step, state)
  const go = (target: number) => {
    if (target > step) {
      for (let i = step; i < target; i++) {
        const why = stepBlocker(i, state)
        if (why) {
          toast.error(why)
          setStep(i)
          return
        }
      }
    }
    setStep(target)
    setMaxReached((m) => Math.max(m, target))
  }

  const userSamples = sets
    .filter((s) => s.kind === "positive" && state.config.sources.user_sets.includes(s.id))
    .reduce((a, s) => a + s.sampleCount, 0)

  const close = () => (dirty ? setConfirmClose(true) : onClose())
  const discard = () => {
    clearDraft(WIZARD_DRAFT_KEY)
    setConfirmClose(false)
    onClose()
  }

  const submit = async () => {
    for (let i = 0; i <= LAST_WIZARD_STEP; i++) {
      const why = stepBlocker(i, state)
      if (why) {
        toast.error(why)
        setStep(i)
        return
      }
    }
    setBusy(true)
    try {
      const config = buildConfig(state)
      const job = baseJob
        ? await api.training.wakeword.jobs.iterate(baseJob.id, { config, name: state.name.trim() || null, gpu: state.gpu })
        : await api.training.wakeword.jobs.create({
            name: state.name.trim() || null,
            wake_word: state.wakeWord.trim(),
            language: state.language,
            config,
            gpu: state.gpu,
          })
      clearDraft(WIZARD_DRAFT_KEY)
      toast.success("Palabra de activación en cola")
      onCreated(job)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo lanzar el entrenamiento")
    } finally {
      setBusy(false)
    }
  }

  const props: StepProps = { state, setState: userSetState, setConfig: userSetConfig, setSources, resources, sets, loadSets, options }

  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4" data-testid="wakeword-wizard">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold">{baseJob ? `Mejorar «${baseJob.wakeWord}»` : "Nueva palabra de activación"}</h2>
          <p className="text-sm text-muted-foreground">
            Un modelo microWakeWord para ESPHome (~60 KB). Lo que más decide su calidad es la variedad de voces.
          </p>
        </div>
        <button type="button" onClick={close} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
          Cerrar
        </button>
      </div>

      <Stepper step={step} maxReachable={maxReached} onGo={go} />

      {resourcesError && (
        <p className="flex items-start gap-1.5 rounded-md bg-red-500/10 p-2 text-xs text-red-200">
          <AlertTriangle size={13} className="mt-0.5 shrink-0" /> Catálogo de recursos no disponible: {resourcesError}
        </p>
      )}

      {step === 0 && <StepPhrase {...props} setWakeWord={setWakeWord} onNearTouched={() => setNearTouched(true)} />}
      {step === 1 && <StepVoices {...props} userSamples={userSamples} />}
      {step === 2 && <StepNegatives {...props} />}
      {step === 3 && <StepSamples {...props} />}
      {step === 4 && <StepTrain {...props} userSamples={userSamples} baseJob={baseJob ?? null} />}

      <div className="flex items-center justify-between gap-2 border-t border-border pt-3">
        <button
          type="button"
          onClick={() => (step === 0 ? close() : go(step - 1))}
          className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-sm hover:bg-muted"
        >
          <ArrowLeft size={14} /> {step === 0 ? "Cancelar" : "Atrás"}
        </button>
        {blocker && <span className="text-xs text-muted-foreground">{blocker}</span>}
        {step < LAST_WIZARD_STEP ? (
          <button
            type="button"
            disabled={!!blocker}
            onClick={() => go(step + 1)}
            className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50"
          >
            Siguiente <ArrowRight size={14} />
          </button>
        ) : (
          <button
            type="button"
            disabled={busy}
            onClick={() => void submit()}
            className="inline-flex items-center gap-1.5 rounded-md bg-primary px-4 py-1.5 text-sm font-medium text-primary-foreground disabled:opacity-50"
          >
            {busy ? <Loader2 size={14} className="animate-spin" /> : <Rocket size={14} />} Entrenar
          </button>
        )}
      </div>

      <Dialog.Root open={confirmClose} onOpenChange={setConfirmClose}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[95vw] max-w-sm -translate-x-1/2 -translate-y-1/2 rounded-lg border border-border bg-card p-5">
            <Dialog.Title className="text-lg font-semibold">¿Salir del asistente?</Dialog.Title>
            <Dialog.Description className="mt-1 text-sm text-muted-foreground">
              Hay cambios sin lanzar. Puedes guardarlos como borrador (se recupera al volver a abrir el asistente en esta
              pestaña del navegador) o descartarlos. Tus grabaciones ya subidas no se pierden.
            </Dialog.Description>
            <div className="mt-4 flex flex-wrap justify-end gap-2">
              <Dialog.Close className="rounded-md border border-border px-3 py-2 text-sm hover:bg-muted">Seguir editando</Dialog.Close>
              <button type="button" onClick={discard} className="rounded-md border border-red-500/40 px-3 py-2 text-sm text-red-200 hover:bg-red-500/20">
                Descartar
              </button>
              <button
                type="button"
                onClick={() => {
                  setConfirmClose(false)
                  onClose()
                }}
                className="rounded-md bg-primary px-3 py-2 text-sm text-primary-foreground"
              >
                Guardar borrador y salir
              </button>
            </div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </div>
  )
}
