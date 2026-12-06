import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import { AlertTriangle, ArrowLeft, ArrowRight, Check, Info, Loader2, Rocket, X } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { StyledSelect } from "@/components/common/StyledSelect"
import type { TrainingOptions } from "@/types"
import type { WakewordConfig, WakewordJob, WakewordPreviewRequest, WakewordResources, WakewordSampleSet } from "@/types/wakeword"
import { PreviewStrip } from "./PreviewStrip"
import { SampleSetPanel } from "./SampleSetPanel"
import { LANGUAGES, LicenseBadge, formatBytes, languageLabel, pct } from "./wakewordFormat"
import {
  LAST_WIZARD_STEP,
  PRESETS,
  TARGET_FAPH,
  WIZARD_STEPS,
  buildConfig,
  defaultWizardState,
  estimateMinutes,
  estimateSamples,
  formatMinutes,
  phraseWarnings,
  stepBlocker,
  suggestNearMisses,
  wizardFromJob,
  type WizardState,
} from "./wakewordLogic"

const input = "w-full rounded-md border border-border bg-background px-2 py-1.5 text-sm"
const label = "mb-1 block text-xs font-medium text-muted-foreground"
const card = "space-y-3 rounded-lg border border-border p-3"

function num(value: string, fallback: number): number {
  const n = Number(value)
  return Number.isFinite(n) ? n : fallback
}

// ── Piezas comunes ────────────────────────────────────────────────────────────

/** Lista editable de frases como chips (Enter o coma para añadir). */
export function ChipInput({
  values,
  onChange,
  placeholder,
  ariaLabel,
}: {
  values: string[]
  onChange: (values: string[]) => void
  placeholder: string
  ariaLabel: string
}) {
  const [draft, setDraft] = useState("")
  const add = () => {
    const v = draft.trim().replace(/,$/, "").trim()
    if (v && !values.includes(v)) onChange([...values, v])
    setDraft("")
  }
  return (
    <div className="flex flex-wrap items-center gap-1.5 rounded-md border border-border bg-background px-2 py-1.5">
      {values.map((v) => (
        <span key={v} className="inline-flex items-center gap-1 rounded bg-muted px-1.5 py-0.5 text-xs">
          {v}
          <button type="button" aria-label={`Quitar ${v}`} onClick={() => onChange(values.filter((x) => x !== v))} className="text-muted-foreground hover:text-foreground">
            <X size={11} />
          </button>
        </span>
      ))}
      <input
        aria-label={ariaLabel}
        className="min-w-32 flex-1 bg-transparent text-sm outline-none"
        value={draft}
        placeholder={placeholder}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={add}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === ",") {
            e.preventDefault()
            add()
          } else if (e.key === "Backspace" && !draft && values.length) {
            onChange(values.slice(0, -1))
          }
        }}
      />
    </div>
  )
}

function Toggle({ checked, onChange, children }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode }) {
  return (
    <label className="flex items-start gap-2 text-sm">
      <input type="checkbox" className="mt-1" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>{children}</span>
    </label>
  )
}

function Stepper({ step, maxReachable, onGo }: { step: number; maxReachable: number; onGo: (i: number) => void }) {
  return (
    <ol className="flex flex-wrap items-center gap-1" aria-label="Pasos">
      {WIZARD_STEPS.map((name, i) => {
        const reachable = i <= maxReachable && i <= LAST_WIZARD_STEP
        const state = i === step ? "current" : i < step ? "done" : "todo"
        return (
          <li key={name} className="flex items-center gap-1">
            <button
              type="button"
              disabled={!reachable}
              aria-current={i === step ? "step" : undefined}
              onClick={() => onGo(i)}
              title={i > LAST_WIZARD_STEP ? "Aparece al lanzar el entrenamiento" : undefined}
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs disabled:cursor-not-allowed disabled:opacity-50 ${
                state === "current" ? "bg-primary text-primary-foreground" : state === "done" ? "bg-primary/15 text-foreground" : "bg-muted text-muted-foreground"
              }`}
            >
              <span className="flex h-4 w-4 items-center justify-center rounded-full bg-black/20 text-[10px]">
                {state === "done" ? <Check size={10} /> : i + 1}
              </span>
              {name}
            </button>
            {i < WIZARD_STEPS.length - 1 && <span className="text-muted-foreground">›</span>}
          </li>
        )
      })}
    </ol>
  )
}

// ── Asistente ─────────────────────────────────────────────────────────────────

interface Props {
  /** Trabajo del que se parte («Mejorar»): el asistente se rellena con su config. */
  baseJob?: WakewordJob | null
  onClose: () => void
  onCreated: (job: WakewordJob) => void
}

export function WakewordWizard({ baseJob, onClose, onCreated }: Props) {
  const [state, setState] = useState<WizardState>(() => (baseJob ? wizardFromJob(baseJob) : defaultWizardState()))
  const [step, setStep] = useState(baseJob ? 1 : 0)
  const [maxReached, setMaxReached] = useState(baseJob ? LAST_WIZARD_STEP : 0)
  const [nearTouched, setNearTouched] = useState(!!baseJob)
  const [resources, setResources] = useState<WakewordResources | null>(null)
  const [resourcesError, setResourcesError] = useState<string | null>(null)
  const [sets, setSets] = useState<WakewordSampleSet[]>([])
  const [options, setOptions] = useState<TrainingOptions | null>(null)
  const [busy, setBusy] = useState(false)

  const cfg = state.config
  const setConfig = (fn: (c: WakewordConfig) => WakewordConfig) => setState((s) => ({ ...s, config: fn(s.config) }))
  const setSources = (patch: Partial<WakewordConfig["sources"]>) => setConfig((c) => ({ ...c, sources: { ...c.sources, ...patch } }))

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
          // Por defecto la GPU más pequeña: el entrenador usa ~4 GB.
          const smallest = [...o.gpus].sort((a, b) => a.totalVramMb - b.totalVramMb)[0]
          return { ...s, gpu: smallest.index }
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
    setState((s) => ({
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

  const positiveSets = sets.filter((s) => s.kind === "positive")
  const userSamples = positiveSets.filter((s) => cfg.sources.user_sets.includes(s.id)).reduce((a, s) => a + s.sampleCount, 0)
  const estimate = estimateSamples(cfg, resources, userSamples)
  const [minMinutes, maxMinutes] = estimateMinutes(PRESETS.find((p) => p.id === cfg.train.preset)?.steps ?? 25_000)

  const previewBase = { phrase: state.wakeWord.trim(), language: state.language }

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
      toast.success("Palabra de activación en cola")
      onCreated(job)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo lanzar el entrenamiento")
    } finally {
      setBusy(false)
    }
  }

  const languages = useMemo(() => {
    const extra = (resources?.languages ?? []).filter((c) => !LANGUAGES.some((l) => l.code === c)).map((c) => ({ code: c, label: c }))
    return [...LANGUAGES, ...extra]
  }, [resources])

  return (
    <div className="space-y-4 rounded-lg border border-border bg-card p-4" data-testid="wakeword-wizard">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold">{baseJob ? `Mejorar «${baseJob.wakeWord}»` : "Nueva palabra de activación"}</h2>
          <p className="text-sm text-muted-foreground">
            Un modelo microWakeWord para ESPHome (~60 KB). Lo que más decide su calidad es la variedad de voces.
          </p>
        </div>
        <button type="button" onClick={onClose} className="rounded-md border border-border px-2 py-1 text-xs hover:bg-muted">
          Cerrar
        </button>
      </div>

      <Stepper step={step} maxReachable={maxReached} onGo={go} />

      {resourcesError && (
        <p className="flex items-start gap-1.5 rounded-md bg-red-500/10 p-2 text-xs text-red-200">
          <AlertTriangle size={13} className="mt-0.5 shrink-0" /> Catálogo de recursos no disponible: {resourcesError}
        </p>
      )}

      {/* 1 · Palabra */}
      {step === 0 && (
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="space-y-3">
            <div>
              <label className={label} htmlFor="ww-phrase">Palabra o frase de activación</label>
              <input id="ww-phrase" className={`${input} text-base`} value={state.wakeWord} onChange={(e) => setWakeWord(e.target.value)} placeholder="oye cabra" autoFocus />
            </div>
            {phraseWarnings(state.wakeWord).map((w) => (
              <p key={w} className="flex items-start gap-1.5 text-xs text-amber-300">
                <AlertTriangle size={13} className="mt-0.5 shrink-0" /> {w}
              </p>
            ))}
            <div>
              <label className={label}>Idioma</label>
              <StyledSelect
                value={state.language}
                onValueChange={(language) => setState((s) => ({ ...s, language }))}
                options={languages.map((l) => ({ value: l.code, label: l.code === "es" ? l.label : `${l.label} (experimental)` }))}
              />
              {state.language !== "es" && (
                <p className="mt-1 text-xs text-muted-foreground">Solo el español está probado; en otros idiomas hay menos voces y corpus.</p>
              )}
            </div>
            <PreviewStrip
              label="Escuchar"
              disabled={!state.wakeWord.trim()}
              requests={() => {
                // Piper sin «voice»: el backend usa las voces Piper instaladas en oCabra.
                const reqs: WakewordPreviewRequest[] = [{ ...previewBase, source: "piper", count: 2 }]
                const engine = resources?.cloneEngines[0]
                if (engine) reqs.push({ ...previewBase, source: "clone", engine: engine.modelId, count: 2 })
                return reqs
              }}
            />
          </div>
          <div className="space-y-3">
            <div>
              <label className={label}>Variantes de pronunciación</label>
              <ChipInput
                ariaLabel="Añadir variante"
                values={state.variants}
                onChange={(variants) => setState((s) => ({ ...s, variants }))}
                placeholder="oshe cabra"
              />
              <p className="mt-1 text-xs text-muted-foreground">
                Cómo la dice la gente de verdad (seseo, «oshe», sin la «e»…). Las voces sintéticas las leerán también.
              </p>
            </div>
            <div>
              <label className={label}>Casi palabras (no deben activarlo)</label>
              <ChipInput
                ariaLabel="Añadir casi palabra"
                values={cfg.adversarial_phrases}
                onChange={(adversarial_phrases) => {
                  setNearTouched(true)
                  setConfig((c) => ({ ...c, adversarial_phrases }))
                }}
                placeholder="oye cobra"
              />
              <p className="mt-1 text-xs text-muted-foreground">Sugeridas a partir de la frase; añade las que se parezcan y digáis en casa.</p>
            </div>
          </div>
        </div>
      )}

      {/* 2 · Voces sintéticas */}
      {step === 1 && (
        <div className="space-y-3">
          <div className={card}>
            <Toggle checked={cfg.sources.piper.enabled} onChange={(enabled) => setSources({ piper: { ...cfg.sources.piper, enabled } })}>
              <span className="font-medium">Voces Piper ({languageLabel(state.language)})</span>
              <span className="block text-xs text-muted-foreground">
                Voces de síntesis del idioma; las que suenan mal ya están fuera. «Escuchar» usa las voces Piper instaladas en
                oCabra, que pueden no ser las mismas.
              </span>
            </Toggle>
            {cfg.sources.piper.enabled && (
              <>
                <div className="flex flex-wrap items-end gap-3">
                  <div className="w-36">
                    <label className={label} htmlFor="ww-piper-count">Muestras</label>
                    <input id="ww-piper-count" type="number" min={0} step={500} className={input} value={cfg.sources.piper.count}
                      onChange={(e) => setSources({ piper: { ...cfg.sources.piper, count: num(e.target.value, 3000) } })} />
                  </div>
                  <PreviewStrip label="Generar y escuchar 6" disabled={!state.wakeWord.trim()}
                    requests={() => [{ ...previewBase, source: "piper", count: 6 }]} />
                </div>
                <div className="grid max-h-48 gap-1 overflow-y-auto sm:grid-cols-2 lg:grid-cols-3">
                  {(resources?.piperVoices ?? []).map((v) => {
                    const all = cfg.sources.piper.voices === "all"
                    const checked = all || (cfg.sources.piper.voices as string[]).includes(v.id)
                    return (
                      <label key={v.id} className="flex items-center gap-2 text-xs">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => {
                            const current = all ? (resources?.piperVoices ?? []).map((x) => x.id) : (cfg.sources.piper.voices as string[])
                            const next = checked ? current.filter((id) => id !== v.id) : [...current, v.id]
                            const voices = next.length === (resources?.piperVoices.length ?? -1) ? "all" : next
                            setSources({ piper: { ...cfg.sources.piper, voices } })
                          }}
                        />
                        <span className="truncate">{v.name}</span>
                        {v.quality && <span className="text-muted-foreground">{v.quality}</span>}
                        {v.speakers && v.speakers > 1 && <span className="text-muted-foreground">{v.speakers} voces</span>}
                      </label>
                    )
                  })}
                  {resources && !resources.piperVoices.length && <p className="text-xs text-muted-foreground">No hay voces Piper para este idioma.</p>}
                </div>
              </>
            )}
          </div>

          <div className={card}>
            <Toggle
              checked={cfg.sources.libritts.enabled}
              onChange={(enabled) => setSources({ libritts: { ...cfg.sources.libritts, enabled } })}
            >
              <span className="font-medium">LibriTTS (cientos de voces)</span>
              <span className="block text-xs text-muted-foreground">
                Inglés con fonemas adaptados: aporta variedad de timbres aunque el acento no sea el tuyo. No se puede escuchar
                antes: se genera dentro del entrenador.
                {resources && !resources.libritts.available ? " No disponible en este nodo." : ""}
                {resources?.libritts.note ? ` ${resources.libritts.note}` : ""}
              </span>
            </Toggle>
            {cfg.sources.libritts.enabled && (
              <div className="w-36">
                <label className={label} htmlFor="ww-libri-count">Muestras</label>
                <input id="ww-libri-count" type="number" min={0} step={500} className={input} value={cfg.sources.libritts.count}
                  onChange={(e) => setSources({ libritts: { ...cfg.sources.libritts, count: num(e.target.value, 3000) } })} />
              </div>
            )}
          </div>

          <div className={card}>
            <Toggle checked={cfg.sources.clones.enabled} onChange={(enabled) => setSources({ clones: { ...cfg.sources.clones, enabled } })}>
              <span className="font-medium">Locutores clonados</span>
              <span className="block text-xs text-muted-foreground">
                Voces reales de corpus abiertos clonadas con los modelos TTS de oCabra: lo que más mejora el acierto con gente
                que el modelo no ha oído.
              </span>
            </Toggle>
            {cfg.sources.clones.enabled && (
              <div className="grid gap-3 lg:grid-cols-2">
                <div>
                  <p className={label}>Motores (modelos TTS instalados)</p>
                  {(resources?.cloneEngines ?? []).map((e) => (
                    <div key={e.modelId} className="flex flex-wrap items-center gap-2 py-0.5">
                      <label className="flex items-center gap-2 text-xs">
                        <input
                          type="checkbox"
                          checked={cfg.sources.clones.engines.includes(e.modelId)}
                          onChange={(ev) =>
                            setSources({
                              clones: {
                                ...cfg.sources.clones,
                                engines: ev.target.checked ? [...cfg.sources.clones.engines, e.modelId] : cfg.sources.clones.engines.filter((x) => x !== e.modelId),
                              },
                            })
                          }
                        />
                        {e.name}
                      </label>
                      <PreviewStrip label="Generar y escuchar 6" disabled={!state.wakeWord.trim()}
                        requests={() => [{ ...previewBase, source: "clone", engine: e.modelId, corpus: cfg.sources.clones.corpora[0], count: 6 }]} />
                    </div>
                  ))}
                  {resources && !resources.cloneEngines.length && (
                    <p className="text-xs text-amber-300">No hay modelos de clonación instalados (Qwen3-TTS Base o Chatterbox multilingüe).</p>
                  )}
                </div>
                <div>
                  <p className={label}>Corpus de locutores</p>
                  {(resources?.corpora ?? []).map((c) => (
                    <label key={c.id} className="flex flex-wrap items-center gap-2 py-0.5 text-xs">
                      <input
                        type="checkbox"
                        checked={cfg.sources.clones.corpora.includes(c.id)}
                        onChange={(ev) =>
                          setSources({
                            clones: {
                              ...cfg.sources.clones,
                              corpora: ev.target.checked ? [...cfg.sources.clones.corpora, c.id] : cfg.sources.clones.corpora.filter((x) => x !== c.id),
                            },
                          })
                        }
                      />
                      <span>{c.name}</span>
                      {c.accent && <span className="rounded bg-muted px-1.5 py-0.5">{c.accent}</span>}
                      {c.speakers != null && <span className="text-muted-foreground">{c.speakers} locutores</span>}
                      <LicenseBadge license={c.license} />
                    </label>
                  ))}
                </div>
                <div className="flex flex-wrap gap-3 lg:col-span-2">
                  <div className="w-40">
                    <label className={label} htmlFor="ww-per-speaker">Muestras por locutor</label>
                    <input id="ww-per-speaker" type="number" min={1} className={input} value={cfg.sources.clones.per_speaker}
                      onChange={(e) => setSources({ clones: { ...cfg.sources.clones, per_speaker: num(e.target.value, 20) } })} />
                  </div>
                  <div className="w-48">
                    <label className={label} htmlFor="ww-holdout">Locutores reservados para la prueba</label>
                    <input id="ww-holdout" type="number" min={0} max={0.5} step={0.05} className={input} value={cfg.sources.clones.holdout_share}
                      onChange={(e) => setSources({ clones: { ...cfg.sources.clones, holdout_share: num(e.target.value, 0.15) } })} />
                    <p className="mt-0.5 text-[11px] text-muted-foreground">{pct(cfg.sources.clones.holdout_share)} no se usan al entrenar</p>
                  </div>
                </div>
              </div>
            )}
          </div>

          <p className="text-sm" data-testid="ww-estimate">
            Muestras estimadas: <strong>{estimate.total.toLocaleString()}</strong>
            <span className="text-muted-foreground">
              {" "}(Piper {estimate.piper.toLocaleString()} · LibriTTS {estimate.libritts.toLocaleString()} · clones{" "}
              {estimate.clones.toLocaleString()} · tuyas {estimate.user.toLocaleString()})
              {cfg.stt_filter ? "; el filtro STT descartará las ininteligibles (~25 % de Piper/LibriTTS)" : ""}
            </span>
          </p>
        </div>
      )}

      {/* 3 · Tus muestras */}
      {step === 2 && (
        <div className="space-y-4">
          <p className="flex items-start gap-1.5 rounded-md bg-primary/10 p-2 text-sm">
            <Info size={15} className="mt-0.5 shrink-0 text-primary" />
            Recomendado: entre 50 y 200 tomas de varias personas de la casa. Una parte se reserva para medir el acierto con
            vuestras voces reales.
          </p>
          <div className="grid gap-4 xl:grid-cols-2">
            <div className={card}>
              <h3 className="font-medium">Tus grabaciones de «{state.wakeWord || "la palabra"}»</h3>
              <SampleSetPanel
                kind="positive"
                language={state.language}
                phrase={state.wakeWord.trim()}
                sets={sets}
                selected={cfg.sources.user_sets}
                onSelectedChange={(user_sets) => setSources({ user_sets })}
                onSetsChanged={loadSets}
              />
              <div className="w-56">
                <label className={label} htmlFor="ww-user-holdout">Parte reservada para la prueba</label>
                <input id="ww-user-holdout" type="number" min={0} max={0.8} step={0.05} className={input} value={cfg.sources.user_holdout_share}
                  onChange={(e) => setSources({ user_holdout_share: num(e.target.value, 0.3) })} />
              </div>
            </div>
            <div className={card}>
              <h3 className="font-medium">Audio de la casa (sin la palabra)</h3>
              <p className="text-xs text-muted-foreground">
                Para medir falsas activaciones: minutos de conversación, tele o cocina grabados donde va a estar el aparato. Se
                usan como negativos y para calcular cuántas veces por hora se activaría sin querer.
              </p>
              <SampleSetPanel
                kind="ambient"
                language={state.language}
                phrase=""
                sets={sets}
                selected={cfg.negatives.ambient_sets}
                onSelectedChange={(ambient_sets) => setConfig((c) => ({ ...c, negatives: { ...c.negatives, ambient_sets } }))}
                onSetsChanged={loadSets}
              />
            </div>
          </div>
        </div>
      )}

      {/* 4 · Negativos y ruido */}
      {step === 3 && (
        <div className="space-y-3">
          <div className={card}>
            <Toggle checked={cfg.negatives.official} onChange={(official) => setConfig((c) => ({ ...c, negatives: { ...c.negatives, official } }))}>
              <span className="font-medium">Negativos oficiales de microWakeWord</span>
              <span className="block text-xs text-muted-foreground">Habla, fiestas y ruido ya procesados (~18 GB, se descargan una vez).</span>
            </Toggle>
            <Toggle checked={cfg.negatives.speech_language} onChange={(speech_language) => setConfig((c) => ({ ...c, negatives: { ...c.negatives, speech_language } }))}>
              <span className="font-medium">Habla en {languageLabel(state.language).toLowerCase()}</span>
              <span className="block text-xs text-muted-foreground">Frases reales del idioma que no deben activarlo; también sirven para medir FA/h.</span>
            </Toggle>
            <p className="text-xs text-muted-foreground">
              Audio de la casa seleccionado: {cfg.negatives.ambient_sets.length} conjunto{cfg.negatives.ambient_sets.length === 1 ? "" : "s"} ·
              casi palabras: {cfg.adversarial_phrases.length}
            </p>
          </div>

          {(resources?.library ?? []).some((i) => i.nonCommercial) && (
            <p className="flex items-start gap-1.5 rounded-md bg-amber-500/10 p-2 text-xs text-amber-200">
              <AlertTriangle size={13} className="mt-0.5 shrink-0" />
              Algunos conjuntos son de uso no comercial (CC BY-NC o de investigación): un modelo entrenado con ellos no debería
              venderse ni integrarse en un producto comercial.
            </p>
          )}

          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full text-xs">
              <thead className="bg-muted/30 text-left text-muted-foreground">
                <tr>
                  <th className="px-2 py-1.5">Conjunto</th>
                  <th className="px-2 py-1.5">Uso</th>
                  <th className="px-2 py-1.5">Tamaño</th>
                  <th className="px-2 py-1.5">Descargado</th>
                  <th className="px-2 py-1.5">Licencia</th>
                </tr>
              </thead>
              <tbody>
                {(resources?.library ?? []).map((item) => (
                  <tr key={`${item.kind}-${item.id}`} className="border-t border-border">
                    <td className="px-2 py-1.5">
                      {item.name}
                      {item.description && <span className="block text-muted-foreground">{item.description}</span>}
                    </td>
                    <td className="px-2 py-1.5 text-muted-foreground">{item.kind ?? "—"}</td>
                    <td className="px-2 py-1.5">{formatBytes(item.sizeBytes)}</td>
                    <td className="px-2 py-1.5">{item.cached == null ? "—" : item.cached ? "Sí" : "Se descargará"}</td>
                    <td className="px-2 py-1.5">
                      <LicenseBadge license={item.license} nonCommercial={item.nonCommercial} />
                      {item.nonCommercial && <span className="ml-1 text-amber-300">no comercial</span>}
                    </td>
                  </tr>
                ))}
                {resources && !resources.library.length && (
                  <tr>
                    <td colSpan={5} className="px-2 py-3 text-center text-muted-foreground">El catálogo no lista negativos.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 5 · Entrenar */}
      {step === 4 && (
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="space-y-3">
            <div>
              <label className={label} htmlFor="ww-name">Nombre (opcional)</label>
              <input id="ww-name" className={input} value={state.name} onChange={(e) => setState((s) => ({ ...s, name: e.target.value }))}
                placeholder={`${state.wakeWord || "palabra"} v1`} />
            </div>
            <div>
              <label className={label}>GPU</label>
              <StyledSelect
                value={state.gpu === null ? "" : String(state.gpu)}
                onValueChange={(v) => setState((s) => ({ ...s, gpu: v === "" ? null : Number(v) }))}
                placeholder={options ? "Sin GPU disponible" : "Cargando…"}
                options={(options?.gpus ?? []).map((g) => ({
                  value: String(g.index),
                  label: `GPU ${g.index} · ${g.name} · ${(g.freeVramMb / 1024).toFixed(0)}/${(g.totalVramMb / 1024).toFixed(0)} GB libres`,
                }))}
              />
              <p className="mt-1 text-xs text-muted-foreground">Usa unos 4 GB de la tarjeta; el resto sigue disponible para servir modelos.</p>
            </div>
            <div>
              <p className={label}>Perfil</p>
              <div className="grid grid-cols-3 gap-2">
                {PRESETS.map((p) => {
                  const [a, b] = estimateMinutes(p.steps)
                  return (
                    <button
                      key={p.id}
                      type="button"
                      aria-pressed={cfg.train.preset === p.id}
                      onClick={() => setConfig((c) => ({ ...c, train: { ...c.train, preset: p.id, steps: p.steps } }))}
                      className={`rounded-md border px-2 py-2 text-left text-xs ${cfg.train.preset === p.id ? "border-primary bg-primary/10" : "border-border hover:bg-muted"}`}
                    >
                      <span className="block text-sm font-medium">{p.label}</span>
                      {(p.steps / 1000).toFixed(0)}k pasos · {p.hint}
                      <span className="block text-muted-foreground">~{formatMinutes(a)}–{formatMinutes(b)}</span>
                    </button>
                  )
                })}
              </div>
              <p className="mt-1 text-[11px] text-muted-foreground">
                Estimación: ~280 pasos/min en una RTX 3060 más 20–40 min de preparación (más si hay que descargar recursos).
              </p>
            </div>
            <div>
              <p className={label}>Meta de falsas activaciones por hora</p>
              <div className="flex gap-2">
                {TARGET_FAPH.map((t) => (
                  <button
                    key={t}
                    type="button"
                    aria-pressed={cfg.target_faph === t}
                    onClick={() => setConfig((c) => ({ ...c, target_faph: t }))}
                    className={`rounded-md border px-3 py-1.5 text-sm ${cfg.target_faph === t ? "border-primary bg-primary/10" : "border-border hover:bg-muted"}`}
                  >
                    {t.toLocaleString()}/h
                  </button>
                ))}
              </div>
              <p className="mt-1 text-[11px] text-muted-foreground">El umbral se elige para cumplirla con el máximo acierto posible.</p>
            </div>
            <Toggle checked={cfg.stt_filter} onChange={(stt_filter) => setConfig((c) => ({ ...c, stt_filter }))}>
              Filtrar con el STT de oCabra
              <span className="block text-xs text-muted-foreground">Descarta las muestras sintéticas que no se entienden.</span>
            </Toggle>
          </div>

          <div className="space-y-2 rounded-lg border border-border bg-muted/20 p-3 text-sm" data-testid="ww-summary">
            <h3 className="font-medium">Resumen</h3>
            <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
              <dt className="text-muted-foreground">Palabra</dt>
              <dd>«{state.wakeWord}» · {languageLabel(state.language)}</dd>
              <dt className="text-muted-foreground">Variantes</dt>
              <dd>{state.variants.length ? state.variants.join(", ") : "—"}</dd>
              <dt className="text-muted-foreground">Casi palabras</dt>
              <dd>{cfg.adversarial_phrases.length ? cfg.adversarial_phrases.join(", ") : "—"}</dd>
              <dt className="text-muted-foreground">Piper</dt>
              <dd>{cfg.sources.piper.enabled ? `${cfg.sources.piper.count.toLocaleString()} muestras · ${cfg.sources.piper.voices === "all" ? "todas las voces" : `${cfg.sources.piper.voices.length} voces`}` : "no"}</dd>
              <dt className="text-muted-foreground">LibriTTS</dt>
              <dd>{cfg.sources.libritts.enabled ? `${cfg.sources.libritts.count.toLocaleString()} muestras` : "no"}</dd>
              <dt className="text-muted-foreground">Clones</dt>
              <dd>
                {cfg.sources.clones.enabled
                  ? `${estimate.clones.toLocaleString()} muestras · ${cfg.sources.clones.engines.length} motor(es) · ${cfg.sources.clones.corpora.join(", ") || "sin corpus"}`
                  : "no"}
              </dd>
              <dt className="text-muted-foreground">Tus muestras</dt>
              <dd>{cfg.sources.user_sets.length} conjunto(s) · {userSamples} tomas</dd>
              <dt className="text-muted-foreground">Negativos</dt>
              <dd>
                {[cfg.negatives.official && "oficiales", cfg.negatives.speech_language && "habla del idioma", cfg.negatives.ambient_sets.length && `${cfg.negatives.ambient_sets.length} de la casa`]
                  .filter(Boolean)
                  .join(" · ") || "solo casi palabras"}
              </dd>
              <dt className="text-muted-foreground">Entrenamiento</dt>
              <dd>
                {PRESETS.find((p) => p.id === cfg.train.preset)?.label} ({(PRESETS.find((p) => p.id === cfg.train.preset)?.steps ?? 0).toLocaleString()} pasos) ·
                meta {cfg.target_faph}/h · filtro STT {cfg.stt_filter ? "sí" : "no"}
              </dd>
              <dt className="text-muted-foreground">Total</dt>
              <dd>
                ~{estimate.total.toLocaleString()} positivos · ~{formatMinutes(minMinutes)}–{formatMinutes(maxMinutes)}
              </dd>
            </dl>
          </div>
        </div>
      )}

      <div className="flex items-center justify-between gap-2 border-t border-border pt-3">
        <button
          type="button"
          onClick={() => (step === 0 ? onClose() : go(step - 1))}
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
    </div>
  )
}
