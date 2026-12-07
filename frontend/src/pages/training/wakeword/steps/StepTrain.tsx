import { useEffect, useState } from "react"
import { Loader2 } from "lucide-react"
import { api } from "@/api/client"
import type { WakewordEstimate, WakewordGpuPolicy, WakewordJob } from "@/types/wakeword"
import { Field, Hint, Toggle, inputCls, labelCls } from "../../common/fields"
import { formatSeconds } from "../../common/format"
import { GpuPicker } from "../../common/GpuPicker"
import { languageLabel } from "../wakewordFormat"
import {
  PRESETS,
  TARGET_FAPH,
  buildConfig,
  estimateBasisText,
  estimateMinutes,
  estimateSamples,
  estimateStageLabel,
  formatMinutes,
} from "../wakewordLogic"
import type { StepProps } from "../wizardShared"

/** Memoria que reserva el entrenador (TF con tope ~7 GB). */
export const TRAIN_VRAM_GIB = 7

const POLICIES: { id: WakewordGpuPolicy; label: string; hint: string }[] = [
  { id: "free_only", label: "Esperar a que haya hueco", hint: "No descarga ningún modelo: si la GPU no tiene ~7 GB libres, espera (y lo verás en el progreso). Recomendado." },
  { id: "make_room", label: "Hacer sitio", hint: "Descarga los modelos que estorben en esa GPU para empezar ya; quien los esté usando notará un corte." },
]

/** Estimación del backend con los ritmos medidos (se vuelve a pedir al cambiar la configuración). */
function useEstimate(props: StepProps): { estimate: WakewordEstimate | null; loading: boolean; failed: boolean } {
  const [estimate, setEstimate] = useState<WakewordEstimate | null>(null)
  const [loading, setLoading] = useState(false)
  const [failed, setFailed] = useState(false)
  const config = buildConfig(props.state)
  const key = JSON.stringify({ config, gpu: props.state.gpu })
  useEffect(() => {
    let alive = true
    setLoading(true)
    const timer = window.setTimeout(() => {
      Promise.resolve()
        .then(() => api.training.wakeword.estimate(JSON.parse(key) as { config: typeof config; gpu: number | null }))
        .then((e) => {
          if (!alive) return
          setEstimate(e)
          setFailed(false)
        })
        .catch(() => alive && setFailed(true))
        .finally(() => alive && setLoading(false))
    }, 400)
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [key])
  return { estimate, loading, failed }
}

export function StepTrain(props: StepProps & { userSamples: number; baseJob: WakewordJob | null }) {
  const { state, setState, setConfig, resources, options, userSamples, baseJob } = props
  const cfg = state.config
  const estimate = estimateSamples(cfg, resources, userSamples)
  const remote = useEstimate(props)
  const preset = PRESETS.find((p) => p.id === cfg.train.preset)
  const [minMinutes, maxMinutes] = estimateMinutes(preset?.steps ?? 25_000)
  const timeText = remote.estimate?.totalSeconds != null
    ? `~${formatSeconds(remote.estimate.totalSeconds)}`
    : `~${formatMinutes(minMinutes)}–${formatMinutes(maxMinutes)} (aprox.)`
  const policy = cfg.train.gpu_policy ?? "free_only"

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <div className="space-y-3">
        <Field label="Nombre (opcional)">
          {(id) => (
            <input id={id} className={inputCls} value={state.name} onChange={(e) => setState((s) => ({ ...s, name: e.target.value }))}
              placeholder={`${state.wakeWord || "palabra"} v1`} />
          )}
        </Field>
        <div>
          <span className={labelCls}>GPU</span>
          <GpuPicker gpus={options?.gpus ?? []} value={state.gpu} onChange={(gpu) => setState((s) => ({ ...s, gpu }))} loading={!options}
            needGib={policy === "free_only" ? TRAIN_VRAM_GIB : null} />
          <p className="mt-1 text-xs text-muted-foreground">Reserva unos {TRAIN_VRAM_GIB} GB de la tarjeta; el resto sigue disponible para servir modelos.</p>
        </div>
        <fieldset>
          <legend className={labelCls}>Si la GPU está ocupada</legend>
          <div className="space-y-1">
            {POLICIES.map((p) => (
              <label key={p.id} className="flex items-start gap-2 text-sm">
                <input type="radio" name="ww-gpu-policy" className="mt-1" checked={policy === p.id}
                  onChange={() => setConfig((c) => ({ ...c, train: { ...c.train, gpu_policy: p.id } }))} />
                <span>
                  {p.label}
                  <span className="block text-xs text-muted-foreground">{p.hint}</span>
                </span>
              </label>
            ))}
          </div>
        </fieldset>
        <div>
          <p className={labelCls}>Perfil</p>
          <div className="grid grid-cols-3 gap-2">
            {PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                aria-pressed={cfg.train.preset === p.id}
                onClick={() => setConfig((c) => ({ ...c, train: { ...c.train, preset: p.id, steps: p.steps } }))}
                className={`rounded-md border px-2 py-2 text-left text-xs ${cfg.train.preset === p.id ? "border-primary bg-primary/10" : "border-border hover:bg-muted"}`}
              >
                <span className="block text-sm font-medium">{p.label}</span>
                {(p.steps / 1000).toFixed(0)}k pasos · {p.hint}
              </button>
            ))}
          </div>
        </div>
        <div>
          <p className={labelCls}>
            Meta de falsas activaciones por hora
            <Hint text="Cuántas veces por hora se permite que se active sin que nadie diga la palabra. Menos = más exigente, y te ignorará algo más a menudo." />
          </p>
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
          Filtrar con el reconocimiento de voz de oCabra
          <span className="block text-xs text-muted-foreground">Descarta las muestras sintéticas que no se entienden (las transcribe y quita las que no dicen la frase).</span>
        </Toggle>
        {baseJob && (
          <Toggle
            checked={cfg.reuse_samples_from !== null}
            onChange={(on) => setConfig((c) => ({ ...c, reuse_samples_from: on ? baseJob.id : null }))}
          >
            Reutilizar las muestras ya generadas de «{baseJob.wakeWord}»
            <span className="block text-xs text-muted-foreground">Se ahorra la generación y los clones; solo se generan las que falten si has cambiado las fuentes.</span>
          </Toggle>
        )}
      </div>

      <div className="space-y-3">
        <div className="space-y-2 rounded-lg border border-border p-3 text-sm" data-testid="ww-time-estimate">
          <h3 className="flex items-center gap-2 font-medium">
            Tiempo estimado {remote.loading && <Loader2 size={12} className="animate-spin text-muted-foreground" />}
          </h3>
          {remote.estimate && remote.estimate.stages.length > 0 ? (
            <>
              <table className="w-full text-xs">
                <tbody>
                  {remote.estimate.stages.map((s) => (
                    <tr key={s.stage} className="border-t border-border/50">
                      <td className="py-0.5 text-muted-foreground">{estimateStageLabel(s.stage)}</td>
                      <td className="py-0.5 text-right font-mono">{formatSeconds(s.seconds)}</td>
                    </tr>
                  ))}
                  <tr className="border-t border-border font-medium">
                    <td className="py-0.5">Total</td>
                    <td className="py-0.5 text-right font-mono">{formatSeconds(remote.estimate.totalSeconds)}</td>
                  </tr>
                </tbody>
              </table>
              <p className="text-[11px] text-muted-foreground">Con {estimateBasisText(remote.estimate)}. Más si hay que descargar recursos o la GPU está ocupada.</p>
            </>
          ) : (
            <p className="text-xs text-muted-foreground">
              {remote.failed || !remote.loading
                ? `Sin estimación del servidor: ~${formatMinutes(minMinutes)}–${formatMinutes(maxMinutes)} contando un ritmo típico de una RTX 3060.`
                : "Calculando…"}
            </p>
          )}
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
              meta {cfg.target_faph} falsas activaciones por hora · filtro de inteligibilidad {cfg.stt_filter ? "sí" : "no"}
            </dd>
            <dt className="text-muted-foreground">Total</dt>
            <dd>
              ~{estimate.total.toLocaleString()} positivos · {timeText}
            </dd>
          </dl>
        </div>
      </div>
    </div>
  )
}
