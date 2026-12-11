import { useEffect, useState } from "react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { StyledSelect } from "@/components/common/StyledSelect"
import type { ServerConfig } from "@/types"

interface GeneralSettingsProps {
  config: ServerConfig
  onSave: (patch: Partial<ServerConfig>) => Promise<void>
  /** Pistas de la biblioteca de música de espera (Ajustes → General). */
  musicTracks?: string[]
}

interface ModelOption {
  modelId: string
  displayName: string
}

/** Decimal typed by hand: accepts "1,2" and "1.2"; NaN when it is not a number. */
export function parseDecimal(text: string): number {
  const clean = text.trim().replace(",", ".")
  return clean === "" ? Number.NaN : Number(clean)
}

const decimalText = (value: number) => String(value).replace(".", ",")

const STATUS_STAGES: { key: string; label: string }[] = [
  { key: "stt_loading", label: "Cargando el reconocimiento de voz" },
  { key: "queued", label: "En cola (modelo ocupado)" },
  { key: "loading", label: "Cargando el modelo" },
  { key: "prefill", label: "Leyendo la petición" },
  { key: "reasoning", label: "Pensando" },
  { key: "tool", label: "Usando una herramienta" },
  { key: "error", label: "Error" },
]

export function GeneralSettings({ config, onSave, musicTracks = [] }: GeneralSettingsProps) {
  const [logLevel, setLogLevel] = useState(config.logLevel)
  const [energyCostEurKwh, setEnergyCostEurKwh] = useState(config.energyCostEurKwh)
  const [idleTimeoutSeconds, setIdleTimeoutSeconds] = useState(config.idleTimeoutSeconds)
  const [realtimeDefaultSttModel, setRealtimeDefaultSttModel] = useState(config.realtimeDefaultSttModel ?? "")
  const [realtimeDefaultTtsModel, setRealtimeDefaultTtsModel] = useState(config.realtimeDefaultTtsModel ?? "")
  const [defaultReasoningEffort, setDefaultReasoningEffort] = useState(config.defaultReasoningEffort)
  const [rtReasoning, setRtReasoning] = useState(config.realtimeDefaultReasoningEffort ?? "low")
  const [rtThinkingAudio, setRtThinkingAudio] = useState(config.realtimeThinkingAudio ?? "off")
  const [rtThinkingPhrases, setRtThinkingPhrases] = useState(
    (config.realtimeThinkingPhrases ?? []).join("\n"),
  )
  // Decimal fields are kept as the text typed: a number input bound to
  // Number() turned "1," / "1." into 0 while typing, and the 422 that 0 got
  // made the whole Realtime section fail to save (2026-12-09).
  const [rtPhraseInterval, setRtPhraseInterval] = useState(
    decimalText(config.realtimeThinkingPhraseIntervalS ?? 8),
  )
  const [rtAnswerCue, setRtAnswerCue] = useState(config.realtimeAnswerCue ?? "chime")
  const [rtTtsCache, setRtTtsCache] = useState(config.realtimeTtsCache ? "on" : "off")
  const [rtThinkingSound, setRtThinkingSound] = useState(config.realtimeThinkingSound ?? "music")
  const [rtErrorCue, setRtErrorCue] = useState(config.realtimeErrorCue ?? "descend")
  const [rtMinWait, setRtMinWait] = useState(decimalText(config.realtimeThinkingMinWaitS ?? 5))
  const [rtDuckPause, setRtDuckPause] = useState(config.realtimeThinkingDuckDb === "pause")
  const [rtDuckDb, setRtDuckDb] = useState(
    decimalText(typeof config.realtimeThinkingDuckDb === "number" ? config.realtimeThinkingDuckDb : -14),
  )
  const [rtPhraseGain, setRtPhraseGain] = useState(decimalText(config.realtimeThinkingPhraseGainDb ?? -6))
  const [rtStatusOn, setRtStatusOn] = useState(config.realtimeStatusPhrasesEnabled ? "on" : "off")
  const [rtStatusPhrases, setRtStatusPhrases] = useState<Record<string, string>>(
    config.realtimeStatusPhrases ?? {},
  )
  const [rtTtsSpeed, setRtTtsSpeed] = useState(decimalText(config.realtimeTtsSpeed ?? 1))

  const [sttModels, setSttModels] = useState<ModelOption[]>([])
  const [ttsModels, setTtsModels] = useState<ModelOption[]>([])

  useEffect(() => {
    setLogLevel(config.logLevel)
    setEnergyCostEurKwh(config.energyCostEurKwh)
    setIdleTimeoutSeconds(config.idleTimeoutSeconds)
    setRealtimeDefaultSttModel(config.realtimeDefaultSttModel ?? "")
    setRealtimeDefaultTtsModel(config.realtimeDefaultTtsModel ?? "")
    setDefaultReasoningEffort(config.defaultReasoningEffort)
    setRtReasoning(config.realtimeDefaultReasoningEffort ?? "low")
    setRtThinkingAudio(config.realtimeThinkingAudio ?? "off")
    setRtThinkingPhrases((config.realtimeThinkingPhrases ?? []).join("\n"))
    setRtPhraseInterval(decimalText(config.realtimeThinkingPhraseIntervalS ?? 8))
    setRtAnswerCue(config.realtimeAnswerCue ?? "chime")
    setRtTtsCache(config.realtimeTtsCache ? "on" : "off")
    setRtThinkingSound(config.realtimeThinkingSound ?? "music")
    setRtErrorCue(config.realtimeErrorCue ?? "descend")
    setRtMinWait(decimalText(config.realtimeThinkingMinWaitS ?? 5))
    setRtDuckPause(config.realtimeThinkingDuckDb === "pause")
    setRtDuckDb(
      decimalText(typeof config.realtimeThinkingDuckDb === "number" ? config.realtimeThinkingDuckDb : -14),
    )
    setRtPhraseGain(decimalText(config.realtimeThinkingPhraseGainDb ?? -6))
    setRtStatusOn(config.realtimeStatusPhrasesEnabled ? "on" : "off")
    setRtStatusPhrases(config.realtimeStatusPhrases ?? {})
    setRtTtsSpeed(decimalText(config.realtimeTtsSpeed ?? 1))
  }, [
    config.energyCostEurKwh,
    config.idleTimeoutSeconds,
    config.logLevel,
    config.realtimeDefaultSttModel,
    config.realtimeDefaultTtsModel,
    config.defaultReasoningEffort,
    config.realtimeDefaultReasoningEffort,
    config.realtimeThinkingAudio,
    config.realtimeThinkingPhrases,
    config.realtimeThinkingPhraseIntervalS,
    config.realtimeAnswerCue,
    config.realtimeTtsCache,
    config.realtimeThinkingSound,
    config.realtimeErrorCue,
    config.realtimeThinkingMinWaitS,
    config.realtimeThinkingDuckDb,
    config.realtimeThinkingPhraseGainDb,
    config.realtimeStatusPhrasesEnabled,
    config.realtimeStatusPhrases,
    config.realtimeTtsSpeed,
  ])

  useEffect(() => {
    // Filter by the model's real capabilities rather than a hardcoded
    // backend-type allowlist — reproduced live 2026-10-29: the old
    // TTS_BACKENDS set ("tts", "chatterbox", "voxtral") missed "piper"
    // entirely (the only TTS backend actually installed in this
    // environment), so the dropdown always had zero options regardless
    // of what was configured; STT_BACKENDS similarly missed "vibeasr".
    //
    // Router profiles (e.g. "recomendado-stt") have no base_model_id of
    // their own, so they never show up in api.models.list() — the realtime
    // session now resolves them through the RouterResolver at connect time
    // (same as the LLM target), so they belong in these dropdowns too.
    // Both requests are awaited together and the merged lists are set once
    // each — reproduced live 2026-10-30: firing these as two independent
    // effects, each with its own plain setSttModels(...)/setTtsModels(...),
    // meant whichever promise resolved LAST overwrote whatever the other
    // had already set. profiles.listAll() (a small query) routinely beat
    // models.list(), so the router option got appended and then immediately
    // wiped out the moment the plain-models response landed — the dropdown
    // never showed it even though the fetch/merge logic itself was correct.
    Promise.all([api.models.list().catch(() => []), api.profiles.listAll().catch(() => [])]).then(
      ([models, profiles]) => {
        const toOption = (p: (typeof profiles)[number]): ModelOption => ({
          modelId: p.profileId,
          // " · router" suffix follows the " · <metadata>" label convention
          // used elsewhere in this app (e.g. GpuCard, LoadedModelList)
          // instead of inventing a new one.
          displayName: `${p.displayName || p.profileId} · router`,
        })
        const routers = profiles.filter((p) => p.profileKind === "router")
        setSttModels([
          ...models
            .filter((m) => m.capabilities?.audioTranscription)
            .map((m) => ({ modelId: m.modelId, displayName: m.displayName || m.modelId })),
          ...routers.filter((p) => p.category === "stt").map(toOption),
        ])
        setTtsModels([
          ...models
            .filter((m) => m.capabilities?.tts)
            .map((m) => ({ modelId: m.modelId, displayName: m.displayName || m.modelId })),
          ...routers.filter((p) => p.category === "tts").map(toOption),
        ])
      }
    )
  }, [])

  const save = async () => {
    const interval = parseDecimal(rtPhraseInterval)
    if (!(interval >= 0.5 && interval <= 120)) {
      toast.error("Segundos entre frases: un número entre 0,5 y 120.")
      return
    }
    const minWait = parseDecimal(rtMinWait)
    if (!(minWait >= 0 && minWait <= 120)) {
      toast.error("Sin sonidos si la respuesta llega antes de: un número entre 0 y 120.")
      return
    }
    const duckDb = parseDecimal(rtDuckDb)
    if (!rtDuckPause && !(duckDb >= -60 && duckDb <= 0)) {
      toast.error("La música baja: un número entre -60 y 0 dB (0 = no baja).")
      return
    }
    const phraseGain = parseDecimal(rtPhraseGain)
    if (!(phraseGain >= -30 && phraseGain <= 6)) {
      toast.error("Volumen de las frases: un número entre -30 y 6 dB.")
      return
    }
    const speed = parseDecimal(rtTtsSpeed)
    if (!(speed >= 0.25 && speed <= 4)) {
      toast.error("Velocidad de la voz: un número entre 0,25 y 4 (1 = normal).")
      return
    }
    try {
      await onSave({
        logLevel,
        idleTimeoutSeconds,
        energyCostEurKwh,
        realtimeDefaultSttModel,
        realtimeDefaultTtsModel,
        defaultReasoningEffort,
        realtimeDefaultReasoningEffort: rtReasoning,
        realtimeThinkingAudio: rtThinkingAudio,
        realtimeThinkingPhrases: rtThinkingPhrases
          .split("\n")
          .map((p) => p.trim())
          .filter(Boolean),
        realtimeThinkingPhraseIntervalS: interval,
        realtimeAnswerCue: rtAnswerCue,
        realtimeTtsCache: rtTtsCache === "on",
        realtimeThinkingSound: rtThinkingSound,
        realtimeErrorCue: rtErrorCue,
        realtimeThinkingMinWaitS: minWait,
        realtimeThinkingDuckDb: rtDuckPause ? "pause" : duckDb,
        realtimeThinkingPhraseGainDb: phraseGain,
        realtimeStatusPhrasesEnabled: rtStatusOn === "on",
        realtimeStatusPhrases: Object.fromEntries(
          STATUS_STAGES.map(({ key }) => [key, (rtStatusPhrases[key] ?? "").trim()]),
        ),
        realtimeTtsSpeed: speed,
      })
      toast.success("General settings guardadas")
    } catch {
      // page-level toast is shown in Settings
    }
  }

  return (
    <section className="space-y-3 rounded-lg border border-border bg-card p-4">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-muted-foreground">General</h2>
      <div className="space-y-1">
        <span className="text-sm text-muted-foreground">Log level</span>
        <StyledSelect
          value={logLevel}
          onValueChange={setLogLevel}
          className="w-full"
          options={[
            { value: "debug", label: "debug" },
            { value: "info", label: "info" },
            { value: "warning", label: "warning" },
            { value: "error", label: "error" },
          ]}
        />
        <p className="text-xs text-muted-foreground/70">Nivel de detalle de los logs del servidor</p>
      </div>

      <div className="space-y-1">
        <span className="text-sm text-muted-foreground">Reasoning effort por defecto</span>
        <StyledSelect
          value={defaultReasoningEffort}
          onValueChange={(value) => setDefaultReasoningEffort(value as typeof defaultReasoningEffort)}
          className="w-full"
          options={[
            { value: "off", label: "off" },
            { value: "low", label: "low" },
            { value: "medium", label: "medium" },
            { value: "high", label: "high" },
          ]}
        />
        <p className="text-xs text-muted-foreground/70">
          Se aplica cuando un cliente no manda reasoning_effort en modelos con razonamiento
          (gemma4, qwen3.8...), para que no piensen sin límite. Cada modelo puede
          sobreescribirlo en su configuración.
        </p>
      </div>

      <div className="grid gap-2 md:grid-cols-2">
        <label className="text-sm text-muted-foreground">
          Idle timeout (s)
          <input
            type="number"
            min={0}
            value={idleTimeoutSeconds}
            onChange={(event) => setIdleTimeoutSeconds(Number(event.target.value))}
            className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
          />
          <p className="text-xs text-muted-foreground/70 mt-1">Tiempo en segundos antes de descargar modelos inactivos</p>
        </label>

        <label className="text-sm text-muted-foreground">
          Coste energia (EUR/kWh)
          <input
            type="number"
            min={0}
            step="0.01"
            value={energyCostEurKwh}
            onChange={(event) => setEnergyCostEurKwh(Number(event.target.value))}
            className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2"
          />
          <p className="text-xs text-muted-foreground/70 mt-1">Coste de electricidad para calcular el gasto energetico</p>
        </label>
      </div>

      <h2 className="text-sm font-semibold uppercase tracking-wide text-muted-foreground pt-2">Realtime API</h2>
      <p className="text-xs text-muted-foreground -mt-1">
        Modelos STT y TTS por defecto para sesiones /v1/realtime (WebSocket de audio bidireccional).
      </p>
      <div className="grid gap-2 md:grid-cols-2">
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">Modelo STT (Whisper)</span>
          <StyledSelect
            value={realtimeDefaultSttModel}
            onValueChange={setRealtimeDefaultSttModel}
            className="w-full"
            placeholder="— Sin configurar —"
            options={[
              { value: "", label: "— Sin configurar —" },
              ...sttModels.map((m) => ({ value: m.modelId, label: m.displayName })),
            ]}
          />
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">Modelo TTS</span>
          <StyledSelect
            value={realtimeDefaultTtsModel}
            onValueChange={setRealtimeDefaultTtsModel}
            className="w-full"
            placeholder="— Sin configurar —"
            options={[
              { value: "", label: "— Sin configurar —" },
              ...ttsModels.map((m) => ({ value: m.modelId, label: m.displayName })),
            ]}
          />
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">Razonamiento por defecto</span>
          <StyledSelect
            value={rtReasoning}
            onValueChange={setRtReasoning}
            className="w-full"
            options={[
              { value: "low", label: "Bajo (recomendado en voz)" },
              { value: "medium", label: "Medio" },
              { value: "high", label: "Alto" },
              { value: "off", label: "Sin razonar" },
              { value: "", label: "El del modelo" },
            ]}
          />
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">Sonido mientras piensa</span>
          <StyledSelect
            value={rtThinkingAudio}
            onValueChange={setRtThinkingAudio}
            className="w-full"
            options={[
              { value: "off", label: "Desactivado" },
              { value: "on", label: "Activado" },
            ]}
          />
        </div>
        <div className="space-y-1 md:row-span-2">
          <span className="text-sm text-muted-foreground">Frases mientras piensa (una por línea, en orden)</span>
          <textarea
            value={rtThinkingPhrases}
            onChange={(e) => setRtThinkingPhrases(e.target.value)}
            placeholder="Vacío = sin frases"
            rows={4}
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
          />
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">Segundos entre frases</span>
          <input
            type="text"
            inputMode="decimal"
            placeholder="8"
            value={rtPhraseInterval}
            onChange={(e) => setRtPhraseInterval(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
          />
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">Fondo entre frases</span>
          <StyledSelect
            value={rtThinkingSound}
            onValueChange={setRtThinkingSound}
            className="w-full"
            options={[
              { value: "adaptive", label: "Música que cuenta el estado (por capas)" },
              { value: "music", label: "Música suave (ascensor)" },
              { value: "tone", label: "Tono suave cada 2,5 s" },
              ...(musicTracks.length
                ? [{ value: "shuffle", label: "Mezcla aleatoria de la biblioteca" }]
                : []),
              ...musicTracks.map((name) => ({ value: `file:${name}`, label: `Pista: ${name}` })),
              ...(rtThinkingSound.startsWith("file:") &&
              !musicTracks.includes(rtThinkingSound.slice(5))
                ? [{ value: rtThinkingSound, label: `Pista: ${rtThinkingSound.slice(5)} (no existe)` }]
                : []),
              { value: "none", label: "Ninguno (silencio)" },
            ]}
          />
          {rtThinkingSound === "adaptive" && (
            <p className="text-xs text-muted-foreground">
              La misma música cambia de instrumentos según lo que pasa: solo colchón al transcribir,
              reloj en cola, bajo y arpegio lento al cargar, arpegio completo al pensar, marimba con
              una herramienta. Empieza en cuanto la persona deja de hablar.
            </p>
          )}
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">
            Sin sonidos si la respuesta llega antes de (s)
          </span>
          <input
            type="text"
            inputMode="decimal"
            placeholder="5"
            value={rtMinWait}
            onChange={(e) => setRtMinWait(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
          />
          <p className="text-xs text-muted-foreground">
            Según la estimación de cuánto tardará en empezar a contestar. Si al final tarda más, o el
            modelo está cargando o en cola, suenan igual. 0 = siempre.
          </p>
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">La música bajo una frase de espera</span>
          <div className="flex items-center gap-2">
            <input
              type="text"
              inputMode="decimal"
              aria-label="Cuánto baja la música (dB)"
              disabled={rtDuckPause}
              value={rtDuckDb}
              onChange={(e) => setRtDuckDb(e.target.value)}
              className="w-24 rounded-md border border-border bg-background px-3 py-2 text-sm disabled:opacity-50"
            />
            <span className="text-xs text-muted-foreground">dB</span>
            <label className="flex items-center gap-1 text-xs text-muted-foreground">
              <input
                type="checkbox"
                checked={rtDuckPause}
                onChange={(e) => setRtDuckPause(e.target.checked)}
              />
              Pararla
            </label>
          </div>
          <p className="text-xs text-muted-foreground">
            Baja y sigue sonando mientras se dice la frase (0 = no baja); «Pararla» la detiene como
            antes.
          </p>
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">Volumen de las frases de espera (dB)</span>
          <input
            type="text"
            inputMode="decimal"
            aria-label="Volumen de las frases de espera (dB)"
            value={rtPhraseGain}
            onChange={(e) => setRtPhraseGain(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
          />
          <p className="text-xs text-muted-foreground">
            Respecto a la voz de la respuesta: −6 = más bajas, 0 = igual.
          </p>
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">Sonido si la respuesta falla</span>
          <StyledSelect
            value={rtErrorCue}
            onValueChange={setRtErrorCue}
            className="w-full"
            options={[
              { value: "descend", label: "Dos notas descendentes" },
              { value: "none", label: "Ninguno (silencio)" },
            ]}
          />
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">Señal al empezar la respuesta</span>
          <StyledSelect
            value={rtAnswerCue}
            onValueChange={setRtAnswerCue}
            className="w-full"
            options={[
              { value: "chime", label: "Dos notas (solo tras sonidos de espera)" },
              { value: "none", label: "Ninguna" },
            ]}
          />
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">Caché de frases cortas</span>
          <StyledSelect
            value={rtTtsCache}
            onValueChange={setRtTtsCache}
            className="w-full"
            options={[
              { value: "off", label: "Desactivada" },
              { value: "on", label: "Activada (reutiliza el audio de frases cortas repetidas)" },
            ]}
          />
        </div>
        <div className="space-y-1">
          <span className="text-sm text-muted-foreground">
            Velocidad de la voz (si el perfil de voz no fija una)
          </span>
          <input
            type="text"
            inputMode="decimal"
            placeholder="1 (normal); 1,2 = más rápida"
            value={rtTtsSpeed}
            onChange={(e) => setRtTtsSpeed(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm"
          />
        </div>
      </div>
      <div className="space-y-2 rounded-md border border-border/60 p-3">
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-sm font-medium">Frases de estado</span>
          <StyledSelect
            value={rtStatusOn}
            onValueChange={setRtStatusOn}
            className="w-64"
            options={[
              { value: "off", label: "Desactivadas" },
              { value: "on", label: "Activadas (una frase al cambiar de estado)" },
            ]}
          />
        </div>
        <p className="text-xs text-muted-foreground">
          Con la voz de la sesión, una vez al entrar en cada estado. Vacío = ese estado sin frase. El
          cliente puede cambiarlas con <code>status_phrases</code>.
        </p>
        {rtStatusOn === "on" && (
          <div className="grid gap-2 md:grid-cols-2">
            {STATUS_STAGES.map(({ key, label }) => (
              <label key={key} className="block space-y-1 text-xs text-muted-foreground">
                {label}
                <input
                  type="text"
                  aria-label={`Frase: ${label}`}
                  value={rtStatusPhrases[key] ?? ""}
                  onChange={(e) => setRtStatusPhrases((prev) => ({ ...prev, [key]: e.target.value }))}
                  className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm text-foreground"
                />
              </label>
            ))}
          </div>
        )}
      </div>
      <p className="text-xs text-muted-foreground -mt-1">
        Cada sesión puede cambiarlos con <code>session.update</code> (o para una sola respuesta en{" "}
        <code>response.create</code>): <code>reasoning_effort</code>, <code>thinking_audio</code>,{" "}
        <code>thinking_phrases</code>, <code>thinking_phrase_interval_s</code>,{" "}
        <code>thinking_sound</code>, <code>answer_cue</code>, <code>error_cue</code>,{" "}
        <code>status_phrases</code>, <code>thinking_min_wait_s</code>,{" "}
        <code>thinking_duck_db</code>, <code>thinking_phrase_gain_db</code>, <code>tts_cache</code>,{" "}
        <code>speed</code>.
      </p>

      <button
        type="button"
        onClick={() => void save()}
        className="rounded-md bg-primary px-3 py-2 text-sm font-medium text-primary-foreground"
      >
        Guardar General
      </button>
    </section>
  )
}
