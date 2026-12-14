import { useEffect, useState } from "react"
import { Layers, ListOrdered, MessageSquare, Mic, Moon } from "lucide-react"
import { toast } from "sonner"
import { SectionCard, StatusChip } from "@/components/common/SectionCard"
import { parseDecimal } from "@/components/settings/GeneralSettings"
import type { ServerConfig } from "@/types"

interface Props {
  config: ServerConfig
  onSave: (patch: Partial<ServerConfig>) => Promise<void>
}

type Reservation = "off" | "turn" | "connected"

const RESERVATIONS: { value: Reservation; label: string; hint: string }[] = [
  {
    value: "turn",
    label: "Por turno (recomendado)",
    hint: "Se guarda un hueco cuando la persona empieza a hablar: mientras habla y se transcribe, se libera uno. Si el turno sale vacío, o pasa el tiempo máximo, se devuelve.",
  },
  {
    value: "connected",
    label: "Mientras esté conectada",
    hint: "La sesión tiene siempre un hueco guardado. La respuesta más rápida, pero el resto de usuarios pierden ese hueco aunque la sesión esté callada (nunca en un modelo de un solo hueco).",
  },
  {
    value: "off",
    label: "Sin reserva",
    hint: "Solo pasa delante en la cola: si todos los huecos están generando, espera a que acabe uno.",
  },
]

const INPUT = "w-full rounded-md border border-border bg-background px-3 py-2 text-sm disabled:opacity-50"
const text = (value: number | undefined, fallback: number) => String(value ?? fallback).replace(".", ",")

function Field({ label, hint, children }: { label: string; hint?: React.ReactNode; children: React.ReactNode }) {
  return (
    <label className="block space-y-1 text-sm">
      <span className="font-medium">{label}</span>
      {children}
      {hint && <span className="block text-xs text-muted-foreground">{hint}</span>}
    </label>
  )
}

function Switch({ checked, onChange, label, hint }: { checked: boolean; onChange: (v: boolean) => void; label: string; hint?: string }) {
  return (
    <label className="flex items-start gap-3 text-sm">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative mt-0.5 h-5 w-9 shrink-0 rounded-full transition-colors ${checked ? "bg-emerald-500" : "bg-muted"}`}
      >
        <span className={`absolute top-0.5 block h-4 w-4 rounded-full bg-white transition-transform ${checked ? "translate-x-4" : "translate-x-0.5"}`} />
      </button>
      <span>
        <span className="font-medium">{label}</span>
        {hint && <span className="block text-xs text-muted-foreground">{hint}</span>}
      </span>
    </label>
  )
}

/**
 * Ajustes → Prioridades: quién entra primero cuando un modelo está ocupado.
 * Junta lo que antes estaba repartido (lotes en Routing, sesiones Realtime en
 * Routing & Sessions) con la prioridad de voz y el tope de espera (0.193).
 */
export function PrioritiesSettings({ config, onSave }: Props) {
  const [rtEnabled, setRtEnabled] = useState(config.realtimePriorityEnabled ?? true)
  const [reservation, setReservation] = useState<Reservation>((config.realtimeSlotReservation as Reservation) ?? "turn")
  const [turnMax, setTurnMax] = useState(text(config.realtimeTurnReservationMaxS, 20))
  const [pauseS, setPauseS] = useState(text(config.sessionPauseThresholdS, 120))
  const [idleS, setIdleS] = useState(text(config.sessionMaxIdleS, 900))
  const [maxWait, setMaxWait] = useState(text(config.priorityInteractiveMaxWaitS, 30))
  const [bgWait, setBgWait] = useState(text(config.backgroundQueueMaxWaitS, 60))
  const [batchOn, setBatchOn] = useState(config.batchPriorityEnabled)
  const [preemptMode, setPreemptMode] = useState(config.batchPreemptMode)
  const [minElapsed, setMinElapsed] = useState(text(config.batchPreemptMinElapsedS, 300))
  const [grace, setGrace] = useState(text(config.batchPreemptGraceS, 10))
  const [freePct, setFreePct] = useState(config.batchFreeSlotsPct)
  const [coolSlots, setCoolSlots] = useState(text(config.batchResumeCooldownSlotsS, 120))
  const [coolEviction, setCoolEviction] = useState(text(config.batchResumeCooldownEvictionS, 300))
  const [interJob, setInterJob] = useState(text(config.batchInterJobCooldownS, 0))
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    setRtEnabled(config.realtimePriorityEnabled ?? true)
    setReservation((config.realtimeSlotReservation as Reservation) ?? "turn")
    setTurnMax(text(config.realtimeTurnReservationMaxS, 20))
    setPauseS(text(config.sessionPauseThresholdS, 120))
    setIdleS(text(config.sessionMaxIdleS, 900))
    setMaxWait(text(config.priorityInteractiveMaxWaitS, 30))
    setBgWait(text(config.backgroundQueueMaxWaitS, 60))
    setBatchOn(config.batchPriorityEnabled)
    setPreemptMode(config.batchPreemptMode)
    setMinElapsed(text(config.batchPreemptMinElapsedS, 300))
    setGrace(text(config.batchPreemptGraceS, 10))
    setFreePct(config.batchFreeSlotsPct)
    setCoolSlots(text(config.batchResumeCooldownSlotsS, 120))
    setCoolEviction(text(config.batchResumeCooldownEvictionS, 300))
    setInterJob(text(config.batchInterJobCooldownS, 0))
  }, [config])

  const save = async () => {
    const numbers: [string, string, number, number][] = [
      ["Tiempo máximo de la reserva", turnMax, 0.5, 600],
      ["Sesión en pausa tras", pauseS, 1, 86400],
      ["Sesión abandonada tras", idleS, 1, 86400],
      ["Espera máxima de una petición normal", maxWait, 0, 3600],
      ["Tiempo ya invertido", minElapsed, 0, 86400],
      ["Margen para dejar terminar", grace, 0, 86400],
      ["Pausa tras liberar un hueco", coolSlots, 0, 86400],
      ["Pausa tras expulsar el modelo", coolEviction, 0, 86400],
      ["Pausa entre lotes", interJob, 0, 86400],
      ["Espera en cola de una petición de fondo", bgWait, 0, 3600],
    ]
    const parsed: number[] = []
    for (const [label, raw, min, max] of numbers) {
      const value = parseDecimal(raw)
      if (!(value >= min && value <= max)) {
        toast.error(`${label}: un número entre ${min} y ${max}.`)
        return
      }
      parsed.push(value)
    }
    const [turnMaxS, pause, idle, wait, elapsed, graceS, slotsS, evictionS, interJobS, bgWaitS] = parsed
    setSaving(true)
    try {
      await onSave({
        realtimePriorityEnabled: rtEnabled,
        realtimeSlotReservation: reservation,
        realtimeTurnReservationMaxS: turnMaxS,
        sessionPauseThresholdS: Math.round(pause),
        sessionMaxIdleS: Math.round(idle),
        priorityInteractiveMaxWaitS: wait,
        batchPriorityEnabled: batchOn,
        batchPreemptMode: preemptMode,
        batchPreemptMinElapsedS: elapsed,
        batchPreemptGraceS: graceS,
        batchFreeSlotsPct: freePct,
        batchResumeCooldownSlotsS: slotsS,
        batchResumeCooldownEvictionS: evictionS,
        batchInterJobCooldownS: interJobS,
        backgroundQueueMaxWaitS: bgWaitS,
      })
      toast.success("Prioridades guardadas")
    } catch {
      // page-level toast is shown in Settings
    } finally {
      setSaving(false)
    }
  }

  const reservationHint = RESERVATIONS.find((r) => r.value === reservation)?.hint

  return (
    <div className="space-y-4">
      <SectionCard
        icon={ListOrdered}
        title="Quién entra primero"
        description="Cuando un modelo tiene todos sus huecos ocupados, las peticiones esperan en una cola por modelo. Este es el orden en que entran; dentro de cada nivel se alternan los usuarios (el menos servido primero). Lo que ya está generando nunca se interrumpe, salvo los lotes si así se configura abajo."
      >
        <ol className="grid gap-2 sm:grid-cols-3">
          {[
            { n: 1, icon: Mic, title: "Voz (Realtime)", sub: "Sesiones de voz y los pasos de su agente", on: rtEnabled },
            { n: 2, icon: MessageSquare, title: "Peticiones normales", sub: "Chat, completions, embeddings… de cualquier clave", on: true },
            { n: 3, icon: Layers, title: "Lotes y claves de fondo", sub: "Batches API y claves «de fondo»: ceden el turno y esperan el suyo, sin subir de nivel", on: true },
          ].map((level) => (
            <li key={level.n} className="flex items-start gap-2 rounded-lg border border-border bg-muted/20 p-3">
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-primary/15 text-xs font-semibold text-primary">
                {level.n}
              </span>
              <span className="min-w-0">
                <span className="flex items-center gap-1.5 text-sm font-medium">
                  <level.icon size={14} /> {level.title}
                </span>
                <span className="block text-xs text-muted-foreground">{level.sub}</span>
                {!level.on && <StatusChip tone="idle">sin prioridad: va con las normales</StatusChip>}
              </span>
            </li>
          ))}
        </ol>
      </SectionCard>

      <SectionCard
        icon={Mic}
        tone="violet"
        title="Voz (Realtime)"
        description="Hay alguien esperando delante del altavoz: sus turnos pasan delante y, opcionalmente, tienen un hueco guardado para no esperar a que acabe la respuesta larga de otro."
        actions={<StatusChip tone={rtEnabled ? "ok" : "idle"}>{rtEnabled ? "Prioridad activa" : "Sin prioridad"}</StatusChip>}
      >
        <Switch
          checked={rtEnabled}
          onChange={setRtEnabled}
          label="Dar prioridad a la voz"
          hint="Sus peticiones (y las de su agente: herramientas, subagentes) entran antes que las normales."
        />
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Hueco reservado" hint={reservationHint}>
            <select
              value={reservation}
              disabled={!rtEnabled}
              onChange={(e) => setReservation(e.target.value as Reservation)}
              className={INPUT}
            >
              {RESERVATIONS.map((r) => (
                <option key={r.value} value={r.value}>
                  {r.label}
                </option>
              ))}
            </select>
          </Field>
          {reservation === "turn" && (
            <Field label="Tiempo máximo de la reserva (s)" hint="Si el turno no ha llegado a pedir respuesta en este tiempo, el hueco se devuelve.">
              <input type="text" inputMode="decimal" disabled={!rtEnabled} value={turnMax} onChange={(e) => setTurnMax(e.target.value)} className={INPUT} />
            </Field>
          )}
          <Field label="Sesión en pausa tras (s)" hint="Sin actividad este tiempo, otros pueden compartir sus modelos (nunca expulsarlos).">
            <input type="text" inputMode="decimal" value={pauseS} onChange={(e) => setPauseS(e.target.value)} className={INPUT} />
          </Field>
          <Field label="Sesión abandonada tras (s)" hint="Sin latido este tiempo, se liberan sus modelos (cliente que se fue sin cerrar).">
            <input type="text" inputMode="decimal" value={idleS} onChange={(e) => setIdleS(e.target.value)} className={INPUT} />
          </Field>
        </div>
      </SectionCard>

      <SectionCard
        icon={MessageSquare}
        tone="sky"
        title="Peticiones normales"
        description="Para que la voz no las deje esperando sin límite: una petición normal que lleva demasiado en la cola pasa a competir al nivel de la voz."
      >
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Espera máxima antes de subir de nivel (s)" hint="0 = nunca sube.">
            <input type="text" inputMode="decimal" value={maxWait} onChange={(e) => setMaxWait(e.target.value)} className={INPUT} />
          </Field>
        </div>
      </SectionCard>

      <SectionCard
        icon={Layers}
        tone="amber"
        title="Lotes (Batches API)"
        description="Nunca toman un hueco libre si hay alguien de arriba esperando. Estas reglas deciden además qué hacer cuando los lotes ya ocupan todos los huecos: esperar o cancelarles trabajo (se reintenta después)."
        actions={<StatusChip tone={batchOn ? "ok" : "idle"}>{batchOn ? "Pueden cancelarse" : "Nunca se cancelan"}</StatusChip>}
      >
        <Switch
          checked={batchOn}
          onChange={setBatchOn}
          label="Cancelar trabajo de lotes para dar paso"
          hint="Apagado: los lotes en curso terminan siempre y el resto espera."
        />
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Cuándo se cancela">
            <select
              disabled={!batchOn}
              value={preemptMode}
              onChange={(e) => setPreemptMode(e.target.value as ServerConfig["batchPreemptMode"])}
              className={INPUT}
            >
              <option value="conditional">Condicional: deja terminar lo que ya lleva tiempo y le falta poco</option>
              <option value="instant">Siempre, al momento</option>
              <option value="never">Nunca: se espera a que termine</option>
            </select>
          </Field>
          <Field
            label={`Huecos a liberar cuando los lotes lo llenan: ${Math.round(freePct * 100)} %`}
            hint="100 % cancela todo lo del lote en ese modelo; menos, solo una parte."
          >
            <input type="range" min={0} max={1} step={0.1} disabled={!batchOn} value={freePct} onChange={(e) => setFreePct(Number(e.target.value))} className="w-full" />
          </Field>
          {preemptMode === "conditional" && (
            <>
              <Field label="Tiempo ya invertido para no cancelar (s)" hint="Solo se protege lo que ya lleva al menos esto corriendo.">
                <input type="text" inputMode="decimal" disabled={!batchOn} value={minElapsed} onChange={(e) => setMinElapsed(e.target.value)} className={INPUT} />
              </Field>
              <Field label="Margen para dejar terminar (s)" hint="Si al lote le queda menos que esto (estimado), termina.">
                <input type="text" inputMode="decimal" disabled={!batchOn} value={grace} onChange={(e) => setGrace(e.target.value)} className={INPUT} />
              </Field>
            </>
          )}
          <Field label="Pausa tras liberar un hueco (s)" hint="Tiempo sin mandar lotes a ese modelo después de cancelarles un hueco.">
            <input type="text" inputMode="decimal" disabled={!batchOn} value={coolSlots} onChange={(e) => setCoolSlots(e.target.value)} className={INPUT} />
          </Field>
          <Field label="Pausa tras expulsar el modelo (s)" hint="Más larga: recargar un modelo cuesta más que perder una generación.">
            <input type="text" inputMode="decimal" disabled={!batchOn} value={coolEviction} onChange={(e) => setCoolEviction(e.target.value)} className={INPUT} />
          </Field>
          <Field label="Pausa entre lotes seguidos (s)" hint="Deja respirar al servidor entre un lote y el siguiente. 0 = seguidos.">
            <input type="text" inputMode="decimal" value={interJob} onChange={(e) => setInterJob(e.target.value)} className={INPUT} />
          </Field>
        </div>
      </SectionCard>

      <SectionCard
        icon={Moon}
        tone="emerald"
        title="Claves de fondo"
        description="Las API keys marcadas «de fondo» (por ejemplo, las de los entrenamientos de palabras de activación o las de agentes) van con los lotes: ceden el turno al tráfico normal y, mientras lo haya, no expulsan modelos. Si hay tráfico normal en su modelo o GPU y se prevé que acabe pronto, esperan en la cola; si no, responden 503 «background_waiting» con Retry-After. Sin más tráfico se atienden y cargan como una petición normal. Se elige en cada clave (Usuarios → claves → Tipo de uso)."
      >
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Espera máxima en cola (s)" hint="Si se prevé que le toque antes, espera; si no, 503 con Retry-After. 0 = no espera nunca.">
            <input type="text" inputMode="decimal" value={bgWait} onChange={(e) => setBgWait(e.target.value)} className={INPUT} />
          </Field>
        </div>
      </SectionCard>

      <div className="flex justify-end">
        <button
          type="button"
          onClick={() => void save()}
          disabled={saving}
          className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary/90 disabled:opacity-50"
        >
          {saving ? "Guardando…" : "Guardar prioridades"}
        </button>
      </div>
    </div>
  )
}
