import { useEffect, useState } from "react"
import * as Dialog from "@radix-ui/react-dialog"
import { CheckCircle2, Copy, KeyRound, Loader2, Usb, X } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { WakewordBoard, WakewordBoardPins, WakewordDevice } from "@/types/wakeword"
import { flashRecorder, webSerialAvailable, type FlashProgress } from "./flashBoard"

const input = "w-full rounded-md border border-border bg-background px-3 py-1.5 text-sm"
/** Lo que tarda como mucho en unirse al WiFi y conectarse tras reiniciar. */
const CONNECT_WAIT_MS = 90_000

type Step = "form" | "flashing" | "waiting" | "done" | "error" | "token"

/**
 * Instalar el firmware grabadora en una placa conectada por USB a este
 * ordenador. oCabra genera la configuración (WiFi, dirección y token) y el
 * navegador lo escribe todo; después la placa se conecta sola.
 */
export function InstallBoardDialog({
  open,
  onOpenChange,
  device,
  onInstalled,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  /** Reinstalar una placa ya dada de alta (otro WiFi, firmware nuevo). */
  device?: WakewordDevice | null
  onInstalled: (device: WakewordDevice) => void
}) {
  const [boards, setBoards] = useState<WakewordBoard[]>([])
  const [board, setBoard] = useState(device?.board ?? "")
  const [name, setName] = useState(device?.name ?? "")
  const [ssid, setSsid] = useState("")
  const [password, setPassword] = useState("")
  const [step, setStep] = useState<Step>("form")
  const [progress, setProgress] = useState<FlashProgress | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [pins, setPins] = useState<WakewordBoardPins | null>(null)
  const [credentials, setCredentials] = useState<{ url: string; token: string } | null>(null)

  useEffect(() => {
    if (!open) return
    setStep("form")
    setError(null)
    setProgress(null)
    setCredentials(null)
    setBoard(device?.board ?? "")
    setName(device?.name ?? "")
    void api.training.wakeword.devices.boards().then((list) => {
      setBoards(list)
      if (!device) setBoard((b) => b || (list.find((x) => x.available) ?? list.find((x) => x.customFirmware))?.id || "")
    })
  }, [open, device])

  const chosen = boards.find((b) => b.id === board)
  useEffect(() => {
    setPins(chosen?.pins && chosen.defaults ? { ...chosen.defaults } : null)
  }, [chosen])
  const pinsOk = !chosen?.pins || (pins != null && new Set([pins.ws, pins.sck, pins.sd]).size === 3)
  const custom = !!chosen?.customFirmware
  const canToken = custom && (!!device || !!name.trim())
  const canInstall = !custom && !!chosen?.available && pinsOk && (!!device || !!name.trim()) && !!ssid.trim() && webSerialAvailable()

  const install = async () => {
    if (!chosen) return
    setError(null)
    setStep("flashing")
    try {
      const target = device ?? (await api.training.wakeword.devices.create({ name: name.trim(), board: chosen.id }))
      const [firmware, nvs] = await Promise.all([
        api.training.wakeword.devices.firmware(chosen.id),
        api.training.wakeword.devices.install(target.id, { ssid: ssid.trim(), password, pins: chosen.pins ? pins : null }),
      ])
      await flashRecorder({
        factory: firmware.image,
        nvs: nvs.image,
        nvsOffset: nvs.nvsOffset,
        expectedChip: chosen.chip,
        onProgress: setProgress,
      })
      setStep("waiting")
      const deadline = Date.now() + CONNECT_WAIT_MS
      while (Date.now() < deadline) {
        const now = await api.training.wakeword.devices.get(target.id).catch(() => null)
        if (now?.online) {
          setStep("done")
          onInstalled(now)
          return
        }
        await new Promise((r) => setTimeout(r, 2000))
      }
      throw new Error(
        "La placa no se ha conectado. Revisa el nombre y la contraseña del WiFi (distingue mayúsculas) y que sea una red de 2,4 GHz, y vuelve a instalar.",
      )
    } catch (e) {
      // Cerrar el selector de puerto sin elegir no es un error que mostrar.
      if (e instanceof Error && e.name === "NotFoundError") {
        setStep("form")
        return
      }
      setError(e instanceof Error ? e.message : String(e))
      setStep("error")
    }
  }

  /** Firmware propio: dar de alta (si hace falta) y sacar URL + token nuevo. */
  const issueToken = async () => {
    if (!chosen) return
    setError(null)
    try {
      const target = device ?? (await api.training.wakeword.devices.create({ name: name.trim(), board: chosen.id }))
      setCredentials(await api.training.wakeword.devices.token(target.id))
      setStep("token")
      onInstalled(target)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setStep("error")
    }
  }

  const copy = async (value: string, what: string) => {
    try {
      await navigator.clipboard.writeText(value)
      toast.success(`${what} copiado`)
    } catch {
      toast.error("No se pudo copiar: selecciónalo a mano")
    }
  }

  const busy = step === "flashing" || step === "waiting"

  return (
    <Dialog.Root open={open} onOpenChange={(o) => !busy && onOpenChange(o)}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 max-h-[90vh] w-[95vw] max-w-md -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-lg border border-border bg-card p-5" data-testid="ww-install-board">
          <div className="flex items-start justify-between gap-2">
            <Dialog.Title className="text-lg font-semibold">
              {device ? (custom ? `Nuevo token para «${device.name}»` : `Reinstalar «${device.name}»`) : "Instalar un dispositivo remoto"}
            </Dialog.Title>
            {!busy && (
              <Dialog.Close className="rounded p-1 text-muted-foreground hover:bg-muted" aria-label="Cerrar">
                <X size={16} />
              </Dialog.Close>
            )}
          </div>
          {custom ? (
            <Dialog.Description className="mt-1 text-sm text-muted-foreground">
              Esta placa lleva su propio firmware, que se conecta a oCabra para grabar. oCabra no lo instala: te da la dirección y un token
              para configurarlos en él.
            </Dialog.Description>
          ) : (
            <>
              <Dialog.Description className="mt-1 text-sm text-muted-foreground">
                Conecta la placa por USB a este ordenador. oCabra le instala un firmware que graba con su micrófono, el mismo que luego escuchará la
                palabra.
              </Dialog.Description>
              <p className="mt-2 rounded-md border border-amber-500/30 bg-amber-500/10 p-2 text-xs text-amber-200" data-testid="ww-install-warning">
                Esto <strong>borra el firmware que tenga ahora la placa</strong> y oCabra no guarda una copia. Cuando termines de grabar, tendrás que
                volver a instalarle tú su firmware de siempre desde ESPHome o Home Assistant (con el modelo de la palabra ya entrenado).
              </p>
            </>
          )}

          {!custom && !webSerialAvailable() && (
            <p className="mt-3 rounded-md border border-amber-500/30 bg-amber-500/10 p-2 text-xs text-amber-200">
              Este navegador no puede hablar con la placa por USB. Usa Chrome o Edge en un ordenador.
            </p>
          )}

          {(step === "form" || step === "error") && (
            <div className="mt-4 space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-board">Placa</label>
                <select id="ww-board" className={input} value={board} disabled={!!device} onChange={(e) => setBoard(e.target.value)}>
                  {boards.map((b) => (
                    <option key={b.id} value={b.id} disabled={!b.available && !b.customFirmware}>
                      {b.label}
                      {b.available || b.customFirmware ? "" : " (próximamente)"}
                    </option>
                  ))}
                </select>
              </div>
              {chosen && (
                <p className="rounded-md bg-muted/40 px-2.5 py-1.5 text-xs text-muted-foreground">
                  {!chosen.tested && <span className="mr-1.5 rounded bg-amber-500/20 px-1.5 py-0.5 font-medium text-amber-200">en pruebas</span>}
                  {chosen.signals ? `Avisa con: ${chosen.signals}.` : null}
                  {!chosen.tested && " Aún no se ha probado con una placa de verdad: si algo no va, dínoslo."}
                </p>
              )}
              {chosen?.pins && pins && <PinsFields pins={pins} onChange={setPins} />}
              {!device && (
                <div>
                  <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-board-name">Nombre</label>
                  <input id="ww-board-name" className={input} value={name} maxLength={80} placeholder="BOX-3 del salón" onChange={(e) => setName(e.target.value)} />
                </div>
              )}
              {custom ? (
                <>
                  {device && (
                    <p className="rounded-md border border-amber-500/30 bg-amber-500/10 p-2 text-xs text-amber-200">
                      El token anterior deja de valer y, si la placa está conectada con él, se desconecta hasta que le pongas el nuevo.
                    </p>
                  )}
                  {error && <p className="rounded-md border border-red-500/30 bg-red-500/10 p-2 text-xs text-red-200" role="alert">{error}</p>}
                  <div className="flex justify-end">
                    <button type="button" disabled={!canToken} onClick={() => void issueToken()} className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50">
                      <KeyRound size={14} /> {device ? "Generar un token nuevo" : "Dar de alta y generar el token"}
                    </button>
                  </div>
                </>
              ) : (
              <>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-ssid">WiFi (2,4 GHz)</label>
                  <input id="ww-ssid" className={input} value={ssid} maxLength={32} autoComplete="off" onChange={(e) => setSsid(e.target.value)} />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-pass">Contraseña</label>
                  <input id="ww-pass" type="password" className={input} value={password} maxLength={64} autoComplete="new-password" onChange={(e) => setPassword(e.target.value)} />
                </div>
              </div>
              <p className="text-xs text-muted-foreground">
                La contraseña solo se graba en la placa; oCabra no la guarda. La placa sale a internet a {window.location.host}: no hace falta abrir puertos.
              </p>
              {error && <p className="rounded-md border border-red-500/30 bg-red-500/10 p-2 text-xs text-red-200" role="alert">{error}</p>}
              <div className="flex justify-end">
                <button type="button" disabled={!canInstall} onClick={() => void install()} className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50">
                  <Usb size={14} /> Conectar e instalar
                </button>
              </div>
              </>
              )}
            </div>
          )}

          {step === "token" && credentials && (
            <div className="mt-4 space-y-3" data-testid="ww-device-token">
              {(
                [
                  ["Dirección", credentials.url],
                  ["Token", credentials.token],
                ] as const
              ).map(([label, value]) => (
                <div key={label}>
                  <span className="mb-1 block text-xs font-medium text-muted-foreground">{label}</span>
                  <div className="flex items-center gap-2">
                    <code className="min-w-0 flex-1 break-all rounded-md border border-border bg-background px-2 py-1.5 text-xs">{value}</code>
                    <button type="button" onClick={() => void copy(value, label)} className="rounded p-1.5 text-muted-foreground hover:bg-muted" aria-label={`Copiar ${label.toLowerCase()}`}>
                      <Copy size={14} />
                    </button>
                  </div>
                </div>
              ))}
              <p className="text-xs text-muted-foreground">
                Ponlos en la configuración del firmware de la placa. El token solo se muestra ahora: si lo pierdes, genera otro.
              </p>
              <div className="flex justify-end">
                <Dialog.Close className="rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground">Listo</Dialog.Close>
              </div>
            </div>
          )}

          {step === "flashing" && (
            <div className="mt-4 space-y-2" aria-live="polite">
              <p className="flex items-center gap-2 text-sm">
                <Loader2 size={14} className="animate-spin" />
                {progress?.stage === "writing"
                  ? `Escribiendo el firmware… ${Math.round((progress.fraction ?? 0) * 100)} %`
                  : progress?.stage === "restarting"
                    ? "Reiniciando la placa…"
                    : "Elige el puerto de la placa y espera a que conecte…"}
              </p>
              <div className="h-2 overflow-hidden rounded bg-muted">
                <div className="h-full bg-primary transition-all" style={{ width: `${Math.round((progress?.fraction ?? 0) * 100)}%` }} />
              </div>
              <p className="text-xs text-muted-foreground">No desconectes la placa ni cierres esta ventana. Si no conecta, mantén pulsado BOOT mientras la enchufas.</p>
            </div>
          )}

          {step === "waiting" && (
            <p className="mt-4 flex items-center gap-2 text-sm" aria-live="polite">
              <Loader2 size={14} className="animate-spin" /> Instalada. Esperando a que se una al WiFi y se conecte a oCabra…
            </p>
          )}

          {step === "done" && (
            <div className="mt-4 space-y-3">
              <p className="flex items-center gap-2 text-sm text-emerald-300"><CheckCircle2 size={14} /> La placa está conectada. Ya puedes grabar con ella.</p>
              <div className="flex justify-end">
                <Dialog.Close className="rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground">Listo</Dialog.Close>
              </div>
            </div>
          )}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

/** Pines del INMP441 y LED de estado (montajes propios). */
function PinsFields({ pins, onChange }: { pins: WakewordBoardPins; onChange: (p: WakewordBoardPins) => void }) {
  const num = (key: "ws" | "sck" | "sd") => (
    <div>
      <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor={`ww-pin-${key}`}>
        {key === "ws" ? "WS (L/R clock)" : key === "sck" ? "SCK (bit clock)" : "SD (datos)"}
      </label>
      <input
        id={`ww-pin-${key}`}
        type="number"
        min={0}
        max={48}
        className={input}
        value={pins[key]}
        onChange={(e) => onChange({ ...pins, [key]: Number(e.target.value) })}
      />
    </div>
  )
  const dup = new Set([pins.ws, pins.sck, pins.sd]).size !== 3
  return (
    <fieldset className="space-y-2 rounded-md border border-border p-3">
      <legend className="px-1 text-xs font-medium">Micrófono INMP441 (GPIO)</legend>
      <div className="grid grid-cols-3 gap-2">
        {num("ws")}
        {num("sck")}
        {num("sd")}
      </div>
      <div className="grid grid-cols-3 gap-2">
        <div>
          <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-pin-ch">L/R del micro</label>
          <select id="ww-pin-ch" className={input} value={pins.channel} onChange={(e) => onChange({ ...pins, channel: e.target.value as "left" | "right" })}>
            <option value="left">A GND (izquierdo)</option>
            <option value="right">A 3V3 (derecho)</option>
          </select>
        </div>
        <div>
          <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-led-type">LED de estado</label>
          <select id="ww-led-type" className={input} value={pins.ledType} onChange={(e) => onChange({ ...pins, ledType: e.target.value as WakewordBoardPins["ledType"] })}>
            <option value="none">Ninguno</option>
            <option value="rgb">RGB (WS2812)</option>
            <option value="gpio">LED simple</option>
          </select>
        </div>
        {pins.ledType !== "none" && (
          <div>
            <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-led-pin">GPIO del LED</label>
            <input id="ww-led-pin" type="number" min={0} max={48} className={input} value={pins.ledPin ?? ""} onChange={(e) => onChange({ ...pins, ledPin: e.target.value === "" ? null : Number(e.target.value) })} />
          </div>
        )}
      </div>
      {dup && <p className="text-xs text-red-300">Los tres pines del micrófono tienen que ser distintos.</p>}
      <p className="text-xs text-muted-foreground">VDD a 3V3 y GND a GND. Si se te olvidan los pines, vuelve a instalar: no hace falta compilar nada.</p>
    </fieldset>
  )
}
