import { useCallback, useEffect, useState } from "react"
import { Cpu, Home, KeyRound, Plus, RefreshCw, SlidersHorizontal, Trash2, Zap } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import { SectionCard, StatusChip } from "@/components/common/SectionCard"
import { ConfirmDialog } from "@/components/common/ConfirmDialog"
import type { WakewordDevice, WakewordJob, WakewordSampleSet } from "@/types/wakeword"
import { InlineName } from "../InlineName"
import { DeviceRecorder } from "./DeviceRecorder"
import { InstallBoardDialog } from "./InstallBoardDialog"
import { LiveTest } from "./LiveTest"
import { MicCalibration } from "./MicCalibration"

const POLL_MS = 4000
const input = "rounded-md border border-border bg-background px-3 py-1.5 text-sm"

export function lastSeenText(device: WakewordDevice): string {
  if (device.online) return "Conectada"
  if (!device.lastSeenAt) return "Nunca se ha conectado"
  return `Vista ${new Date(device.lastSeenAt).toLocaleString()}`
}

/**
 * Las placas del usuario: instalarlas, ver si están conectadas y, con una
 * elegida, grabar el ruido de la casa con su micrófono o probar en directo
 * una palabra ya entrenada.
 */
export function DevicesTab({ jobs }: { jobs: WakewordJob[] }) {
  const [devices, setDevices] = useState<WakewordDevice[] | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [installing, setInstalling] = useState<{ device: WakewordDevice | null } | null>(null)
  const [confirmDelete, setConfirmDelete] = useState<WakewordDevice | null>(null)

  const load = useCallback(async () => {
    try {
      const list = await api.training.wakeword.devices.list()
      setDevices(list)
      setSelectedId((id) => (id && list.some((d) => d.id === id) ? id : (list.find((d) => d.online) ?? list[0])?.id ?? null))
    } catch {
      setDevices([])
    }
  }, [])

  useEffect(() => {
    void load()
    const timer = window.setInterval(() => void load(), POLL_MS)
    return () => window.clearInterval(timer)
  }, [load])

  const selected = devices?.find((d) => d.id === selectedId) ?? null

  const rename = async (device: WakewordDevice, name: string) => {
    await api.training.wakeword.devices.rename(device.id, name)
    await load()
  }

  const remove = async (device: WakewordDevice) => {
    try {
      await api.training.wakeword.devices.remove(device.id)
      await load()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo borrar el dispositivo")
    }
  }

  return (
    <div className="space-y-4" data-testid="ww-devices-tab">
      <SectionCard
        icon={Cpu}
        title="Tus dispositivos remotos"
        description="Placas ESP con el firmware grabadora de oCabra: graban, calibran y prueban con su propio micrófono, el mismo que luego escuchará la palabra."
        actions={
          <button type="button" onClick={() => setInstalling({ device: null })} className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground">
            <Plus size={14} /> Instalar un dispositivo
          </button>
        }
      >
        {devices === null ? (
          <p className="text-sm text-muted-foreground">Cargando…</p>
        ) : devices.length === 0 ? (
          <p className="text-sm text-muted-foreground">
            Aún no tienes ninguno. Conecta una placa (BOX-3, Atom Echo, Waveshare o un ESP32 con INMP441) por USB a este ordenador y pulsa «Instalar un dispositivo»: en un par de minutos graba para oCabra.
          </p>
        ) : (
          <ul className="space-y-2">
            {devices.map((d) => (
              <li
                key={d.id}
                className={`flex flex-wrap items-center gap-3 rounded-lg border px-3 py-2 ${d.id === selectedId ? "border-primary bg-primary/5" : "border-border hover:bg-muted/40"}`}
              >
                <button type="button" onClick={() => setSelectedId(d.id)} className="flex min-w-0 flex-1 items-center gap-3 text-left" aria-pressed={d.id === selectedId}>
                  <Cpu size={18} className={d.online ? "text-emerald-300" : "text-muted-foreground"} />
                  <span className="min-w-0">
                    <InlineName value={d.name} ariaLabel={`Cambiar el nombre de ${d.name}`} onSave={(name) => rename(d, name)}>
                      <span className="block truncate font-medium">{d.name}</span>
                    </InlineName>
                    <span className="block text-xs text-muted-foreground">
                      {d.boardLabel}
                      {d.firmware ? ` · firmware ${d.firmware}` : ""}
                      {d.mac ? ` · ${d.mac}` : ""}
                    </span>
                  </span>
                </button>
                <StatusChip tone={d.online ? (d.recording ? "bad" : "ok") : "idle"}>{d.online && d.recording ? "Grabando" : lastSeenText(d)}</StatusChip>
                {d.customFirmware ? (
                  <button type="button" onClick={() => setInstalling({ device: d })} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted" title="Dirección y token nuevo para su firmware">
                    <KeyRound size={12} /> Nuevo token
                  </button>
                ) : (
                  <button type="button" onClick={() => setInstalling({ device: d })} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs hover:bg-muted" title="Otro WiFi o firmware nuevo">
                    <RefreshCw size={12} /> Reinstalar
                  </button>
                )}
                <button type="button" onClick={() => setConfirmDelete(d)} className="rounded p-1.5 text-muted-foreground hover:bg-muted" aria-label={`Borrar ${d.name}`}>
                  <Trash2 size={14} />
                </button>
              </li>
            ))}
          </ul>
        )}
      </SectionCard>

      {selected && (
        <>
          <SectionCard
            icon={SlidersHorizontal}
            tone="violet"
            title={`Ajustar el micrófono de «${selected.name}»`}
            description="Tres medidas cortas (silencio, la palabra de cerca y de lejos) y oCabra te dice si subir o bajar la ganancia. Hazlo antes de grabar muestras."
          >
            <MicCalibration key={selected.id} device={selected} />
          </SectionCard>

          <SectionCard
            icon={Zap}
            tone="amber"
            title={`Probar una palabra en directo con «${selected.name}»`}
            description="La placa escucha y oCabra pasa su audio por el modelo, como haría ESPHome. Ves la puntuación y cada vez que se activaría."
          >
            <LiveTest key={selected.id} device={selected} jobs={jobs} />
          </SectionCard>

          <SectionCard
            icon={Home}
            tone="sky"
            title="Grabar el ruido de la casa"
            description="Minutos de la vida normal de la habitación (tele, conversación, cocina) donde va a estar la placa. Es lo que más baja las falsas activaciones."
          >
            {selected.online ? <AmbientRecorder device={selected} /> : <DeviceRecorder device={selected} mode="long" onRecorded={() => undefined} />}
          </SectionCard>
        </>
      )}

      <InstallBoardDialog
        open={installing != null}
        device={installing?.device ?? null}
        onOpenChange={(o) => !o && setInstalling(null)}
        onInstalled={(d) => {
          setSelectedId(d.id)
          void load()
        }}
      />
      <ConfirmDialog
        open={confirmDelete !== null}
        onOpenChange={(o) => !o && setConfirmDelete(null)}
        title="Olvidar el dispositivo"
        description={`«${confirmDelete?.name ?? ""}» deja de poder conectarse a oCabra. Las grabaciones que hizo se quedan.`}
        variant="danger"
        confirmLabel="Olvidar"
        onConfirm={() => confirmDelete && void remove(confirmDelete)}
      />
    </div>
  )
}

/** Elegir (o crear) un conjunto de ambiente y grabar en él con la placa. */
function AmbientRecorder({ device }: { device: WakewordDevice }) {
  const [sets, setSets] = useState<WakewordSampleSet[]>([])
  const [setId, setSetId] = useState("")
  const [newName, setNewName] = useState("")

  const load = useCallback(async () => {
    const all = await api.training.wakeword.sampleSets.list().catch(() => [] as WakewordSampleSet[])
    const ambient = all.filter((s) => s.kind === "ambient")
    setSets(ambient)
    setSetId((id) => id || ambient[0]?.id || "")
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  const create = async () => {
    const name = newName.trim() || `${device.name} · ${new Date().toLocaleDateString()}`
    try {
      const set = await api.training.wakeword.sampleSets.create({ name, kind: "ambient", language: "es" })
      setNewName("")
      await load()
      setSetId(set.id)
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "No se pudo crear el conjunto")
    }
  }

  const chosen = sets.find((s) => s.id === setId)
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-2">
        <div>
          <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-amb-set">Guardar en</label>
          <select id="ww-amb-set" className={input} value={setId} onChange={(e) => setSetId(e.target.value)}>
            {sets.length === 0 && <option value="">(crea un conjunto)</option>}
            {sets.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name} · {Math.round(s.totalSeconds / 60)} min
              </option>
            ))}
          </select>
        </div>
        <input className={input} value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="Nuevo conjunto (p. ej. salón)" aria-label="Nombre del conjunto nuevo" />
        <button type="button" onClick={() => void create()} className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1.5 text-xs hover:bg-muted">
          <Plus size={12} /> Crear
        </button>
      </div>
      {chosen ? (
        <DeviceRecorder
          key={`${device.id}-${chosen.id}`}
          device={device}
          mode="long"
          onRecorded={async (blob, filename) => {
            await api.training.wakeword.sampleSets.upload(chosen.id, [blob], device.name, filename)
            await load()
          }}
        />
      ) : (
        <p className="text-sm text-muted-foreground">Crea un conjunto de ambiente para guardar lo que grabe la placa; luego se elige al entrenar.</p>
      )}
    </div>
  )
}
