import { useCallback, useEffect, useState } from "react"
import { Cpu, Plus, RefreshCw } from "lucide-react"
import { api } from "@/api/client"
import type { WakewordDevice } from "@/types/wakeword"
import { InstallBoardDialog } from "./InstallBoardDialog"

const LIST_POLL_MS = 5000

/**
 * Con qué micrófono se graba: el del navegador o el de una placa del usuario
 * (y desde aquí se instala una nueva). ``value`` es el id de la placa o
 * ``null`` para el navegador.
 */
export function MicSourcePicker({
  value,
  onChange,
}: {
  value: WakewordDevice | null
  onChange: (device: WakewordDevice | null) => void
}) {
  const [devices, setDevices] = useState<WakewordDevice[]>([])
  const [installing, setInstalling] = useState<{ device: WakewordDevice | null } | null>(null)

  const load = useCallback(async () => {
    try {
      setDevices(await api.training.wakeword.devices.list())
    } catch {
      setDevices([])
    }
  }, [])

  useEffect(() => {
    void load()
    const timer = window.setInterval(() => void load(), LIST_POLL_MS)
    return () => window.clearInterval(timer)
  }, [load])

  return (
    <div className="flex flex-wrap items-end gap-2" data-testid="ww-mic-source">
      <div>
        <label className="mb-1 block text-xs font-medium text-muted-foreground" htmlFor="ww-mic">Grabar con</label>
        <select
          id="ww-mic"
          className="rounded-md border border-border bg-background px-3 py-1.5 text-sm"
          value={value?.id ?? ""}
          onChange={(e) => onChange(devices.find((d) => d.id === e.target.value) ?? null)}
        >
          <option value="">El micrófono de este navegador</option>
          {devices.map((d) => (
            <option key={d.id} value={d.id}>
              {d.name} · {d.boardLabel} {d.online ? "(conectada)" : "(desconectada)"}
            </option>
          ))}
        </select>
      </div>
      {value && (
        <button type="button" onClick={() => setInstalling({ device: value })} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1.5 text-xs hover:bg-muted" title="Otro WiFi o firmware nuevo">
          <RefreshCw size={12} /> Reinstalar
        </button>
      )}
      <button type="button" onClick={() => setInstalling({ device: null })} className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1.5 text-xs hover:bg-muted">
        <Plus size={12} /> <Cpu size={12} /> Instalar un dispositivo remoto
      </button>
      <InstallBoardDialog
        open={installing != null}
        device={installing?.device ?? null}
        onOpenChange={(o) => !o && setInstalling(null)}
        onInstalled={(d) => {
          void load()
          onChange(d)
        }}
      />
    </div>
  )
}
