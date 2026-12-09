import { useEffect, useState } from "react"
import { api } from "@/api/client"
import type { WakewordDevice } from "@/types/wakeword"

const LEVEL_POLL_MS = 300

/** dBFS → 0–100 % para el medidor (−60 dB = vacío). */
export function levelPercent(dbfs: number | null): number {
  if (dbfs == null) return 0
  return Math.max(0, Math.min(100, ((dbfs + 60) / 60) * 100))
}

/**
 * Estado de una placa al día y su medidor de nivel encendido mientras el
 * componente esté montado (y vuelto a encender si la placa se reconecta).
 */
export function useDeviceLive(device: WakewordDevice): WakewordDevice {
  const [state, setState] = useState<WakewordDevice>(device)
  useEffect(() => {
    let alive = true
    const devices = api.training.wakeword.devices
    void devices.monitor(device.id, true).catch(() => undefined)
    const timer = window.setInterval(() => {
      void devices
        .get(device.id)
        .then((d) => {
          if (!alive) return
          setState(d)
          if (d.online && !d.monitor) void devices.monitor(device.id, true).catch(() => undefined)
        })
        .catch(() => undefined)
    }, LEVEL_POLL_MS)
    return () => {
      alive = false
      window.clearInterval(timer)
      void devices.monitor(device.id, false).catch(() => undefined)
    }
  }, [device.id])
  return state
}

/** Barra de nivel del micrófono de la placa. */
export function LevelMeter({ dbfs, label }: { dbfs: number | null; label: string }) {
  const pct = levelPercent(dbfs)
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs text-muted-foreground">
        <span>{label}</span>
        <span className="tabular-nums">{dbfs != null ? `${dbfs.toFixed(0)} dB` : "…"}</span>
      </div>
      <div className="h-3 overflow-hidden rounded bg-muted" role="meter" aria-label="Nivel del micrófono" aria-valuemin={-60} aria-valuemax={0} aria-valuenow={dbfs ?? -60}>
        <div className={`h-full transition-[width] duration-200 ${pct > 92 ? "bg-red-500" : pct > 70 ? "bg-amber-400" : "bg-emerald-500"}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  )
}
