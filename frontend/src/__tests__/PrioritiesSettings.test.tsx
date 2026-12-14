// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { PrioritiesSettings } from "@/components/settings/PrioritiesSettings"
import type { ServerConfig } from "@/types"

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

const CONFIG = {
  batchPriorityEnabled: true,
  batchPreemptMode: "conditional",
  batchPreemptMinElapsedS: 300,
  batchPreemptGraceS: 10,
  batchFreeSlotsPct: 1,
  batchResumeCooldownSlotsS: 120,
  batchResumeCooldownEvictionS: 300,
  batchInterJobCooldownS: 0,
  realtimePriorityEnabled: true,
  realtimeSlotReservation: "turn",
  realtimeTurnReservationMaxS: 20,
  priorityInteractiveMaxWaitS: 30,
  backgroundQueueMaxWaitS: 45,
  sessionPauseThresholdS: 120,
  sessionMaxIdleS: 900,
} as unknown as ServerConfig

describe("PrioritiesSettings", () => {
  it("saves voice, normal and batch priorities together", async () => {
    const onSave = vi.fn().mockResolvedValue(undefined)
    render(<PrioritiesSettings config={CONFIG} onSave={onSave} />)
    fireEvent.change(screen.getByDisplayValue("Por turno (recomendado)"), { target: { value: "connected" } })
    fireEvent.change(screen.getByDisplayValue("30"), { target: { value: "12,5" } })
    fireEvent.change(screen.getByDisplayValue("45"), { target: { value: "90" } })
    fireEvent.click(screen.getByRole("button", { name: /guardar prioridades/i }))
    await waitFor(() => expect(onSave).toHaveBeenCalled())
    const patch = onSave.mock.calls[0][0]
    expect(patch.realtimeSlotReservation).toBe("connected")
    expect(patch.priorityInteractiveMaxWaitS).toBe(12.5)
    expect(patch.backgroundQueueMaxWaitS).toBe(90)
    expect(patch.sessionPauseThresholdS).toBe(120)
    expect(patch.batchPreemptMode).toBe("conditional")
  })

  it("does not save an invalid number", async () => {
    const onSave = vi.fn()
    render(<PrioritiesSettings config={CONFIG} onSave={onSave} />)
    fireEvent.change(screen.getByDisplayValue("900"), { target: { value: "abc" } })
    fireEvent.click(screen.getByRole("button", { name: /guardar prioridades/i }))
    expect(onSave).not.toHaveBeenCalled()
  })
})
