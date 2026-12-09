// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { ConfigOverrides } from "@/components/settings/ConfigOverrides"
import { MultiGpuLoadSettings } from "@/components/settings/MultiGpuLoadSettings"
import type { GPUState, ServerConfig } from "@/types"

const { overrides, resetOverride } = vi.hoisted(() => ({
  overrides: vi.fn(),
  resetOverride: vi.fn(),
}))

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock("@/api/client", () => ({ api: { config: { overrides, resetOverride } } }))

describe("ConfigOverrides", () => {
  it("lists panel-saved values with their fallback and resets one", async () => {
    overrides
      .mockResolvedValueOnce([
        { key: "idle_timeout_seconds", location: "Ajustes → General", value: 900, fallback: 300, fallbackSource: "default", resettable: true },
        { key: "ollama_num_parallel", location: "Backends", value: 1, fallback: 2, fallbackSource: "env", resettable: false },
      ])
      .mockResolvedValueOnce([])
    resetOverride.mockResolvedValue({ key: "idle_timeout_seconds", value: 300, source: "default" })
    const onReset = vi.fn()
    render(<ConfigOverrides onReset={onReset} />)

    expect(await screen.findByText("IDLE_TIMEOUT_SECONDS")).toBeTruthy()
    expect(screen.getByText("se cambia en su página")).toBeTruthy()
    fireEvent.click(screen.getByLabelText("Volver al original idle_timeout_seconds"))
    await waitFor(() => expect(resetOverride).toHaveBeenCalledWith("idle_timeout_seconds"))
    await waitFor(() => expect(onReset).toHaveBeenCalled())
    expect(await screen.findByText(/Ningún ajuste cambiado/)).toBeTruthy()
  })

  it("hides itself when the API refuses (not an admin)", async () => {
    overrides.mockRejectedValueOnce(new Error("403"))
    const { container } = render(<ConfigOverrides />)
    await waitFor(() => expect(overrides).toHaveBeenCalled())
    expect(container.querySelector("[data-testid=config-overrides]")).toBeNull()
  })
})

describe("MultiGpuLoadSettings", () => {
  const gpu = (index: number, name: string) => ({ index, name, totalVramMb: 12288 }) as unknown as GPUState
  const config = { llamaCppMultiGpuReserveMb: { "0": 3300 }, llamaCppReturnToInitialSeconds: 120 } as unknown as ServerConfig

  it("only shows with two or more GPUs", () => {
    const { container } = render(<MultiGpuLoadSettings gpus={[gpu(0, "A")]} config={config} onSave={vi.fn()} />)
    expect(container.innerHTML).toBe("")
  })

  it("saves the reserve per GPU, dropping zeros", async () => {
    const onSave = vi.fn().mockResolvedValue(undefined)
    render(<MultiGpuLoadSettings gpus={[gpu(0, "RTX 3060"), gpu(1, "RTX 3090")]} config={config} onSave={onSave} />)
    expect((screen.getByLabelText("Reserva GPU 0") as HTMLInputElement).value).toBe("3300")
    fireEvent.change(screen.getByLabelText("Reserva GPU 1"), { target: { value: "0" } })
    fireEvent.change(screen.getByLabelText("Reserva GPU 0"), { target: { value: "2500" } })
    fireEvent.click(screen.getByText("Guardar carga multi-GPU"))
    await waitFor(() =>
      expect(onSave).toHaveBeenCalledWith({ llamaCppMultiGpuReserveMb: { "0": 2500 }, llamaCppReturnToInitialSeconds: 120 }),
    )
  })
})
