import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { DeviceRecorder, TAKE_MS, levelPercent } from "@/pages/training/wakeword/devices/DeviceRecorder"
import { chipMatches } from "@/pages/training/wakeword/devices/flashBoard"
import type { WakewordDevice } from "@/types/wakeword"

const { get, monitor, capture } = vi.hoisted(() => ({ get: vi.fn(), monitor: vi.fn(), capture: vi.fn() }))
vi.mock("@/api/client", () => ({ api: { training: { wakeword: { devices: { get, monitor, capture } } } } }))

const box: WakewordDevice = {
  id: "d1",
  name: "BOX-3 del salón",
  board: "esp32-s3-box-3",
  boardLabel: "ESP32-S3-BOX-3",
  mac: null,
  firmware: "0.1.0",
  lastSeenAt: null,
  online: true,
  monitor: true,
  recording: false,
  levelDbfs: -30,
}

afterEach(() => {
  vi.clearAllMocks()
  vi.useRealTimers()
})

describe("placas grabadoras", () => {
  it("medidor de nivel y chip", () => {
    expect(levelPercent(null)).toBe(0)
    expect(levelPercent(-60)).toBe(0)
    expect(levelPercent(-30)).toBe(50)
    expect(levelPercent(3)).toBe(100)
    expect(chipMatches("ESP32-S3 (QFN56) (revision v0.2)", "ESP32-S3")).toBe(true)
    expect(chipMatches("ESP32-D0WD-V3 (revision v3.1)", "ESP32-S3")).toBe(false)
  })

  it("una placa desconectada lo dice y no deja grabar", () => {
    monitor.mockResolvedValue(box)
    render(<DeviceRecorder device={{ ...box, online: false }} mode="take" onRecorded={vi.fn()} />)
    expect(screen.getByTestId("ww-device-offline").textContent).toContain("no está conectada")
    expect(screen.queryByRole("button", { name: /Grabar en la placa/ })).toBeNull()
  })

  it("toma: enciende el medidor, cuenta atrás y entrega el WAV de la placa", async () => {
    vi.useFakeTimers()
    monitor.mockResolvedValue(box)
    get.mockResolvedValue(box)
    const wav = new Blob([new Uint8Array(44)], { type: "audio/wav" })
    capture.mockResolvedValue(wav)
    const onRecorded = vi.fn()
    const { unmount } = render(<DeviceRecorder device={box} mode="take" onRecorded={onRecorded} />)
    expect(monitor).toHaveBeenCalledWith("d1", true)
    fireEvent.click(screen.getByRole("button", { name: /Grabar en la placa/ }))
    expect(screen.getByText("3")).toBeTruthy()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2200)
    })
    vi.useRealTimers()
    await waitFor(() => expect(onRecorded).toHaveBeenCalledTimes(1))
    expect(capture).toHaveBeenCalledWith("d1", TAKE_MS)
    expect(onRecorded.mock.calls[0][0]).toBe(wav)
    expect(onRecorded.mock.calls[0][1]).toMatch(/^placa-\d+\.wav$/)
    unmount()
    expect(monitor).toHaveBeenLastCalledWith("d1", false)
  })
})
