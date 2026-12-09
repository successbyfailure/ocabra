import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { DeviceRecorder, TAKE_MS, levelPercent } from "@/pages/training/wakeword/devices/DeviceRecorder"
import { chipMatches } from "@/pages/training/wakeword/devices/flashBoard"
import { DevicesTab, lastSeenText } from "@/pages/training/wakeword/devices/DevicesTab"
import { chartPath } from "@/pages/training/wakeword/devices/LiveTest"
import type { WakewordDevice, WakewordJob } from "@/types/wakeword"

const { get, monitor, capture, list, setsList } = vi.hoisted(() => ({
  get: vi.fn(),
  monitor: vi.fn(),
  capture: vi.fn(),
  list: vi.fn(),
  setsList: vi.fn(),
}))
vi.mock("@/api/client", () => ({
  api: {
    training: {
      wakeword: {
        devices: { get, monitor, capture, list, listenUrl: () => "/sse" },
        sampleSets: { list: setsList, create: vi.fn(), upload: vi.fn() },
      },
    },
  },
}))

const box: WakewordDevice = {
  id: "d1",
  name: "BOX-3 del salón",
  board: "esp32-s3-box-3",
  boardLabel: "ESP32-S3-BOX-3",
  customFirmware: false,
  mac: null,
  firmware: "0.1.0",
  lastSeenAt: null,
  online: true,
  monitor: true,
  recording: false,
  levelDbfs: -30,
  buttonAt: null,
  gain: { db: 24, dbMin: 0, dbMax: 37.5, factor: 1 },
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
    // «ESP32» a secas: la familia clásica (Atom Echo = PICO-D4), no las S3/C3
    expect(chipMatches("ESP32-PICO-D4 (revision v1.1)", "ESP32")).toBe(true)
    expect(chipMatches("ESP32-D0WD-V3 (revision v3.1)", "ESP32")).toBe(true)
    expect(chipMatches("ESP32-S3 (QFN56) (revision v0.2)", "ESP32")).toBe(false)
    expect(chipMatches("ESP32-C3 (QFN32) (revision v0.4)", "ESP32")).toBe(false)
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
    expect(capture).toHaveBeenCalledWith("d1", TAKE_MS, 3)
    expect(onRecorded.mock.calls[0][0]).toBe(wav)
    expect(onRecorded.mock.calls[0][1]).toMatch(/^placa-\d+\.wav$/)
    unmount()
    expect(monitor).toHaveBeenLastCalledWith("d1", false)
  })
})

describe("pestaña de placas", () => {
  it("lista las placas con su estado y, con una elegida, la prueba en directo y el ruido", async () => {
    list.mockResolvedValue([box, { ...box, id: "d2", name: "Atom", online: false, lastSeenAt: null }])
    setsList.mockResolvedValue([])
    get.mockResolvedValue(box)
    monitor.mockResolvedValue(box)
    const done = { id: "j1", status: "completed", wakeWord: "Oye Pepe", name: "Oye Pepe" } as unknown as WakewordJob
    render(<DevicesTab jobs={[done]} />)
    await waitFor(() => expect(screen.getByText("BOX-3 del salón")).toBeTruthy())
    expect(screen.getByText("Conectada")).toBeTruthy()
    expect(screen.getByText("Nunca se ha conectado")).toBeTruthy()
    // Elige la conectada: aparecen la prueba en directo (con la palabra terminada) y el ruido
    expect(screen.getByText(/Probar una palabra en directo/)).toBeTruthy()
    expect(screen.getByRole("option", { name: "«Oye Pepe»" })).toBeTruthy()
    expect(screen.getByText("Grabar el ruido de la casa")).toBeTruthy()
  })

  it("textos y gráfica", () => {
    expect(lastSeenText({ ...box, online: false, lastSeenAt: null })).toBe("Nunca se ha conectado")
    expect(chartPath([{ t: 10, p: 0 }, { t: 20, p: 1 }], 20)).toBe("M50.00,100.00 L100.00,0.00")
    expect(chartPath([], 0)).toBe("")
  })
})

describe("calibrar el micrófono", () => {
  it("YAML de ESPHome con la ganancia elegida", async () => {
    const { esphomeGainYaml } = await import("@/pages/training/wakeword/devices/MicCalibration")
    expect(esphomeGainYaml({ db: 30, dbMin: 0, dbMax: 37.5, factor: 1 })).toContain("mic_gain: 30dB")
    expect(esphomeGainYaml({ db: 30, dbMin: 0, dbMax: 37.5, factor: 1 })).not.toContain("gain_factor")
    expect(esphomeGainYaml({ db: null, dbMin: null, dbMax: null, factor: 4 })).toContain("gain_factor: 4")
    expect(esphomeGainYaml(null)).toBe("")
  })
})
