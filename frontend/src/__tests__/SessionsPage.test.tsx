// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  list: vi.fn(),
  kill: vi.fn(),
  toastSuccess: vi.fn(),
  toastError: vi.fn(),
}))

vi.mock("sonner", () => ({ toast: { success: mocks.toastSuccess, error: mocks.toastError } }))

vi.mock("@/api/client", () => ({
  api: { sessions: { list: mocks.list, kill: mocks.kill } },
}))

import type { RealtimeSessionInfo } from "@/api/client"
import { Sessions } from "@/pages/Sessions"

const NOW = new Date("2026-12-23T12:00:00Z").getTime()

function session(over: Partial<RealtimeSessionInfo> & { sessionId: string }): RealtimeSessionInfo {
  return {
    userId: "ana",
    apiKeyName: "glados-box3",
    workersHeld: [],
    startedAt: new Date(NOW - 2 * 3600_000 - 5 * 60_000).toISOString(),
    lastActivityAt: new Date(NOW - 42_000).toISOString(),
    isPaused: false,
    isZombie: false,
    ...over,
  }
}

describe("página Sesiones Realtime", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.spyOn(Date, "now").mockReturnValue(NOW)
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("lista las sesiones con los workers que retienen, su antigüedad y estado", async () => {
    mocks.list.mockResolvedValue([
      session({ sessionId: "sess_abcdef1234567890", workersHeld: ["whisper/large-v3", "piper/es_ES"] }),
      session({ sessionId: "sess_pausada0000000", isPaused: true, userId: null, apiKeyName: null }),
      session({ sessionId: "sess_zombie00000000", isZombie: true, isPaused: true }),
    ])
    render(<Sessions />)

    const row = (await screen.findByText("sess_abcdef1…")).closest("tr")!
    expect(within(row).getByText("whisper/large-v3")).toBeTruthy()
    expect(within(row).getByText("piper/es_ES")).toBeTruthy()
    expect(within(row).getByText("glados-box3")).toBeTruthy()
    expect(within(row).getByText("hace 2h5m")).toBeTruthy()
    expect(within(row).getByText("hace 42s")).toBeTruthy()
    expect(within(row).getByText("Activa")).toBeTruthy()
    const paused = screen.getByText("sess_pausada…").closest("tr")!
    expect(within(paused).getByText("Pausada")).toBeTruthy()
    expect(within(paused).getAllByText("—")).toHaveLength(2) // sin usuario ni key
    // Zombie gana a pausada: es lo que el barrendero va a tirar.
    expect(within(screen.getByText("sess_zombie0…").closest("tr")!).getByText("Zombie")).toBeTruthy()
  })

  it("sin sesiones lo dice", async () => {
    mocks.list.mockResolvedValue([])
    render(<Sessions />)
    expect(await screen.findByText("No hay sesiones Realtime activas ahora mismo.")).toBeTruthy()
    expect(screen.queryByRole("table")).toBeNull()
  })

  it("un error de la API se muestra y no se confunde con la lista vacía", async () => {
    mocks.list.mockRejectedValue(new Error("403: Role 'model_manager' or higher required"))
    render(<Sessions />)
    expect(await screen.findByText("403: Role 'model_manager' or higher required")).toBeTruthy()
    expect(screen.queryByText("No hay sesiones Realtime activas ahora mismo.")).toBeNull()
  })

  it("Kill pide confirmación, termina la sesión y recarga", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true)
    mocks.list
      .mockResolvedValueOnce([session({ sessionId: "sess_abcdef1234567890" })])
      .mockResolvedValueOnce([])
    mocks.kill.mockResolvedValue(undefined)
    render(<Sessions />)

    fireEvent.click(await screen.findByRole("button", { name: /Kill/ }))

    expect(confirm).toHaveBeenCalledWith(expect.stringContaining("sess_abcdef1234567890"))
    await waitFor(() => expect(mocks.kill).toHaveBeenCalledWith("sess_abcdef1234567890"))
    expect(await screen.findByText("No hay sesiones Realtime activas ahora mismo.")).toBeTruthy()
    expect(mocks.toastSuccess).toHaveBeenCalledWith("Sesión terminada")
  })

  it("si se cancela la confirmación no se termina nada", async () => {
    vi.spyOn(window, "confirm").mockReturnValue(false)
    mocks.list.mockResolvedValue([session({ sessionId: "sess_abcdef1234567890" })])
    render(<Sessions />)

    fireEvent.click(await screen.findByRole("button", { name: /Kill/ }))
    expect(mocks.kill).not.toHaveBeenCalled()
  })

  it("si Kill falla lo cuenta y la sesión sigue en la lista", async () => {
    vi.spyOn(window, "confirm").mockReturnValue(true)
    mocks.list.mockResolvedValue([session({ sessionId: "sess_abcdef1234567890" })])
    mocks.kill.mockRejectedValue(new Error("404 session not found"))
    render(<Sessions />)

    fireEvent.click(await screen.findByRole("button", { name: /Kill/ }))

    await waitFor(() =>
      expect(mocks.toastError).toHaveBeenCalledWith("No se pudo terminar: 404 session not found"),
    )
    expect(screen.getByText("sess_abcdef1…")).toBeTruthy()
    expect((screen.getByRole("button", { name: /Kill/ }) as HTMLButtonElement).disabled).toBe(false)
  })
})
