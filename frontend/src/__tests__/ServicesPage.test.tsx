// @vitest-environment jsdom
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const { listServices } = vi.hoisted(() => ({ listServices: vi.fn() }))

vi.mock("@/api/client", () => ({
  api: {
    services: {
      list: listServices,
      start: vi.fn(),
      unload: vi.fn(),
      refresh: vi.fn(),
      patch: vi.fn(),
    },
  },
}))

import { Services } from "@/pages/Services"
import { useServiceStore } from "@/stores/serviceStore"
import type { ServiceState } from "@/types"

function service(over: Partial<ServiceState> & { serviceId: string; displayName: string }): ServiceState {
  return {
    serviceType: "comfyui",
    uiUrl: "https://example.test/comfy",
    preferredGpu: 1,
    idleUnloadAfterSeconds: 600,
    enabled: true,
    serviceAlive: true,
    runtimeLoaded: false,
    status: "idle",
    activeModelRef: null,
    lastActivityAt: null,
    lastHealthCheckAt: null,
    detail: null,
    isGenerating: false,
    queueDepth: 0,
    vramUsedMb: null,
    gpuUtilPct: null,
    cpuPct: null,
    memUsedMb: null,
    memLimitMb: null,
    ...over,
  }
}

function renderPage() {
  return render(
    <MemoryRouter>
      <Services />
    </MemoryRouter>,
  )
}

describe("página Services", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    useServiceStore.setState({ services: {} })
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it("pinta cada servicio y cuenta los que están en línea y generando", async () => {
    listServices.mockResolvedValue([
      service({ serviceId: "comfyui", displayName: "ComfyUI", isGenerating: true, status: "active" }),
      service({ serviceId: "a1111", displayName: "Automatic1111", serviceAlive: false, status: "unreachable" }),
      service({ serviceId: "acestep", displayName: "ACE-Step", enabled: false, status: "disabled" }),
    ])
    renderPage()

    expect(await screen.findByText("ComfyUI")).toBeTruthy()
    expect(screen.getByText("Automatic1111")).toBeTruthy()
    expect(screen.getByText("ACE-Step")).toBeTruthy()
    expect(screen.getByText("3 total")).toBeTruthy()
    // En línea = habilitado y vivo; uno caído y otro deshabilitado no cuentan.
    expect(screen.getByText("1 online")).toBeTruthy()
    expect(screen.getByText("1 generando")).toBeTruthy()
    expect(screen.queryByText("Sin servicios configurados")).toBeNull()
  })

  it("sin servicios explica dónde se definen", async () => {
    listServices.mockResolvedValue([])
    renderPage()

    await waitFor(() => expect(listServices).toHaveBeenCalled())
    expect(screen.getByText("Sin servicios configurados")).toBeTruthy()
    expect(screen.queryByText(/total$/)).toBeNull()
  })

  it("si un refresco falla conserva lo que ya se veía", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {})
    listServices.mockResolvedValueOnce([service({ serviceId: "comfyui", displayName: "ComfyUI" })])
    renderPage()
    expect(await screen.findByText("ComfyUI")).toBeTruthy()

    listServices.mockRejectedValueOnce(new Error("502"))
    // La tarjeta tiene su propio «Actualizar»; el de la página va primero.
    fireEvent.click(screen.getAllByRole("button", { name: "Actualizar" })[0])

    await waitFor(() => expect(listServices).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(warn).toHaveBeenCalled())
    expect(screen.getByText("ComfyUI")).toBeTruthy()
    expect(screen.getByText("1 total")).toBeTruthy()
    warn.mockRestore()
  })

  it("se refresca solo cada 10 s y deja de hacerlo al salir", async () => {
    vi.useFakeTimers()
    listServices.mockResolvedValue([])
    const { unmount } = renderPage()
    expect(listServices).toHaveBeenCalledTimes(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000)
    })
    expect(listServices).toHaveBeenCalledTimes(2)

    unmount()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000)
    })
    expect(listServices).toHaveBeenCalledTimes(2)
  })
})
