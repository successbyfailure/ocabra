// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  listAll: vi.fn(),
  modelsList: vi.fn(),
  routingStats: vi.fn(),
  update: vi.fn(),
  remove: vi.fn(),
  createRouter: vi.fn(),
  toastSuccess: vi.fn(),
  toastError: vi.fn(),
}))

vi.mock("sonner", () => ({ toast: { success: mocks.toastSuccess, error: mocks.toastError } }))
vi.mock("@/api/client", () => ({
  api: {
    profiles: {
      listAll: mocks.listAll,
      update: mocks.update,
      delete: mocks.remove,
      createRouter: mocks.createRouter,
      rename: vi.fn(),
      clone: vi.fn(),
    },
    models: { list: mocks.modelsList },
    routingStats: mocks.routingStats,
  },
}))

import { Routers } from "@/pages/Routers"
import type { ModelProfile, ModelState } from "@/types"

function profile(over: Partial<ModelProfile> & { profileId: string }): ModelProfile {
  return {
    profileKind: "execution",
    baseModelId: `llamacpp_mks/${over.profileId}`,
    displayName: null,
    description: null,
    category: "llm",
    loadOverrides: null,
    requestDefaults: null,
    assets: null,
    enabled: true,
    isDefault: true,
    routingTargets: null,
    runtimePolicy: null,
    runtimePresets: [],
    aliases: [],
    createdAt: null,
    updatedAt: null,
    ...over,
  }
}

const model = (modelId: string, over: Record<string, unknown> = {}) =>
  ({ modelId, displayName: modelId, status: "configured", ...over }) as unknown as ModelState

const ROUTER = profile({
  profileId: "recomendado",
  profileKind: "router",
  baseModelId: "llamacpp_mks/gemma4:26b",
  displayName: "Recomendado",
  description: "El mejor que esté cargado",
  routingTargets: ["gemma4:26b", "qwen3.8:27b", "borrado:1b", "pod-model:70b"],
})

function rowOf(targetId: string) {
  return screen.getByText(targetId, { selector: "code" }).closest("li")!
}

function order() {
  return Array.from(document.querySelectorAll("ol li code")).map((c) => c.textContent)
}

describe("página Routers", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.listAll.mockResolvedValue([
      ROUTER,
      profile({ profileId: "gemma4:26b" }),
      profile({ profileId: "qwen3.8:27b" }),
      profile({ profileId: "nemotron:30b" }),
      profile({ profileId: "apagado:7b", enabled: false }),
    ])
    mocks.modelsList.mockResolvedValue([
      model("llamacpp_mks/gemma4:26b", { status: "loaded" }),
      model("llamacpp_mks/qwen3.8:27b", { status: "error", errorMessage: "CUDA out of memory" }),
      model("pod-model:70b", { federation: { remote: true, loadedOn: ["runpod-1"], nodeName: "runpod-1" } }),
    ])
    mocks.routingStats.mockResolvedValue({
      routers: [
        {
          routerProfileId: "recomendado",
          total: 1234,
          targets: [{ modelId: "gemma4:26b", count: 1000, okCount: 990, avgDurationMs: 800, share: 0.81 }],
        },
      ],
    })
    mocks.update.mockResolvedValue({})
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("pinta cada router con sus destinos en orden, su estado y su reparto", async () => {
    render(<Routers />)

    expect(await screen.findByText("recomendado", { selector: "code" })).toBeTruthy()
    expect(screen.getByText("— Recomendado")).toBeTruthy()
    expect(screen.getByText("El mejor que esté cargado")).toBeTruthy()
    expect(order()).toEqual(["gemma4:26b", "qwen3.8:27b", "borrado:1b", "pod-model:70b"])
    expect(within(rowOf("gemma4:26b")).getByText("loaded")).toBeTruthy()
    expect(within(rowOf("gemma4:26b")).getByText("81% 7d")).toBeTruthy()
    expect(within(rowOf("qwen3.8:27b")).getByText("error")).toBeTruthy()
    expect(within(rowOf("qwen3.8:27b")).getByText("CUDA out of memory")).toBeTruthy()
    // Un destino que solo tiene un nodo de la federación.
    expect(within(rowOf("pod-model:70b")).getByText("remoto · cargado")).toBeTruthy()
    expect(within(rowOf("pod-model:70b")).getByText("en runpod-1")).toBeTruthy()
    // Uno que ya no existe: avisado y saltado.
    expect(within(rowOf("borrado:1b")).getByText("no disponible")).toBeTruthy()
    expect(screen.getByText("1 destino ya no existe o su nodo no está en línea; el router lo salta.")).toBeTruthy()
    expect(screen.getByText(/Últimos 7d: 1234 peticiones, 1 destinos servidos/)).toBeTruthy()
    // Solo los routers tienen tarjeta.
    expect(screen.queryByText("nemotron:30b", { selector: "code" })).toBeNull()
  })

  it("sin routers explica cómo crear uno", async () => {
    mocks.listAll.mockResolvedValue([profile({ profileId: "gemma4:26b" })])
    render(<Routers />)
    expect(await screen.findByText(/No hay routers configurados/)).toBeTruthy()
  })

  it("un error de la API se enseña en vez de la lista vacía", async () => {
    mocks.listAll.mockRejectedValue(new Error("503: Model manager not ready"))
    render(<Routers />)
    expect(await screen.findByText("503: Model manager not ready")).toBeTruthy()
    expect(screen.queryByText(/No hay routers configurados/)).toBeNull()
  })

  it("sin estadísticas de enrutado la página se pinta igual", async () => {
    mocks.routingStats.mockRejectedValue(new Error("500"))
    render(<Routers />)
    expect(await screen.findByText("recomendado", { selector: "code" })).toBeTruthy()
    expect(screen.queryByText(/Últimos 7d/)).toBeNull()
  })

  it("reordenar no guarda hasta pulsar «Guardar orden», que manda el orden nuevo", async () => {
    render(<Routers />)
    await screen.findByText("recomendado", { selector: "code" })

    fireEvent.click(within(rowOf("qwen3.8:27b")).getByTitle("Subir"))
    expect(order()).toEqual(["qwen3.8:27b", "gemma4:26b", "borrado:1b", "pod-model:70b"])
    expect(mocks.update).not.toHaveBeenCalled()
    expect((within(rowOf("qwen3.8:27b")).getByTitle("Subir") as HTMLButtonElement).disabled).toBe(true)

    fireEvent.click(screen.getByRole("button", { name: /Guardar orden/ }))
    await waitFor(() =>
      expect(mocks.update).toHaveBeenCalledWith("recomendado", {
        routingTargets: ["qwen3.8:27b", "gemma4:26b", "borrado:1b", "pod-model:70b"],
      }),
    )
    await waitFor(() => expect(mocks.toastSuccess).toHaveBeenCalledWith("Router recomendado actualizado"))
  })

  it("quitar un destino guarda la lista sin él", async () => {
    render(<Routers />)
    await screen.findByText("recomendado", { selector: "code" })

    fireEvent.click(within(rowOf("qwen3.8:27b")).getByTitle("Quitar del router"))
    await waitFor(() =>
      expect(mocks.update).toHaveBeenCalledWith("recomendado", {
        routingTargets: ["gemma4:26b", "borrado:1b", "pod-model:70b"],
      }),
    )
  })

  it("no deja dejar a un router sin destinos", async () => {
    mocks.listAll.mockResolvedValue([
      profile({ profileId: "solo", profileKind: "router", routingTargets: ["gemma4:26b"] }),
      profile({ profileId: "gemma4:26b" }),
    ])
    render(<Routers />)
    await screen.findByText("solo", { selector: "code" })

    fireEvent.click(within(rowOf("gemma4:26b")).getByTitle("Quitar del router"))
    expect(mocks.toastError).toHaveBeenCalledWith(
      "Un router necesita al menos un destino. Añade otro o elimina el router.",
    )
    expect(mocks.update).not.toHaveBeenCalled()
  })

  it("«Quitarlos» limpia solo los destinos que ya no existen", async () => {
    render(<Routers />)
    await screen.findByText("recomendado", { selector: "code" })

    fireEvent.click(screen.getByRole("button", { name: "Quitarlos" }))
    await waitFor(() =>
      expect(mocks.update).toHaveBeenCalledWith("recomendado", {
        routingTargets: ["gemma4:26b", "qwen3.8:27b", "pod-model:70b"],
      }),
    )
  })

  it("un fallo al guardar se avisa y se vuelve a leer lo del servidor", async () => {
    mocks.update.mockRejectedValue(new Error("400: target is a router"))
    render(<Routers />)
    await screen.findByText("recomendado", { selector: "code" })

    fireEvent.click(within(rowOf("qwen3.8:27b")).getByTitle("Quitar del router"))
    await waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith("400: target is a router"))
    expect(mocks.listAll).toHaveBeenCalledTimes(2)
    expect(order()).toContain("qwen3.8:27b")
  })

  it("eliminar el router pide confirmación", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true)
    mocks.remove.mockResolvedValue(undefined)
    render(<Routers />)
    await screen.findByText("recomendado", { selector: "code" })

    fireEvent.click(screen.getByTitle("Eliminar router"))
    expect(mocks.remove).not.toHaveBeenCalled()
    fireEvent.click(screen.getByTitle("Eliminar router"))

    await waitFor(() => expect(mocks.remove).toHaveBeenCalledWith("recomendado"))
    expect(confirm).toHaveBeenCalledWith('¿Eliminar el router "recomendado"? Esto borra también el perfil.')
    await waitFor(() => expect(mocks.toastSuccess).toHaveBeenCalledWith("Router recomendado eliminado"))
  })

  it("añadir ofrece perfiles activos de ejecución que no están ya y guarda el elegido al final", async () => {
    render(<Routers />)
    await screen.findByText("recomendado", { selector: "code" })

    fireEvent.click(screen.getByRole("button", { name: /Añadir destino/ }))
    fireEvent.focus(screen.getByPlaceholderText("Filtrar perfiles disponibles…"))
    const card = screen.getByText("recomendado", { selector: "code" }).closest("div.rounded-lg") as HTMLElement
    const option = within(card).getByText("nemotron:30b")
    expect(within(card).queryByText(/apagado:7b/)).toBeNull() // deshabilitado
    // Lo que ya está en la lista no se ofrece otra vez.
    expect(within(card).getAllByText("gemma4:26b")).toHaveLength(1)

    fireEvent.mouseDown(option)
    fireEvent.click(within(card).getByRole("button", { name: /Añadir$/ }))
    await waitFor(() =>
      expect(mocks.update).toHaveBeenCalledWith("recomendado", {
        routingTargets: ["gemma4:26b", "qwen3.8:27b", "borrado:1b", "pod-model:70b", "nemotron:30b"],
      }),
    )
  })
})
