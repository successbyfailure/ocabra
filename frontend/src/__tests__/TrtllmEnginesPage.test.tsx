// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  list: vi.fn(),
  deleteEngine: vi.fn(),
  loadModel: vi.fn(),
  unloadModel: vi.fn(),
  toastError: vi.fn(),
  toastSuccess: vi.fn(),
}))

vi.mock("sonner", () => ({ toast: { error: mocks.toastError, success: mocks.toastSuccess } }))
vi.mock("@/api/client", () => ({
  api: { trtllm: { list: mocks.list, deleteEngine: mocks.deleteEngine } },
}))

import { TrtllmEngines } from "@/pages/TrtllmEngines"
import { useAuthStore } from "@/stores/authStore"
import { useModelStore } from "@/stores/modelStore"
import type { CompileJob, ModelState, UserRole } from "@/types"

function job(over: Partial<CompileJob> & { jobId: string; engineName: string }): CompileJob {
  return {
    sourceModel: "vllm/Qwen/Qwen3-8B",
    gpuIndices: [0, 1],
    dtype: "fp8",
    config: { maxBatchSize: 8, maxInputLen: 4096, maxSeqLen: 8192 },
    status: "done",
    phase: "done" as CompileJob["phase"],
    progressPct: 100,
    errorDetail: null,
    engineDir: "/data/engines/x",
    startedAt: "2026-12-20T10:00:00Z",
    finishedAt: "2026-12-20T10:12:30Z",
    ...over,
  }
}

function modelState(modelId: string, status: string): ModelState {
  return { modelId, status } as unknown as ModelState
}

function setup({ role = "model_manager" as UserRole, models = {} as Record<string, ModelState> } = {}) {
  useAuthStore.setState({
    user: { id: "u", username: "ana", email: null, role, createdAt: "2026-01-01T00:00:00Z" },
  })
  useModelStore.setState({ models, loadModel: mocks.loadModel, unloadModel: mocks.unloadModel })
  return render(
    <MemoryRouter>
      <TrtllmEngines />
    </MemoryRouter>,
  )
}

describe("página TensorRT-LLM Engines", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.list.mockResolvedValue([
      job({ jobId: "j1", engineName: "qwen3-8b-fp8" }),
      job({ jobId: "j2", engineName: "a-medias", status: "running" as CompileJob["status"] }),
      job({ jobId: "j3", engineName: "roto", status: "failed" as CompileJob["status"] }),
    ])
  })

  afterEach(() => {
    useAuthStore.setState({ user: null })
    useModelStore.setState({ models: {} })
  })

  it("solo lista los engines terminados, con su origen, GPUs, dtype y tiempo", async () => {
    setup()

    const row = (await screen.findByText("qwen3-8b-fp8")).closest("tr")!
    expect(within(row).getByText("8192 tok max")).toBeTruthy()
    expect(within(row).getByText("Qwen/Qwen3-8B")).toBeTruthy() // sin el prefijo vllm/
    expect(within(row).getByText("GPU 0+1")).toBeTruthy()
    expect(within(row).getByText("FP8")).toBeTruthy()
    expect(within(row).getByText("12m30s")).toBeTruthy()
    expect(within(row).getByText("Sin registrar")).toBeTruthy()
    expect(screen.queryByText("a-medias")).toBeNull()
    expect(screen.queryByText("roto")).toBeNull()
  })

  it("sin engines terminados explica cómo compilar uno", async () => {
    mocks.list.mockResolvedValue([job({ jobId: "j2", engineName: "a-medias", status: "running" as CompileJob["status"] })])
    setup()
    expect(await screen.findByText(/No hay engines compilados aún/)).toBeTruthy()
  })

  it("si la API falla lo avisa", async () => {
    mocks.list.mockRejectedValue(new Error("500"))
    setup()
    await waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith("Error al cargar engines"))
  })

  it("cargar arranca el modelo tensorrt_llm/<engine>; descargar solo si está cargado", async () => {
    mocks.loadModel.mockResolvedValue(undefined)
    setup()

    const load = await screen.findByRole("button", { name: "Cargar qwen3-8b-fp8" })
    expect((screen.getByRole("button", { name: "Descargar qwen3-8b-fp8" }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(load)

    await waitFor(() => expect(mocks.loadModel).toHaveBeenCalledWith("tensorrt_llm/qwen3-8b-fp8"))
    await waitFor(() => expect(mocks.toastSuccess).toHaveBeenCalledWith("Engine cargado"))
    expect(mocks.list).toHaveBeenCalledTimes(2)
  })

  it("con el engine cargado deja descargarlo y no cargarlo otra vez", async () => {
    mocks.unloadModel.mockResolvedValue(undefined)
    setup({ models: { "tensorrt_llm/qwen3-8b-fp8": modelState("tensorrt_llm/qwen3-8b-fp8", "loaded") } })

    const row = (await screen.findByText("qwen3-8b-fp8")).closest("tr")!
    expect(within(row).getByText("Cargado")).toBeTruthy()
    expect((within(row).getByRole("button", { name: "Cargar qwen3-8b-fp8" }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(within(row).getByRole("button", { name: "Descargar qwen3-8b-fp8" }))

    await waitFor(() => expect(mocks.unloadModel).toHaveBeenCalledWith("tensorrt_llm/qwen3-8b-fp8"))
  })

  it("un fallo al cargar enseña el motivo", async () => {
    mocks.loadModel.mockRejectedValue(new Error("No cabe en la GPU 1"))
    setup()

    fireEvent.click(await screen.findByRole("button", { name: "Cargar qwen3-8b-fp8" }))
    await waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith("No cabe en la GPU 1"))
  })

  it("eliminar quita el engine de la lista; si falla, se queda", async () => {
    mocks.list.mockResolvedValue([
      job({ jobId: "j1", engineName: "qwen3-8b-fp8" }),
      job({ jobId: "j4", engineName: "llama-int8", dtype: "int8" }),
    ])
    mocks.deleteEngine.mockRejectedValueOnce(new Error("409: engine en uso")).mockResolvedValueOnce(undefined)
    setup()

    fireEvent.click(await screen.findByRole("button", { name: "Eliminar engine llama-int8" }))
    await waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith("409: engine en uso"))
    expect(screen.getByText("llama-int8")).toBeTruthy()

    fireEvent.click(screen.getByRole("button", { name: "Eliminar engine llama-int8" }))
    await waitFor(() => expect(screen.queryByText("llama-int8")).toBeNull())
    expect(mocks.deleteEngine).toHaveBeenLastCalledWith("llama-int8")
    expect(screen.getByText("qwen3-8b-fp8")).toBeTruthy()
  })

  it("el enlace de vuelta a Backends solo lo ve un admin", async () => {
    const { unmount } = setup({ role: "model_manager" })
    await screen.findByText("qwen3-8b-fp8")
    expect(screen.queryByRole("link", { name: /Backends/ })).toBeNull()
    unmount()

    setup({ role: "system_admin" })
    await screen.findByText("qwen3-8b-fp8")
    expect(screen.getByRole("link", { name: /Backends/ }).getAttribute("href")).toBe("/backends")
  })
})
