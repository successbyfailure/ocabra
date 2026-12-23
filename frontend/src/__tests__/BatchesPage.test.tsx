// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  list: vi.fn(),
  cancel: vi.fn(),
  create: vi.fn(),
  uploadFile: vi.fn(),
  httpFetch: vi.fn(),
  toastSuccess: vi.fn(),
  toastError: vi.fn(),
}))

vi.mock("sonner", () => ({ toast: { success: mocks.toastSuccess, error: mocks.toastError } }))
vi.mock("@/api/http", () => ({ httpFetch: mocks.httpFetch }))
vi.mock("@/api/client", () => ({
  api: {
    batches: {
      list: mocks.list,
      cancel: mocks.cancel,
      create: mocks.create,
      uploadFile: mocks.uploadFile,
      fileContentUrl: (id: string) => `/v1/files/${id}/content`,
    },
  },
}))

import { Batches } from "@/pages/Batches"
import type { OpenAIBatchJob } from "@/types"

const NOW_S = Date.parse("2026-12-23T12:00:00Z") / 1000

function batch(over: Partial<OpenAIBatchJob> & { id: string }): OpenAIBatchJob {
  return {
    object: "batch",
    endpoint: "/v1/chat/completions",
    errors: null,
    input_file_id: `file-in-${over.id}`,
    completion_window: "24h",
    status: "completed",
    output_file_id: null,
    error_file_id: null,
    created_at: NOW_S - 3600,
    in_progress_at: null,
    expires_at: null,
    finalizing_at: null,
    completed_at: null,
    failed_at: null,
    expired_at: null,
    cancelling_at: null,
    cancelled_at: null,
    request_counts: { total: 0, completed: 0, failed: 0 },
    total_tokens: 0,
    metadata: null,
    user: { id: "u1", username: "ana" },
    ...over,
  }
}

const RUNNING = batch({
  id: "batch_run",
  status: "in_progress",
  in_progress_at: NOW_S - 100,
  request_counts: { total: 30, completed: 10, failed: 0 },
})
const DONE = batch({
  id: "batch_done",
  status: "completed",
  in_progress_at: NOW_S - 600,
  completed_at: NOW_S - 450,
  request_counts: { total: 20, completed: 20, failed: 0 },
  total_tokens: 4500,
  output_file_id: "file-out",
})
const FAILED = batch({
  id: "batch_fail",
  status: "failed",
  endpoint: "/v1/embeddings",
  errors: { data: [{ message: "Model 'nope' not found" }, { code: "x" }] },
  request_counts: { total: 8, completed: 3, failed: 5 },
  user: { id: "u2", username: null },
})
const CANCELLED = batch({ id: "batch_cancel", status: "cancelled", request_counts: { total: 4, completed: 4, failed: 0 } })

function tab(name: RegExp) {
  return screen.getByRole("tab", { name })
}

describe("página Lotes", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.spyOn(Date, "now").mockReturnValue(NOW_S * 1000)
    mocks.list.mockResolvedValue({ data: [RUNNING, DONE, FAILED, CANCELLED] })
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("reparte los lotes por estado y estima lo que falta de los que corren", async () => {
    render(<Batches />)

    const card = (await screen.findByText("batch_run")).closest("div.rounded-lg")!
    // 10 de 30 en 100 s → 20 restantes a 10 s cada una.
    expect(within(card as HTMLElement).getByText(/10\/30 completadas/).textContent).toContain("~3m 20s restantes")
    expect(within(card as HTMLElement).getByRole("button", { name: /Cancelar/ })).toBeTruthy()
    expect(tab(/En curso/).textContent).toContain("1")
    expect(tab(/Completadas/).textContent).toContain("1")
    expect(tab(/Fallidas/).textContent).toContain("2")
    expect(screen.queryByText("batch_done")).toBeNull()
    expect(mocks.list).toHaveBeenCalledWith({ limit: 50 })
  })

  it("las completadas dicen duración y tokens, con su resumen", async () => {
    render(<Batches />)
    fireEvent.mouseDown(await screen.findByRole("tab", { name: /Completadas/ }))

    const card = screen.getByText("batch_done").closest("div.rounded-lg") as HTMLElement
    expect(within(card).getByText(/20\/20 completadas/).textContent).toContain("2m 30s · 4500 tokens")
    expect(within(card).queryByRole("button", { name: /Cancelar|Reintentar/ })).toBeNull()
    expect(screen.getByText("Tiempo total de proceso:")).toBeTruthy()
  })

  it("las fallidas explican por qué y cuántas peticiones se perdieron", async () => {
    render(<Batches />)
    fireEvent.mouseDown(await screen.findByRole("tab", { name: /Fallidas/ }))

    const card = screen.getByText("batch_fail").closest("div.rounded-lg") as HTMLElement
    expect(within(card).getByText(`Model 'nope' not found; {"code":"x"}`)).toBeTruthy()
    expect(within(card).getByText("usuario eliminado")).toBeTruthy()
    expect(within(card).getByText(/5 fallidas/)).toBeTruthy()
    expect(within(card).getByText(/5 nunca se completaron/)).toBeTruthy()
    expect(screen.getByText("2 (1 failed, 1 cancelled)")).toBeTruthy()
    expect(screen.getByText("5")).toBeTruthy() // peticiones no completadas en total
  })

  it("sin lotes invita a crear uno", async () => {
    mocks.list.mockResolvedValue({ data: [] })
    render(<Batches />)
    expect(await screen.findByText(/No hay lotes todavía/)).toBeTruthy()
    expect(screen.queryByRole("tablist")).toBeNull()
  })

  it("un error de la API se enseña en vez de la lista vacía", async () => {
    mocks.list.mockRejectedValue(new Error("401: Authentication required"))
    render(<Batches />)
    expect(await screen.findByText("401: Authentication required")).toBeTruthy()
    expect(screen.queryByText(/No hay lotes todavía/)).toBeNull()
  })

  it("cancelar pide la cancelación y recarga; si falla lo dice", async () => {
    mocks.cancel.mockResolvedValueOnce({}).mockRejectedValueOnce(new Error("409: ya terminado"))
    render(<Batches />)

    fireEvent.click(await screen.findByRole("button", { name: /Cancelar/ }))
    await waitFor(() => expect(mocks.cancel).toHaveBeenCalledWith("batch_run"))
    await waitFor(() => expect(mocks.toastSuccess).toHaveBeenCalledWith("Cancelación solicitada"))
    expect(mocks.list).toHaveBeenCalledTimes(2)

    fireEvent.click(screen.getByRole("button", { name: /Cancelar/ }))
    await waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith("409: ya terminado"))
  })

  it("reintentar manda el mismo fichero al mismo endpoint como lote nuevo y vuelve a «En curso»", async () => {
    mocks.create.mockResolvedValue(batch({ id: "batch_new", status: "validating" }))
    render(<Batches />)
    fireEvent.mouseDown(await screen.findByRole("tab", { name: /Fallidas/ }))

    const card = screen.getByText("batch_fail").closest("div.rounded-lg") as HTMLElement
    fireEvent.click(within(card).getByRole("button", { name: /Reintentar/ }))

    await waitFor(() =>
      expect(mocks.create).toHaveBeenCalledWith({ inputFileId: "file-in-batch_fail", endpoint: "/v1/embeddings" }),
    )
    await waitFor(() => expect(mocks.toastSuccess).toHaveBeenCalledWith("Reintentado como batch_new"))
    expect(tab(/En curso/).getAttribute("aria-selected")).toBe("true")
  })

  it("crear un lote sube el JSONL y crea el lote con el endpoint elegido", async () => {
    mocks.uploadFile.mockResolvedValue({ id: "file-123" })
    mocks.create.mockResolvedValue(batch({ id: "batch_x", status: "validating", request_counts: { total: 7, completed: 0, failed: 0 } }))
    render(<Batches />)
    await screen.findByText("batch_run")

    fireEvent.click(screen.getByRole("button", { name: /Nuevo lote/ }))
    const create = screen.getByRole("button", { name: /Crear lote/ }) as HTMLButtonElement
    expect(create.disabled).toBe(true) // sin fichero no se puede
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "/v1/rerank" } })
    const jsonl = new File(['{"custom_id":"1"}\n'], "lote.jsonl", { type: "application/json" })
    const inputs = document.querySelectorAll<HTMLInputElement>('input[type="file"]')
    fireEvent.change(inputs[inputs.length - 1], { target: { files: [jsonl] } })
    fireEvent.click(create)

    await waitFor(() => expect(mocks.uploadFile).toHaveBeenCalledWith(jsonl, "batch"))
    expect(mocks.create).toHaveBeenCalledWith({ inputFileId: "file-123", endpoint: "/v1/rerank" })
    await waitFor(() => expect(mocks.toastSuccess).toHaveBeenCalledWith("Lote batch_x creado (7 peticiones)"))
    expect(screen.queryByText("Nuevo lote", { selector: "h2" })).toBeNull()
  })

  it("para transcripciones pide subir antes el audio con su propósito", async () => {
    mocks.uploadFile.mockResolvedValue({ id: "file-audio-1" })
    render(<Batches />)
    await screen.findByText("batch_run")
    fireEvent.click(screen.getByRole("button", { name: /Nuevo lote/ }))

    fireEvent.change(screen.getByRole("combobox"), { target: { value: "/v1/audio/transcriptions" } })
    const audio = new File(["RIFF"], "reunion.wav", { type: "audio/wav" })
    fireEvent.change(document.querySelector('input[accept="audio/*"]')!, { target: { files: [audio] } })
    fireEvent.click(screen.getByRole("button", { name: /Subir/ }))

    await waitFor(() => expect(mocks.uploadFile).toHaveBeenCalledWith(audio, "batch_input_audio"))
    expect(await screen.findByText("file-audio-1")).toBeTruthy()
  })

  it("el detalle descarga los resultados y resume cada línea sin enseñar el contenido", async () => {
    const lines = [
      { id: "l1", custom_id: "req-1", response: { status_code: 200, request_id: "x", body: { model: "gemma4:26b", choices: [{ finish_reason: "stop", message: { content: "SECRETO" } }], usage: { total_tokens: 30, prompt_tokens: 20, completion_tokens: 10 } } }, error: null },
      { id: "l2", custom_id: "req-2", response: null, error: { message: "context length exceeded" } },
    ]
    mocks.httpFetch.mockResolvedValue({ ok: true, text: async () => lines.map((l) => JSON.stringify(l)).join("\n") })
    render(<Batches />)
    fireEvent.mouseDown(await screen.findByRole("tab", { name: /Completadas/ }))
    fireEvent.click(screen.getByRole("button", { name: "Ver detalle" }))

    expect(await screen.findByText("gemma4:26b · finish: stop · 30 tokens (20 + 10)")).toBeTruthy()
    expect(screen.getByText("context length exceeded")).toBeTruthy()
    expect(screen.queryByText(/SECRETO/)).toBeNull()
    expect(mocks.httpFetch).toHaveBeenCalledWith("/v1/files/file-out/content")
    expect(screen.getByRole("link", { name: /output.jsonl/ }).getAttribute("href")).toBe("/v1/files/file-out/content")
  })

  it("si no se puede descargar la salida, el detalle lo dice", async () => {
    mocks.httpFetch.mockResolvedValue({ ok: false, text: async () => "" })
    render(<Batches />)
    fireEvent.mouseDown(await screen.findByRole("tab", { name: /Completadas/ }))
    fireEvent.click(screen.getByRole("button", { name: "Ver detalle" }))

    expect(await screen.findByText("No se pudo descargar file-out")).toBeTruthy()
  })
})
