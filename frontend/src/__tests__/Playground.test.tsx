// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { beforeEach, describe, expect, it, vi } from "vitest"

const api = vi.hoisted(() => ({
  models: { list: vi.fn() },
  estimate: { predict: vi.fn(async () => null) },
  federation: { getPeers: vi.fn(async () => []) },
  config: { get: vi.fn(async () => ({})) },
  services: { list: vi.fn(async () => [] as { serviceId: string; enabled: boolean }[]) },
}))
vi.mock("@/api/client", () => ({ api }))
vi.mock("@/stores/agentsStore", () => ({
  useAgentsStore: (sel: (s: unknown) => unknown) => sel({ agents: [], fetchAll: async () => {} }),
}))

import { Playground } from "@/pages/Playground"

const caps = (over: Record<string, unknown>) => ({
  chat: false, completion: false, tools: false, vision: false, embeddings: false, pooling: false, rerank: false,
  classification: false, score: false, reasoning: false, imageGeneration: false, imageEditing: false,
  audioTranscription: false, musicGeneration: false, tts: false, audioInput: false, audioOutput: false,
  videoInput: false, streaming: true, contextLength: 8192, nativeContextLength: 8192, ...over,
})
const model = (modelId: string, displayName: string, status: string, over: Record<string, unknown>, backendType = "llamacpp_mks") => ({
  modelId, displayName, status, backendType, loadPolicy: "on_demand", pinPermanent: false, preferredGpu: null,
  currentGpu: [], vramUsedMb: 0, ramUsedMb: 0, diskSizeBytes: null, lastRequestAt: null, loadedAt: null,
  capabilities: caps(over),
})

const renderPlayground = () =>
  render(
    <MemoryRouter initialEntries={["/playground"]}>
      <Playground />
    </MemoryRouter>,
  )

describe("Playground", () => {
  beforeEach(() => {
    api.models.list.mockResolvedValue([
      // El primero cargado es un TTS: antes abría en la pestaña Audio.
      model("piper/glados", "GLaDOS", "loaded", { tts: true }, "piper"),
      model("llamacpp_mks/gemma", "Gemma", "configured", { chat: true, completion: true }),
      model("vllm/reranker", "Qwen3 Reranker", "configured", { chat: true, completion: true, rerank: true, score: true }, "vllm"),
      model("ocabra-agent/docs", "Agente docs", "configured", { chat: true }, "ocabra-agent" as never),
    ])
  })

  it("abre en Texto y no ofrece rerankers ni agentes-modelo como chat", async () => {
    renderPlayground()
    const tab = await screen.findByRole("tab", { selected: true })
    expect(tab.textContent).toContain("Texto")
    fireEvent.click(screen.getByTestId("model-picker"))
    const list = screen.getByRole("listbox")
    expect(within(list).getByText("Gemma")).toBeTruthy()
    expect(within(list).queryByText("Qwen3 Reranker")).toBeNull()
    expect(within(list).queryByText("Agente docs")).toBeNull()
  })

  it("cambiar de pestaña no borra lo escrito en el chat", async () => {
    renderPlayground()
    const box = (await screen.findByPlaceholderText("Escribe tu mensaje...")) as HTMLTextAreaElement
    fireEvent.change(box, { target: { value: "a medias" } })
    fireEvent.click(screen.getByRole("tab", { name: /Audio/ }))
    await waitFor(() => expect(screen.getByRole("tab", { selected: true }).textContent).toContain("Audio"))
    fireEvent.click(screen.getByRole("tab", { name: /Texto/ }))
    expect(((await screen.findByPlaceholderText("Escribe tu mensaje...")) as HTMLTextAreaElement).value).toBe("a medias")
  })

  it("cada pestaña recuerda su modelo", async () => {
    renderPlayground()
    await screen.findByRole("tab", { selected: true })
    expect(screen.getByTestId("model-picker").textContent).toContain("Gemma")
    fireEvent.click(screen.getByRole("tab", { name: /Audio/ }))
    await waitFor(() => expect(screen.getByTestId("model-picker").textContent).toContain("GLaDOS"))
    fireEvent.click(screen.getByRole("tab", { name: /Texto/ }))
    expect(screen.getByTestId("model-picker").textContent).toContain("Gemma")
  })

  it("un upscaler en Imagen abre «Escalar» y la pestaña 3D sale si hay TRELLIS.2", async () => {
    api.services.list.mockResolvedValue([{ serviceId: "trellis2", enabled: true }])
    api.models.list.mockResolvedValue([
      model("llamacpp_mks/gemma", "Gemma", "loaded", { chat: true }),
      model("upscaler/x4", "UltraSharp x4", "configured", { imageUpscaling: true, videoUpscaling: true }, "upscaler"),
    ])
    renderPlayground()
    expect(await screen.findByRole("tab", { name: /3D/ })).toBeTruthy()
    fireEvent.click(screen.getByRole("tab", { name: /Imagen/ }))
    expect(await screen.findByTestId("upscale-image")).toBeTruthy()
    fireEvent.click(screen.getByRole("tab", { name: /Vídeo/ }))
    expect(await screen.findByTestId("upscale-video")).toBeTruthy()
  })
})
