// @vitest-environment jsdom
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router"
import { RecommendationsSection, expectedText } from "@/components/explore/RecommendationsSection"
import type { Recommendation, RecommendationInstallRun, RecommendationsResponse } from "@/types"

const { list, installs, install } = vi.hoisted(() => ({
  list: vi.fn(),
  installs: vi.fn(),
  install: vi.fn(),
}))

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock("@/api/client", () => ({
  api: { recommendations: { list, installs, install } },
}))
vi.mock("@/components/models/ModelAccessNotice", () => ({
  ModelAccessNotice: ({ modelKey }: { modelKey: string }) => <div>aviso de acceso {modelKey}</div>,
}))

function rec(over: Partial<Recommendation>): Recommendation {
  return {
    id: "qwen4-35b-a3b-gsq-rco-q3kxl--rustingstrata",
    title: "Qwen4 35B-A3B GSQ-RCO · Q3_K_XL",
    summary: "MoE de 35B.",
    source: "huggingface",
    repo: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
    artifact: "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf",
    files: [],
    sizeMb: 38655,
    modelKey: "qwen4-35b-a3b-gsq-rco-q3_k_xl",
    modelId: "rustingstrata/qwen4-35b-a3b-gsq-rco-q3_k_xl",
    backend: { type: "rustingstrata", flavor: null, installed: false, installedFlavor: null },
    alsoNeeds: [{ type: "llamacpp_mks", flavor: "vulkan", installed: false, installedFlavor: null }],
    requirements: "",
    fits: true,
    reason: "Cabe: GPU 0 (Radeon RX 6650 XT) puede darle 7,1 GB y pide 6 GB; RAM 23,3 GB.",
    warnings: [],
    expected: {
      generationTps: { min: 35.5, max: 35.5 },
      promptTps: { min: 429, max: 520 },
      context: 32768,
      machine: "PC del tester (VM «caja»)",
      machineGpu: "Radeon RX 6650 XT 8 GB",
      placement: "gpu+ram",
      otherHardware: false,
      date: "2026-12-22",
      notes: null,
      source: "docs/benchmarks/tester-amd/resultados-20261222/informe.md#Resultados",
    },
    registered: false,
    ...over,
  }
}

const DATA: RecommendationsResponse = {
  reviewed: "2026-12-23",
  hardware: {
    vendor: "amd",
    gpus: [{ index: 0, name: "AMD Radeon RX 6650 XT", totalMb: 8176, budgetMb: 7300 }],
    ramTotalMb: 23900,
    ramAvailableMb: 20000,
    cpuCores: 6,
    diskFreeMb: 200000,
  },
  recommendations: [
    rec({}),
    rec({
      id: "gemma-4-e4b-it-qat-ud-q4kxl--llamacpp",
      title: "Gemma 4 E4B · QAT UD-Q4_K_XL",
      modelKey: "gemma-4-e4b-it-qat-ud-q4_k_xl",
      backend: { type: "llamacpp_mks", flavor: "auto", installed: true, installedFlavor: "vulkan" },
      alsoNeeds: [],
      expected: null,
    }),
    rec({
      id: "qwen3.6-35b-a3b-ud-q4km--llamacpp-cuda",
      title: "Qwen3.6 35B-A3B · UD-Q4_K_M",
      backend: { type: "llamacpp_mks", flavor: "cuda", installed: true, installedFlavor: null },
      alsoNeeds: [],
      expected: null,
      expectedNote:
        "Sin medir en una tarjeta como la tuya: aquí el modelo cabe entero en la GPU, y la medida que hay (13–17 t/s en una GTX 1660 6 GB) era con parte del modelo en la RAM.",
    }),
  ],
  excluded: [
    rec({
      id: "qwen4-35b-a3b-q4km--llamacpp-cuda",
      title: "Qwen4 35B-A3B · Q4_K_M",
      fits: false,
      reason: "Necesita una GPU NVIDIA; este servidor: AMD.",
    }),
  ],
}

function run(status: RecommendationInstallRun["status"], over: Partial<RecommendationInstallRun> = {}): RecommendationInstallRun {
  return {
    recommendationId: DATA.recommendations[0].id,
    modelId: DATA.recommendations[0].modelId,
    modelKey: DATA.recommendations[0].modelKey,
    status,
    steps: [
      { key: "backend:llamacpp_mks", label: "Instalar el backend llamacpp_mks (vulkan)", status: "done", progress: 100, detail: "Instalado", error: null },
      { key: "backend:rustingstrata", label: "Instalar el backend rustingstrata", status: "done", progress: 100, detail: "Instalado", error: null },
      { key: "download", label: "Descargar Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf", status: "running", progress: 50, detail: null, error: null },
      { key: "register", label: "Dar de alta con la configuración automática", status: "pending", progress: null, detail: null, error: null },
    ],
    download: { jobId: "job1", status: "downloading", progressPct: 50, speedMbS: 80, etaSeconds: 300, error: null },
    warnings: [],
    error: null,
    startedAt: "2026-12-23T10:00:00Z",
    finishedAt: null,
    ...over,
  }
}

function renderSection() {
  return render(
    <MemoryRouter>
      <RecommendationsSection />
    </MemoryRouter>,
  )
}

describe("RecommendationsSection", () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    list.mockResolvedValue(DATA)
    installs.mockResolvedValue([])
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.clearAllMocks()
  })

  it("muestra la cifra con la máquina donde se midió, «sin medir» y lo que no cabe", async () => {
    renderSection()
    expect(await screen.findByText("Recomendado para este servidor")).toBeTruthy()
    expect(screen.getByText("35,5 t/s escribiendo · 429–520 leyendo")).toBeTruthy()
    expect(screen.getByText(/medido en Radeon RX 6650 XT 8 GB/)).toBeTruthy()
    expect(screen.getByText("Sin medir")).toBeTruthy()
    expect(screen.getByText(/con parte en la RAM/)).toBeTruthy()
    // Cabe entero aquí: no se enseña la cifra de la tarjeta pequeña, se dice por qué.
    expect(screen.getByText("Sin medir en una tarjeta como la tuya")).toBeTruthy()
    expect(screen.getByText(/13–17 t\/s en una GTX 1660 6 GB/)).toBeTruthy()
    expect(screen.queryByText(/^13–17 t\/s escribiendo/)).toBeNull()
    expect(screen.getByText(/instala llamacpp_mks vulkan|instala .*vulkan/i)).toBeTruthy()
    fireEvent.click(screen.getByText(/No caben aquí \(1\)/))
    expect(screen.getByText(/Necesita una GPU NVIDIA/)).toBeTruthy()
  })

  it("el clic enseña el progreso, el fallo se reintenta y al acabar avisa del acceso", async () => {
    install.mockResolvedValueOnce(run("running"))
    installs.mockResolvedValueOnce([])
    renderSection()
    const buttons = await screen.findAllByText("Instalar con un clic")
    fireEvent.click(buttons[0])
    await waitFor(() => expect(install).toHaveBeenCalledWith("qwen4-35b-a3b-gsq-rco-q3kxl--rustingstrata"))
    expect(await screen.findByText(/50% · 80.0 MB\/s/)).toBeTruthy()

    const failedSteps = run("failed").steps.map((s) =>
      s.key === "download" ? { ...s, status: "failed" as const, error: "Descarga fallida: Connection reset. «Reintentar» la retoma desde lo ya descargado." } : s,
    )
    installs.mockResolvedValue([run("failed", { steps: failedSteps, error: "Descarga fallida" })])
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2_100)
    })
    expect(await screen.findByText(/Connection reset/)).toBeTruthy()

    install.mockResolvedValueOnce(run("running"))
    fireEvent.click(screen.getByText("Reintentar"))
    await waitFor(() => expect(install).toHaveBeenCalledTimes(2))

    const doneSteps = run("done").steps.map((s) => ({ ...s, status: "done" as const }))
    installs.mockResolvedValue([run("done", { steps: doneSteps, download: null, finishedAt: "2026-12-23T10:05:00Z" })])
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2_100)
    })
    expect(await screen.findByText(/Listo para cargar/)).toBeTruthy()
    expect(screen.getByText("aviso de acceso qwen4-35b-a3b-gsq-rco-q3_k_xl")).toBeTruthy()
    // Terminó bien: se vuelve a pedir la lista (instalado/dado de alta cambia).
    await waitFor(() => expect(list.mock.calls.length).toBeGreaterThanOrEqual(2))
  })

  it("sin el endpoint (servidor viejo) la sección no aparece", async () => {
    list.mockRejectedValue(new Error("404"))
    const { container } = renderSection()
    await waitFor(() => expect(list).toHaveBeenCalled())
    expect(container.textContent).toBe("")
  })
})

describe("expectedText", () => {
  it("dice «Sin medir» sin cifra", () => {
    expect(expectedText(null)).toBe("Sin medir")
    expect(expectedText(null, "cabe entero")).toBe("Sin medir en una tarjeta como la tuya")
  })
})
