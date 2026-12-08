// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { GpuWidget } from "@/components/dashboard/DeviceWidget"
import { RequestsSection } from "@/components/dashboard/RequestsSection"
import { RequestProgress } from "@/components/dashboard/RequestProgress"
import { DownloadQueue } from "@/components/downloads/DownloadQueue"
import { DownloadsIndicator } from "@/components/layout/DownloadsIndicator"
import { useDownloadStore } from "@/stores/downloadStore"
import type { ActiveRequestProgress, GPUState, ModelState } from "@/types"

vi.mock("@/api/client", () => ({
  api: {
    downloads: {
      list: vi.fn().mockResolvedValue([]),
      streamProgress: vi.fn(() => ({ onmessage: null, onerror: null, close: () => {} })),
      cancel: vi.fn(),
    },
    stats: { cancelRequest: vi.fn() },
  },
}))

const gpu = (index: number, totalVramMb: number): GPUState => ({
  index,
  name: index === 0 ? "RTX 3060" : "RTX 3090",
  totalVramMb,
  freeVramMb: 0,
  usedVramMb: totalVramMb - 1000,
  utilizationPct: 50,
  temperatureC: 60,
  powerDrawW: 100,
  powerLimitW: 300,
  lockedVramMb: 0,
  processes: [],
})

const nemotron = {
  modelId: "llamacpp_mks/nemotron-3-nano:30b",
  displayName: "Nemotron 3 Nano 30B",
  backendType: "llamacpp_mks",
  status: "loaded",
  currentGpu: [0, 1],
  vramUsedMb: 30972,
  ramUsedMb: 0,
} as unknown as ModelState

function req(extra: Partial<ActiveRequestProgress>): ActiveRequestProgress {
  return {
    requestId: "r",
    username: "ana",
    elapsedSeconds: 5,
    elapsedMs: 5000,
    inputTokensEstimate: 10000,
    outputTokensEstimate: null,
    tokensPerSecond: null,
    lastActivitySecondsAgo: 0.5,
    phase: "prompt_eval",
    waitingOnModelId: null,
    stage: "prefill",
    ...extra,
  }
}

describe("dashboard en vivo", () => {
  beforeEach(() => {
    useDownloadStore.setState({ jobs: [], queueOpen: false })
  })

  it("usa la VRAM medida de cada GPU, no la mitad del total", () => {
    const vram = { [nemotron.modelId]: { "0": 9566, "1": 21406 } }
    const { unmount } = render(<GpuWidget gpu={gpu(0, 12288)} models={[nemotron]} activity={{}} vramByGpu={vram} />)
    expect(screen.getByText("9.3/30.2 GB")).toBeTruthy()
    unmount()
    render(<GpuWidget gpu={gpu(1, 24576)} models={[nemotron]} activity={{}} vramByGpu={vram} />)
    expect(screen.getByText("20.9/30.2 GB")).toBeTruthy()
  })

  it("dice quién reserva la VRAM (un entrenamiento no es un modelo)", () => {
    const g: GPUState = {
      ...gpu(0, 12288),
      usedVramMb: 10500,
      lockedVramMb: 7680,
      reservations: [{ key: "service:wakeword-x", label: "Entrenamiento de palabra «Oye Pepe»", vramMb: 7680 }],
    }
    render(<GpuWidget gpu={g} models={[]} activity={{}} />)
    const list = screen.getByTestId("gpu-reservations")
    expect(list.textContent).toContain("Entrenamiento de palabra «Oye Pepe»")
    expect(list.textContent).toContain("7.5 GB")
  })

  it("ordena la cola por arranque previsto y explica el adelantamiento por KV", () => {
    const queued = (id: string, user: string, pos: number, start: number) =>
      req({
        requestId: id,
        username: user,
        stage: "queued",
        queuePosition: pos,
        predictedStartOrder: start,
        kvReservedTokens: 1000,
        queueWaitEstimateMs: start * 1000,
        prompt: { totalTokens: 100, cachedTokens: null, processedTokens: null, source: "estimate" },
      })
    render(
      <RequestsSection
        models={{}}
        activity={{
          m: {
            inFlight: 2,
            oldestSeconds: 1,
            slots: 4,
            requests: [queued("grande", "bea", 0, 1), queued("pequeña", "cris", 1, 0)],
          },
        }}
      />,
    )
    const rows = Array.from(document.querySelectorAll('[data-request-row="waiting"]'))
    expect(rows[0].textContent).toContain("cris")
    expect(rows[0].textContent).toContain("se adelanta: cabe en el KV libre")
    expect(rows[1].textContent).toContain("bea")
    expect(rows[1].textContent).toContain("espera KV: la adelantan otras")
  })

  it("muestra el prefill estimado cuando el backend no lo informa", () => {
    render(
      <RequestProgress
        req={req({
          prefillPct: 40,
          prefillTokensPerSecond: 1000,
          prefillSource: "historical",
          prompt: { totalTokens: 10000, cachedTokens: null, processedTokens: null, source: "estimate" },
        })}
        hue="#000"
        stuckThreshold={300}
        canCancel={false}
      />,
    )
    expect(screen.getByText("prefill ~40% · ~10.0k tok")).toBeTruthy()
    expect(screen.getByTitle(/Ritmo de prefill medido/)).toBeTruthy()
  })

  it("la píldora de la cabecera abre y cierra el panel de descargas", () => {
    useDownloadStore.setState({
      jobs: [
        {
          jobId: "j",
          source: "huggingface",
          modelRef: "unsloth/Qwen3-GGUF",
          status: "downloading",
          progressPct: 63,
          speedMbS: 80,
          etaSeconds: 100,
          error: null,
          startedAt: new Date().toISOString(),
          completedAt: null,
          kind: "install",
        },
      ],
    })
    render(
      <>
        <DownloadsIndicator />
        <DownloadQueue />
      </>,
    )
    // Cerrado: solo la píldora, sin barra flotante.
    expect(screen.queryByText(/Cola de descargas/)).toBeNull()
    fireEvent.click(screen.getByTestId("downloads-indicator"))
    expect(screen.getByText(/Cola de descargas/)).toBeTruthy()
    fireEvent.click(screen.getByTestId("downloads-indicator"))
    expect(screen.queryByText(/Cola de descargas/)).toBeNull()
  })
})

describe("estado del modelo, memoria y potencia de CPU", () => {
  const base = {
    modelId: "llamacpp_mks/qwen",
    displayName: "Qwen",
    backendType: "llamacpp_mks",
    status: "loaded",
    loadPolicy: "warm",
    currentGpu: [1],
    vramUsedMb: 22800,
    vramEstimateMb: 21500,
    ramUsedMb: 0,
    capabilities: {},
  } as unknown as ModelState

  it("prioriza esperar espacio, luego cargar, y distingue sin streaming de parada", async () => {
    const { cardState } = await import("@/components/dashboard/ModelLiveCard")
    expect(
      cardState(base, undefined, { phase: "waiting_for_gpu", waitingOn: "gemma4:26b", loadingForMs: null, typicalLoadMs: null }, 300),
    ).toMatchObject({ visual: "waiting_space", detail: "desalojando gemma4:26b" })
    expect(
      cardState({ ...base, status: "loading" } as ModelState, undefined, { phase: "loading", waitingOn: null, loadingForMs: 30_000, typicalLoadMs: 40_000 }, 300),
    ).toMatchObject({ visual: "loading", detail: "30 s de ~40 s habituales" })
    const act = (stage: string, stalled = false) => ({
      inFlight: 1,
      oldestSeconds: 70,
      requests: [req({ stage: stage as ActiveRequestProgress["stage"], stalled })],
    })
    expect(cardState(base, act("processing"), undefined, 300)).toMatchObject({ visual: "processing" })
    expect(cardState(base, act("generating", true), undefined, 300)).toMatchObject({ visual: "stuck", label: "Sin actividad" })
    expect(cardState(base, act("generating"), undefined, 300)).toMatchObject({ visual: "generating" })
    expect(cardState(base, undefined, undefined, 300)).toMatchObject({ visual: "idle" })
  })

  it("la card muestra la memoria medida por GPU con la reserva, en ámbar si la supera", async () => {
    const { ModelLiveCard } = await import("@/components/dashboard/ModelLiveCard")
    render(
      <ModelLiveCard
        model={base}
        gpus={[gpu(1, 24576)]}
        vramByGpu={{ "1": 22800 }}
        nowMs={Date.now()}
        stuckThreshold={300}
        onUnload={() => undefined}
        canCancel={() => false}
      />,
    )
    const memory = screen.getByTestId("model-memory")
    expect(memory.textContent).toContain("22.3 GB de 21.0 reservados")
    expect(memory.textContent).toContain("22.3 / 24.0 GB")
    expect(memory.querySelector(".text-amber-400")).toBeTruthy()
  })

  it("la barra de potencia de la CPU escala contra el TDP y lo dice", async () => {
    const { CpuWidget } = await import("@/components/dashboard/DeviceWidget")
    const stats = {
      cpuModel: "AMD Ryzen Threadripper 3960X 24-Core Processor",
      cpuPowerMaxW: 280,
      cpuPowerMaxSource: "tdp" as const,
      cpuPct: 20, cpuCount: 48, cpuCountPhysical: 24, loadAvg1m: 1, loadAvg5m: 1, loadAvg15m: 1,
      memTotalMb: 1000, memUsedMb: 500, memFreeMb: 500, memPct: 50, swapTotalMb: 0, swapUsedMb: 0, swapPct: 0,
    }
    render(
      <CpuWidget
        stats={stats}
        serverPower={{ cpuPowerW: 140, cpuTempC: 60, totalGpuPowerW: 0, totalPowerW: 140 }}
        history={[]}
        models={[]}
        activity={{}}
        ollamaRuntime={{}}
      />,
    )
    expect(screen.getByText("140/280 W")).toBeTruthy()
    expect(screen.getByText(/potencia sobre TDP 280 W/)).toBeTruthy()
    expect(screen.getByText("Ryzen Threadripper 3960X · 24C/48T")).toBeTruthy()
  })
})


describe("memoria repartida entre GPUs", () => {
  it("no marca OOM por un reparto desigual si el total está dentro de la reserva", async () => {
    const { ModelLiveCard } = await import("@/components/dashboard/ModelLiveCard")
    const nemo = {
      ...nemotron,
      loadPolicy: "on_demand",
      vramEstimateMb: 32000,
      capabilities: {},
    } as unknown as ModelState
    render(
      <ModelLiveCard
        model={nemo}
        gpus={[gpu(0, 12288), gpu(1, 24576)]}
        vramByGpu={{ "0": 9566, "1": 21406 }}
        nowMs={Date.now()}
        stuckThreshold={300}
        onUnload={() => undefined}
        canCancel={() => false}
      />,
    )
    const memory = screen.getByTestId("model-memory")
    expect(memory.textContent).toContain("30.2 GB de 31.3 reservados")
    expect(memory.textContent).not.toContain("riesgo de OOM")
    expect(memory.querySelector(".text-amber-400")).toBeNull()
  })
})

describe("contexto cambiado en vivo", () => {
  it("la barra dice el tamaño de carga cuando se cambió sin recargar", async () => {
    const { ContextBar } = await import("@/components/dashboard/ContextBar")
    render(
      <ContextBar
        requestOrder={new Map()}
        ctx={{
          mode: "pool",
          scaleMaxTokens: 262144,
          activeMaxTokens: 131072,
          liveResized: true,
          nominalMaxTokens: 262144,
          activePresetKey: null,
          activeGpus: [1],
          singleGpuMaxTokens: 262144,
          tiers: [{ presetKey: null, gpus: [1], maxTokens: 262144, slots: 4 }],
          reservedTokens: 0,
          segments: [],
          usagePct: null,
          source: "estimate",
        }}
      />,
    )
    expect(screen.getByText(/cambiado en vivo \(cargado con 256k\)/)).toBeTruthy()
  })
})

describe("modo pool del fork mks (captura del 2026-11-11)", () => {
  it("no habla de slots: pool compartido y máximo a la vez", async () => {
    const { ModelLiveCard } = await import("@/components/dashboard/ModelLiveCard")
    const model = {
      modelId: "llamacpp_mks/gemma4:12b",
      displayName: "Gemma 4 12B",
      backendType: "llamacpp_mks",
      status: "loaded",
      loadPolicy: "on_demand",
      currentGpu: [1],
      vramUsedMb: 11980,
      vramEstimateMb: 16280,
      ramUsedMb: 0,
      capabilities: {},
    } as unknown as ModelState
    render(
      <ModelLiveCard
        model={model}
        act={{
          inFlight: 4,
          oldestSeconds: 78,
          slots: 4,
          admission: { slots: 4, queuedRequests: 0, slotSaturated: true, computeSaturated: false, admissionLimit: 4, kvCapacityTokens: 262144, kvReservedTokens: 113000, kvFreeTokens: 149144 },
          requests: [req({ stage: "generating", outputTokens: 4000, maxOutputTokens: 16384, firstTokenAfterMs: null, elapsedMs: 78_000 })],
        }}
        ctx={{
          mode: "pool", scaleMaxTokens: 262144, activeMaxTokens: 262144, activePresetKey: null, activeGpus: [1],
          singleGpuMaxTokens: 262144, tiers: [{ presetKey: null, gpus: [1], maxTokens: 262144, slots: 4 }],
          reservedTokens: 113000, segments: [], usagePct: null, source: "estimate",
        }}
        gpus={[gpu(1, 24576)]}
        nowMs={Date.now()}
        stuckThreshold={300}
        onUnload={() => undefined}
        canCancel={() => false}
      />,
    )
    expect(screen.getByText(/pool 256k compartido · máx\. 4 a la vez/)).toBeTruthy()
    expect(screen.getByText("máx. 4 a la vez")).toBeTruthy()
    expect(screen.queryByText("slots llenos")).toBeNull()
    expect(screen.getByText(/Pool compartido/)).toBeTruthy()
    // Generando sin instante de primer token: la barra de generación no queda vacía.
    const bar = document.querySelector('[data-stage="generating"] .relative.mt-1') as HTMLElement
    const widths = Array.from(bar.querySelectorAll("span")).map((el) => (el as HTMLElement).style.width)
    expect(widths.some((w) => w && w !== "0%" && parseFloat(w) > 50)).toBe(true)
  })
})

describe("RAM del host de Strata", () => {
  const strata = {
    modelId: "strata/qwen3.8-coder:iq1_m",
    displayName: "Qwen3.8 Coder (Strata)",
    backendType: "strata",
    status: "loaded",
    loadPolicy: "on_demand",
    currentGpu: [0, 1],
    vramUsedMb: 34993,
    vramEstimateMb: 34993,
    ramUsedMb: 0,
    capabilities: {},
  } as unknown as ModelState

  it("la card añade una fila de RAM del host a las de GPU", async () => {
    const { ModelLiveCard } = await import("@/components/dashboard/ModelLiveCard")
    render(
      <ModelLiveCard
        model={strata}
        gpus={[gpu(0, 12288), gpu(1, 24576)]}
        vramByGpu={{ "0": 11000, "1": 23000 }}
        hostRamMb={26_183}
        hostTotalMb={96_469}
        nowMs={Date.now()}
        stuckThreshold={300}
        onUnload={() => undefined}
        canCancel={() => false}
      />,
    )
    expect(screen.getByTestId("model-host-ram").textContent).toContain("25.6 / 94.2 GB")
    expect(screen.getByTestId("model-memory").textContent).toContain("más 25.6 GB de RAM del host")
  })

  it("el widget de CPU lista el modelo con su RAM", async () => {
    const { CpuWidget } = await import("@/components/dashboard/DeviceWidget")
    render(
      <CpuWidget
        stats={{
          cpuPct: 20, cpuCount: 48, cpuCountPhysical: 24, loadAvg1m: 1, loadAvg5m: 1, loadAvg15m: 1,
          memTotalMb: 96_469, memUsedMb: 60_000, memFreeMb: 36_469, memPct: 62, swapTotalMb: 0, swapUsedMb: 0, swapPct: 0,
        }}
        serverPower={null}
        history={[]}
        models={[strata]}
        activity={{}}
        ollamaRuntime={{}}
        ramByModel={{ [strata.modelId]: 26_183 }}
      />,
    )
    expect(screen.getByText("Qwen3.8 Coder (Strata)")).toBeTruthy()
    expect(screen.getByText("25.6 GB RAM")).toBeTruthy()
  })
})


describe("sección de peticiones (sustituye a la cola)", () => {
  it("separa activas y esperando, con usuario, llave, tokens y velocidad", () => {
    render(
      <RequestsSection
        models={{}}
        activity={{
          "llamacpp_mks/gemma4:12b": {
            inFlight: 3,
            oldestSeconds: 30,
            slots: 4,
            requests: [
              req({
                requestId: "a", username: "ana", apiKeyName: "opencode", requestKind: "chat", stage: "generating",
                prompt: { totalTokens: 11_000, cachedTokens: 4096, processedTokens: 11_000, source: "live" },
                outputTokens: 900, maxOutputTokens: 4096, generationTokensPerSecond: 58.9, prefillTokensPerSecond: 2300,
                prefillSource: "live", firstTokenAfterMs: 4800,
              }),
              req({ requestId: "b", username: null, stage: "backend_wait",
                prompt: { totalTokens: 3000, cachedTokens: null, processedTokens: null, source: "estimate" } }),
              req({ requestId: "c", username: "eva", stage: "waiting_for_gpu", waitingOnModelId: "gemma4:26b" }),
            ],
          },
        }}
        finished={[
          {
            requestId: "z", model: "gemma4:12b", backendType: "llamacpp_mks", gpuIndex: 1, requestKind: "embedding",
            statusCode: 429, error: "model_at_capacity", username: "luis", apiKeyName: null, durationMs: 3,
            inputTokens: null, cachedTokens: null, outputTokens: null, promptTokensPerSecond: null,
            predictedTokensPerSecond: null, ttftMs: null, queueMs: null, endedAt: 1, endedAgoMs: 2000,
          },
        ]}
      />,
    )
    const active = screen.getByTestId("requests-active")
    expect(active.textContent).toContain("ana")
    expect(active.textContent).toContain("🔑 opencode")
    expect(active.textContent).toContain("entrada 11.0k (4.1k cache)")
    expect(active.textContent).toContain("salida 900/4.1k")
    expect(active.textContent).toContain("generación 58.9 t/s")
    expect(active.textContent).toContain("TTFT 5 s")
    const waiting = screen.getByTestId("requests-waiting")
    // Lo que espera espacio en GPU va antes que lo que ya está admitido.
    const rows = Array.from(waiting.querySelectorAll("[data-request-row]"))
    expect(rows[0].textContent).toContain("desalojando gemma4:26b")
    expect(rows[1].textContent).toContain("esperando a que el backend empiece")
    expect(rows[1].textContent).toContain("anónimo")
    expect(rows[1].textContent).toContain("entrada ~3.0k")
    const finished = screen.getByTestId("requests-finished")
    expect(finished.textContent).toContain("429 rechazada")
    expect(finished.textContent).toContain("hace 2 s")
  })
})

describe("recién terminadas: modelo correcto entre backends", () => {
  it("casa el nombre lógico con el modelo de su backend", () => {
    const mk = (modelId: string, backendType: string, displayName: string) =>
      ({ modelId, backendType, displayName, status: "loaded", currentGpu: [], capabilities: {} }) as unknown as ModelState
    render(
      <RequestsSection
        activity={{}}
        models={{
          "ollama/qwen3.8:27b": mk("ollama/qwen3.8:27b", "ollama", "Qwen 3.8 27B (Ollama)"),
          "llamacpp_mks/qwen3.8:27b": mk("llamacpp_mks/qwen3.8:27b", "llamacpp_mks", "Qwen 3.8 27B (llama.cpp)"),
        }}
        finished={[
          {
            requestId: "x", model: "qwen3.8:27b", backendType: "llamacpp_mks", gpuIndex: 1, requestKind: "chat",
            statusCode: 200, error: null, username: "ana", apiKeyName: null, durationMs: 1000, inputTokens: 10,
            cachedTokens: null, outputTokens: 5, promptTokensPerSecond: null, predictedTokensPerSecond: null,
            ttftMs: null, queueMs: null, endedAt: 1, endedAgoMs: 1000,
          },
        ]}
      />,
    )
    expect(screen.getByTestId("requests-finished").textContent).toContain("Qwen 3.8 27B (llama.cpp)")
  })
})

describe("velocidad de whisper en vivo", () => {
  it("formatea reloj, factor y avance", async () => {
    const { fmtClock, fmtRealtime, audioProgressText } = await import("@/components/dashboard/format")
    expect(fmtClock(200)).toBe("3:20")
    expect(fmtClock(3725)).toBe("1:02:05")
    expect(fmtRealtime(14.2)).toBe("×14")
    expect(fmtRealtime(0.8)).toBe("×0.8")
    expect(
      audioProgressText({ phase: "transcribing", totalSeconds: 720, processedSeconds: 200, pct: 27.8, realtimeFactor: 14 }),
    ).toBe("transcribiendo 3:20 / 12:00 (28%) · ×14 tiempo real")
    expect(audioProgressText({ phase: "diarizing", totalSeconds: 720, processedSeconds: 720, pct: 100, realtimeFactor: 14 })).toBe(
      "diarizando (quién habla)",
    )
  })

  it("la fila activa y la terminada muestran el tiempo real", () => {
    render(
      <RequestsSection
        models={{}}
        activity={{
          "whisper/whisper-large-v3-turbo": {
            inFlight: 1,
            oldestSeconds: 14,
            slots: null,
            requests: [
              req({
                requestId: "w", username: "assistant-android", requestKind: "audio_transcription", stage: "processing",
                streaming: false,
                audio: { phase: "transcribing", totalSeconds: 720, processedSeconds: 200, pct: 27.8, realtimeFactor: 14, segments: 7 },
              }),
            ],
          },
        }}
        finished={[
          {
            requestId: "t", model: "whisper-large-v3-turbo", backendType: "whisper", gpuIndex: 0,
            requestKind: "audio_transcription", statusCode: 200, error: null, username: "ana", apiKeyName: null,
            durationMs: 51_000, inputTokens: null, cachedTokens: null, outputTokens: 1200, promptTokensPerSecond: null,
            predictedTokensPerSecond: null, ttftMs: null, queueMs: null, audioSeconds: 720, endedAt: 1, endedAgoMs: 1000,
          },
        ]}
      />,
    )
    expect(screen.getByTestId("requests-active").textContent).toContain("transcribiendo 3:20 / 12:00 (28%) · ×14 tiempo real")
    expect(screen.getByTestId("requests-finished").textContent).toContain("audio 12:00 · ×14 tiempo real")
  })
})

describe("últimas peticiones: velocidad de transcripción", () => {
  it("muestra el ×N tiempo real y la duración del audio", async () => {
    const { api } = await import("@/api/client")
    ;(api.stats as unknown as { recent: unknown }).recent = vi.fn().mockResolvedValue({
      requests: [
        {
          id: "t", modelId: "whisper-large-v3-turbo", backendType: "whisper", requestKind: "audio_transcription",
          endpointPath: "/v1/audio/transcriptions", statusCode: 200, startedAt: new Date().toISOString(),
          durationMs: 5192, inputTokens: null, outputTokens: 900, error: null, userId: null, username: "ana",
          groupId: null, groupName: null, apiKeyName: null, clientAddr: null, userAgent: null, inFlight: false,
          audioSeconds: 150.3,
        },
      ],
    })
    const { RecentRequestsTable } = await import("@/components/dashboard/RecentRequestsTable")
    render(<RecentRequestsTable />)
    const cell = await screen.findByTestId("transcription-speed")
    expect(cell.textContent).toContain("×29 tiempo real")
    expect(cell.textContent).toContain("2:30 de audio")
  })
})

describe("últimas peticiones: vídeo generado", () => {
  it("muestra los fps de generación, los fotogramas y el desglose cola/carga/generación", async () => {
    const { api } = await import("@/api/client")
    ;(api.stats as unknown as { recent: unknown }).recent = vi.fn().mockResolvedValue({
      requests: [
        {
          id: "v", modelId: "video", backendType: "comfyui_video", requestKind: "video_generation",
          endpointPath: "/v1/videos", statusCode: 200, startedAt: new Date().toISOString(),
          durationMs: 95_000, inputTokens: null, outputTokens: null, error: null, userId: null, username: "ana",
          groupId: null, groupName: null, apiKeyName: null, clientAddr: null, userAgent: null, inFlight: false,
          generationMs: 60_000, videoFps: 2.02, videoFrames: 121,
          runtimeTelemetry: { queue_ms: 10_000, load_ms: 25_000 },
        },
      ],
    })
    const { RecentRequestsTable } = await import("@/components/dashboard/RecentRequestsTable")
    render(<RecentRequestsTable />)
    const cell = await screen.findByTestId("video-speed")
    expect(cell.textContent).toContain("2.02 fps")
    expect(cell.textContent).toContain("121 fotogramas")
    const timing = screen.getByTestId("timing-breakdown")
    expect(timing.title).toContain("cola: 10 s")
    expect(timing.title).toContain("carga: 25 s")
    expect(timing.title).toContain("generación: 1m00s")
  })
})
