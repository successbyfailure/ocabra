// @vitest-environment jsdom
import { act, fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { normalizeJob, normalizePreview, normalizeResources } from "@/api/wakeword"
import {
  buildConfig,
  countSyllables,
  defaultWizardState,
  esphomeYaml,
  estimateMinutes,
  estimateSamples,
  interpolateRoc,
  phraseWarnings,
  presetFromSteps,
  presetSteps,
  publicJsonUrl,
  stepBlocker,
  suggestNearMisses,
  wizardFromJob,
} from "@/pages/training/wakeword/wakewordLogic"
import { curveRows } from "@/pages/training/wakeword/WakewordJobDetail"

const mocks = vi.hoisted(() => ({
  resources: vi.fn(),
  sampleSetsList: vi.fn(),
  options: vi.fn(),
  jobsGet: vi.fn(),
  jobsLog: vi.fn(),
  create: vi.fn(),
}))

vi.mock("@/api/client", () => ({
  api: {
    training: {
      options: mocks.options,
      wakeword: {
        resources: mocks.resources,
        preview: vi.fn().mockResolvedValue([]),
        estimate: vi.fn().mockResolvedValue({ stages: [], totalSeconds: null, basis: null }),
        sampleSets: { list: mocks.sampleSetsList, files: vi.fn().mockResolvedValue([]), create: vi.fn(), upload: vi.fn(), fileUrl: () => "" },
        jobs: {
          create: mocks.create,
          iterate: vi.fn(),
          get: mocks.jobsGet,
          log: mocks.jobsLog,
          cancel: vi.fn(),
          remove: vi.fn(),
          downloadUrl: (id: string, kind: string) => `/dl/${id}/${kind}`,
        },
      },
    },
  },
}))

const ROC = [
  { cutoff: 0.5, frr: 0.02, faph: 3 },
  { cutoff: 0.9, frr: 0.06, faph: 1 },
  { cutoff: 0.95, frr: 0.1, faph: 0.5 },
  { cutoff: 1, frr: 1, faph: 0 },
]

describe("lógica de palabras de activación", () => {
  it("mapea perfil → pasos y estima el tiempo", () => {
    expect(presetSteps("rapido")).toBe(10_000)
    expect(presetSteps("normal")).toBe(25_000)
    expect(presetSteps("a_fondo")).toBe(50_000)
    expect(presetFromSteps(50_000)).toBe("a_fondo")
    expect(presetFromSteps(12_345)).toBe("normal")
    // 25.000 / 280 ≈ 89 min + 20–40 de preparación
    expect(estimateMinutes(25_000)).toEqual([109, 129])
    const state = defaultWizardState()
    state.wakeWord = "oye cabra"
    state.config.train = { ...state.config.train, preset: "a_fondo", steps: 1 }
    expect(buildConfig(state).train.steps).toBe(50_000)
  })

  it("construye las frases y quita duplicados de las casi palabras", () => {
    const state = { ...defaultWizardState(), wakeWord: " oye cabra ", variants: ["oshe cabra", "oye cabra"] }
    state.config.adversarial_phrases = ["oye cobra", "oshe cabra", " "]
    const config = buildConfig(state)
    expect(config.phrases).toEqual(["oye cabra", "oshe cabra"])
    expect(config.adversarial_phrases).toEqual(["oye cobra"])
  })

  it("cuenta sílabas, avisa y sugiere casi palabras", () => {
    expect(countSyllables("oye cabra")).toBe(4)
    expect(countSyllables("luz")).toBe(1)
    expect(phraseWarnings("luz").join(" ")).toMatch(/sílaba/)
    expect(phraseWarnings("hola").join(" ")).toMatch(/común/)
    expect(phraseWarnings("oye cabra")).toEqual([])
    expect(suggestNearMisses("oye cabra")).toEqual(["oye", "cabra", "oye cobra"])
  })

  it("estima las muestras con los locutores de los corpus elegidos", () => {
    const state = defaultWizardState()
    state.config.sources.clones = { ...state.config.sources.clones, engines: ["qwen"], corpora: ["mls"], per_speaker: 10 }
    const est = estimateSamples(state.config, { corpora: [{ id: "mls", name: "MLS", speakers: 50, accent: null, language: "es", license: null, sizeBytes: null, cached: null }] }, 40)
    expect(est).toEqual({ piper: 3000, libritts: 3000, clones: 500, user: 40, total: 6540 })
  })

  it("interpola FA/h y rechazos en el umbral", () => {
    expect(interpolateRoc(ROC, 0.9)).toEqual({ faph: 1, frr: 0.06 })
    const mid = interpolateRoc(ROC, 0.925)!
    expect(mid.faph).toBeCloseTo(0.75)
    expect(mid.frr).toBeCloseTo(0.08)
    expect(interpolateRoc(ROC, 0.1)).toEqual({ faph: 3, frr: 0.02 })
    expect(interpolateRoc(ROC, 1.5)).toEqual({ faph: 0, frr: 1 })
    expect(interpolateRoc([], 0.5)).toBeNull()
  })

  it("genera el YAML de ESPHome y la URL pública", () => {
    const url = "https://ocabra.local/wakewords/j1/tok/oye_cabra.json"
    expect(esphomeYaml(url)).toBe(`micro_wake_word:\n  models:\n    - model: ${url}\n`)
    expect(esphomeYaml(url, 0.95, 0.95)).not.toContain("probability_cutoff")
    expect(esphomeYaml(url, 0.9, 0.95)).toBe(`micro_wake_word:\n  models:\n    - model: ${url}\n      probability_cutoff: 0.90\n`)
    const job = normalizeJob({ id: "j1", wake_word: "Oye Cabra", public_token: "tok" })
    expect(publicJsonUrl(job, "https://h")).toBe("https://h/wakewords/j1/tok/oye_cabra.json")
    expect(publicJsonUrl({ ...job, publicUrl: "/wakewords/j1/tok/x.json" }, "https://h")).toBe("https://h/wakewords/j1/tok/x.json")
    expect(publicJsonUrl({ ...job, publicToken: null }, "https://h")).toBeNull()
  })

  it("normaliza respuestas del backend", () => {
    const job = normalizeJob({
      id: "j", wake_word: "oye cabra", status: "training", config: { phrases: ["oye cabra", "oshe cabra"], train: { preset: "rapido", steps: 10000 } },
      report: { probability_cutoff: 0.95, roc: ROC, by_source: { clones_unseen: { recall: 0.96, count: 100 }, user: 0.8 } },
    })
    expect(job.report?.roc).toHaveLength(4)
    expect(job.report?.by_source.map((r) => [r.source, r.recall])).toEqual([["clones_unseen", 0.96], ["user", 0.8]])
    const state = wizardFromJob(job)
    expect(state.variants).toEqual(["oshe cabra"])
    expect(state.config.train.preset).toBe("rapido")
    expect(state.config.sources.piper.count).toBe(3000)

    const res = normalizeResources({
      piper: { voices: [{ id: "es_ES-davefx-medium", name: "davefx" }] },
      libritts: { available: false },
      clone_engines: [{ model_id: "qwen3-tts", name: "Qwen3-TTS" }],
      corpora: [{ id: "mls", name: "MLS", speakers: 80 }],
      negatives: [{ id: "official", name: "Oficiales", license: "CC BY-NC 4.0", size_bytes: 10 }],
    })
    expect(res.piperVoices[0].id).toBe("es_ES-davefx-medium")
    expect(res.libritts.available).toBe(false)
    expect(res.cloneEngines[0].modelId).toBe("qwen3-tts")
    expect(res.library[0].nonCommercial).toBe(true)

    expect(normalizePreview({ clips: [{ audio_b64: "AAA", mime: "audio/wav", label: "v1" }] })).toEqual([
      { src: "data:audio/wav;base64,AAA", label: "v1" },
    ])
  })

  it("junta las series de la curva por paso", () => {
    expect(curveRows({ loss: [[10, 1], [20, 0.5]], recall: [[20, 0.9]] })).toEqual({
      rows: [{ step: 10, loss: 1 }, { step: 20, loss: 0.5, recall: 0.9 }],
      keys: ["loss", "recall"],
    })
  })

  it("bloquea avanzar sin palabra", () => {
    expect(stepBlocker(0, defaultWizardState())).toMatch(/palabra/)
    expect(stepBlocker(0, { ...defaultWizardState(), wakeWord: "oye cabra" })).toBeNull()
  })
})

describe("asistente", () => {
  beforeEach(() => {
    window.sessionStorage.clear()
    mocks.resources.mockResolvedValue(normalizeResources({ piper: { voices: [] }, corpora: [], clone_engines: [] }))
    mocks.sampleSetsList.mockResolvedValue([])
    mocks.options.mockResolvedValue({ gpus: [{ index: 1, name: "RTX 3060", totalVramMb: 12288, freeVramMb: 8000 }], baseModels: [], defaults: {}, image: "", pods: { available: false, reason: null } })
  })

  it("navega adelante y atrás conservando lo escrito", async () => {
    const { WakewordWizard } = await import("@/pages/training/wakeword/WakewordWizard")
    await act(async () => {
      render(<WakewordWizard onClose={vi.fn()} onCreated={vi.fn()} />)
    })
    const next = screen.getByRole("button", { name: /Siguiente/ })
    expect(next).toHaveProperty("disabled", true)
    fireEvent.change(screen.getByLabelText("Palabra o frase de activación"), { target: { value: "oye cabra" } })
    expect(screen.getByText("oye cobra")).toBeTruthy() // casi palabra sugerida
    expect(next).toHaveProperty("disabled", false)
    fireEvent.click(next)
    expect(screen.getByText(/Voces Piper/)).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: /Siguiente/ }))
    // Negativos y ruido; vuestras muestras van justo antes de entrenar
    fireEvent.click(screen.getByRole("button", { name: /Siguiente/ }))
    expect(screen.getByText(/Recomendado: entre 50 y 200 tomas/)).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: /Atrás/ }))
    fireEvent.click(screen.getByRole("button", { name: /Atrás/ }))
    fireEvent.click(screen.getByRole("button", { name: /Atrás/ }))
    expect((screen.getByLabelText("Palabra o frase de activación") as HTMLInputElement).value).toBe("oye cabra")
    // Saltar con el stepper a «Entrenar» (pasos ya alcanzados) no está permitido aún
    expect(screen.getByRole("button", { name: /Entrenar$/ }).hasAttribute("disabled")).toBe(true)
    // El paso «Resultado» nunca es navegable desde el asistente
    expect(screen.getByRole("button", { name: /Resultado/ }).hasAttribute("disabled")).toBe(true)
  })

  it("lanza el trabajo con la config del perfil elegido", async () => {
    mocks.create.mockResolvedValue(normalizeJob({ id: "new", wake_word: "oye cabra" }))
    const onCreated = vi.fn()
    const { WakewordWizard } = await import("@/pages/training/wakeword/WakewordWizard")
    await act(async () => {
      render(<WakewordWizard onClose={vi.fn()} onCreated={onCreated} />)
    })
    fireEvent.change(screen.getByLabelText("Palabra o frase de activación"), { target: { value: "oye cabra" } })
    for (let i = 0; i < 4; i++) fireEvent.click(screen.getByRole("button", { name: /Siguiente/ }))
    fireEvent.click(screen.getByRole("button", { name: /A fondo/ }))
    expect(screen.getByTestId("ww-summary").textContent).toContain("50.000")
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /^Entrenar$/ }))
    })
    const body = mocks.create.mock.calls[0][0]
    expect(body.wake_word).toBe("oye cabra")
    expect(body.gpu).toBe(1)
    expect(body.config.train).toMatchObject({ preset: "a_fondo", steps: 50_000 })
    expect(body.config.adversarial_phrases).toContain("oye cobra")
    expect(onCreated).toHaveBeenCalled()
  })
})

describe("resultado", () => {
  it("muestra el YAML y añade el umbral al mover el deslizador", async () => {
    // recharts (ResponsiveContainer) lo necesita y jsdom no lo trae.
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} })
    const job = normalizeJob({
      id: "j1", wake_word: "oye cabra", status: "completed", public_url: "https://h/wakewords/j1/t/oye_cabra.json",
      report: { probability_cutoff: 0.95, expected_faph: 0.5, expected_frr: 0.1, roc: ROC, by_source: { user: { recall: 0.9, count: 20 } } },
    })
    mocks.jobsGet.mockResolvedValue(job)
    mocks.jobsLog.mockResolvedValue([])
    const { WakewordJobDetail } = await import("@/pages/training/wakeword/WakewordJobDetail")
    await act(async () => {
      render(<WakewordJobDetail job={job} onChanged={vi.fn()} onImprove={vi.fn()} />)
    })
    expect(screen.getByTestId("ww-yaml").textContent).toBe("micro_wake_word:\n  models:\n    - model: https://h/wakewords/j1/t/oye_cabra.json\n")
    fireEvent.change(screen.getByLabelText("Umbral"), { target: { value: "0.9" } })
    expect(screen.getByTestId("ww-yaml").textContent).toContain("probability_cutoff: 0.90")
    expect(screen.getByTestId("ww-at-cutoff").textContent).toContain("1.00")
    expect(screen.getByText("Tus grabaciones")).toBeTruthy()
  })
})

describe("respuestas de subida y escucha", () => {
  it("separa clips fallidos y ficheros rechazados", async () => {
    const { normalizeUploadResult } = await import("@/api/wakeword")
    expect(normalizePreview({ clips: [{ label: "qwen #1", error: "timeout" }] })).toEqual([{ src: "", label: "qwen #1", error: "timeout" }])
    expect(normalizeUploadResult({ added: [{ name: "a.wav", seconds: 1.2 }], rejected: [{ name: "b.mp3", reason: "vacío" }] })).toMatchObject({
      added: [{ name: "a.wav", seconds: 1.2 }],
      rejected: [{ name: "b.mp3", reason: "vacío" }],
    })
  })
})

describe("modo 0 data", () => {
  it("reconoce el 403 zero_data_mode del api", async () => {
    const { isZeroDataError } = await import("@/pages/training/wakeword/WakewordTab")
    const err = Object.assign(new Error("This node runs in zero-data mode: it stores nothing"), { status: 403 })
    expect(isZeroDataError(err)).toBe(true)
    expect(isZeroDataError(Object.assign(new Error("Forbidden"), { status: 403 }))).toBe(false)
    expect(isZeroDataError(new Error("zero-data"))).toBe(false)
  })
})
