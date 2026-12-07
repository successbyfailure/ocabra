// @vitest-environment jsdom
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { normalizeJob, normalizeSampleSet } from "@/api/wakeword"

const mocks = vi.hoisted(() => ({
  jobsGet: vi.fn(),
  estimate: vi.fn(),
  iterate: vi.fn(),
  list: vi.fn(),
  create: vi.fn(),
  upload: vi.fn(),
  test: vi.fn(),
}))

vi.mock("@/api/client", () => ({
  api: {
    training: {
      wakeword: {
        estimate: mocks.estimate,
        sampleSets: { list: mocks.list, files: vi.fn().mockResolvedValue([]), create: mocks.create, upload: mocks.upload, fileUrl: () => "" },
        jobs: {
          get: mocks.jobsGet,
          log: vi.fn().mockResolvedValue([]),
          cancel: vi.fn(),
          remove: vi.fn(),
          setCutoff: vi.fn(),
          iterate: mocks.iterate,
          test: mocks.test,
          downloadUrl: (id: string, kind: string) => `/dl/${id}/${kind}`,
        },
      },
    },
  },
}))

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn() } }))

const ESTIMATE = {
  stages: [
    { stage: "features", seconds: 600 },
    { stage: "training", seconds: 3000 },
    { stage: "exporting", seconds: 60 },
    { stage: "evaluating", seconds: 60 },
  ],
  totalSeconds: 3720,
  basis: "measured",
}

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} })
  for (const m of Object.values(mocks)) m.mockReset()
  mocks.estimate.mockResolvedValue(ESTIMATE)
  mocks.list.mockResolvedValue([])
})

async function renderDetail(raw: Record<string, unknown>, onOpenJob = vi.fn()) {
  const job = normalizeJob({ id: "j1", wake_word: "oye cabra", language: "es", config: {}, ...raw })
  mocks.jobsGet.mockResolvedValue(job)
  const { WakewordJobDetail } = await import("@/pages/training/wakeword/WakewordJobDetail")
  await act(async () => {
    render(<WakewordJobDetail job={job} onChanged={vi.fn()} onImprove={vi.fn()} onOpenJob={onOpenJob} />)
  })
  return job
}

describe("detalle: fases y tiempo restante", () => {
  it("muestra la fase en curso con cifras y cuánto queda", async () => {
    const now = Date.now() / 1000
    await renderDetail({
      id: "j-phases",
      status: "training",
      phase: "training",
      progress: { stage: "training", step: 12000, total_steps: 25000, stage_current: "training", stage_started_at: now - 1200 },
      report: { stage_seconds: { assets: 30, generating: 300, clones: 3000, filtering: 400, features: 900 } },
    })
    const phases = screen.getByTestId("ww-phases")
    expect(phases.textContent).toContain("Paso 12.000 de 25.000")
    expect(phases.textContent).toContain("Voces sintéticas")
    expect(phases.textContent).toContain("hecha")
    await waitFor(() => expect(screen.getByTestId("ww-eta").textContent).toMatch(/Quedan ≈ \d+ min.*acabará hacia las/))
    expect(mocks.estimate).toHaveBeenCalledWith({ config: {}, gpu: null, language: "es" })
    // El detalle técnico (8 etapas) queda detrás del botón.
    expect(screen.queryByLabelText("Etapas")).toBeNull()
    fireEvent.click(screen.getByText("Ver detalle técnico"))
    expect(screen.getByLabelText("Etapas")).toBeTruthy()
  })

  it("esperando GPU: sin cuenta atrás", async () => {
    await renderDetail({
      id: "j-wait",
      status: "preparing",
      phase: "clones",
      progress: { stage_current: "clones", stage_started_at: Date.now() / 1000 - 30, waiting: { reason: "tráfico", since: Date.now() / 1000 - 60 } },
    })
    expect(screen.getByTestId("ww-eta").textContent).toMatch(/Esperando hueco en la GPU \(hay tráfico de usuarios\) desde las \d\d:\d\d/)
    expect(screen.getByTestId("ww-eta").textContent).not.toMatch(/Quedan/)
  })
})

describe("detalle: resultado y mejora", () => {
  const completed = {
    status: "completed",
    public_url: "https://h/wakewords/j1/t/oye_cabra.json",
    config: { phrases: ["oye cabra"], sources: { user_sets: [] } },
    report: {
      probability_cutoff: 0.95,
      expected_faph: 0.5,
      expected_frr: 0.22,
      by_source: { clones_unseen: { recall: 0.94, count: 300 } },
    },
  }

  it("resume el resultado en llano y lista qué hacer", async () => {
    await renderDetail({ ...completed, id: "j-sum" })
    const box = screen.getByTestId("ww-result-summary")
    expect(box.textContent).toContain("Se activa con 94 de cada 100 personas que no ha oído nunca")
    expect(box.textContent).toContain("≈1 vez cada 2 h")
    expect(box.textContent).toContain("no responde 22 de cada 100")
    for (const label of ["Copiar el YAML a ESPHome", "Probar con tu voz", "Grabar tomas y reentrenar", "Ajustar el umbral", "Ver falsas activaciones"]) {
      expect(screen.getAllByText(label).length).toBeGreaterThan(0)
    }
  })

  it("reentrena con mis tomas: estima, itera con el conjunto y abre el trabajo nuevo", async () => {
    mocks.list.mockResolvedValue([
      normalizeSampleSet({ id: "s1", name: "Oye cabra — mis tomas", kind: "positive", language: "es", phrase: "Oye Cabra", sample_count: 60, speakers: ["Ana", "Luis"] }),
    ])
    mocks.iterate.mockResolvedValue(normalizeJob({ id: "j2", wake_word: "oye cabra", status: "queued" }))
    const onOpenJob = vi.fn()
    await renderDetail({ ...completed, id: "j-retrain" }, onOpenJob)
    const panel = await screen.findByTestId("ww-improve")
    await waitFor(() => expect(panel.textContent).toContain("60 tomas de 2 personas"))
    expect(panel.textContent).toContain("60 tomas que este modelo aún no ha usado")
    mocks.estimate.mockClear()
    await act(async () => {
      fireEvent.click(screen.getByTestId("ww-retrain"))
    })
    await waitFor(() => expect(screen.getByTestId("ww-retrain-estimate").textContent).toContain("1 h 2 min"))
    const sent = mocks.estimate.mock.calls[0][0]
    expect(sent.config.sources.user_sets).toEqual(["s1"])
    expect(sent.config.reuse_samples_from).toBe("j-retrain")
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Reentrenar" }))
    })
    expect(mocks.iterate).toHaveBeenCalledWith("j-retrain", { config: { reuse_samples_from: "j-retrain", sources: { user_sets: ["s1"] } } })
    expect(onOpenJob).toHaveBeenCalledWith("j2")
  })

  it("sin tomas: ofrece crear el conjunto y no deja reentrenar", async () => {
    mocks.create.mockResolvedValue(normalizeSampleSet({ id: "new", name: "Oye cabra — mis tomas", kind: "positive", language: "es", phrase: "oye cabra" }))
    await renderDetail({ ...completed, id: "j-empty" })
    const create = await screen.findByText("Crear «Oye cabra — mis tomas» y grabar")
    expect((screen.getByTestId("ww-retrain") as HTMLButtonElement).disabled).toBe(true)
    await act(async () => {
      fireEvent.click(create)
    })
    expect(mocks.create).toHaveBeenCalledWith({ name: "Oye cabra — mis tomas", kind: "positive", language: "es", phrase: "oye cabra" })
  })

  it("una prueba que no se activó se puede añadir a mis tomas", async () => {
    mocks.test.mockResolvedValue({ probabilities: [[0.5, 0.1], [1, 0.4]], detections: [], cutoff: 0.95, window: 5 })
    mocks.create.mockResolvedValue(normalizeSampleSet({ id: "new", name: "Oye cabra — mis tomas", kind: "positive", language: "es", phrase: "oye cabra" }))
    mocks.upload.mockResolvedValue({ added: [{ name: "x.wav" }], rejected: [] })
    await renderDetail({ ...completed, id: "j-test" })
    const file = new File(["abc"], "prueba.webm", { type: "audio/webm" })
    const input = screen.getByText("Subir un audio (≤15 s)").querySelector("input")!
    await act(async () => {
      fireEvent.change(input, { target: { files: [file] } })
    })
    const follow = await screen.findByTestId("ww-test-followup")
    expect(follow.textContent).toContain("¿Dijiste la palabra y no se activó?")
    await act(async () => {
      fireEvent.click(screen.getByText("Añadir esta toma a mis muestras"))
    })
    await waitFor(() => expect(mocks.upload).toHaveBeenCalled())
    const [setId, blobs, speaker, filename] = mocks.upload.mock.calls[0]
    expect(setId).toBe("new")
    expect(blobs).toHaveLength(1)
    expect(speaker).toBe("pruebas")
    expect(filename).toMatch(/^prueba-fallada-/)
  })
})
