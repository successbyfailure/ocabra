// @vitest-environment jsdom
// Página Entrenamiento entera: qué pide a la API, qué pasa a cada pestaña,
// los recuentos de las pestañas, los errores y el sondeo mientras algo trabaja.
// Las pestañas hijas (LoraJobsTab, TrainingDatasets, WakewordTab…) tienen sus
// propios tests; aquí se sustituyen por versiones mínimas que enseñan lo que
// reciben.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  datasets: vi.fn(),
  jobs: vi.fn(),
  wakeword: vi.fn(),
  options: vi.fn(),
  toastError: vi.fn(),
}))

vi.mock("sonner", () => ({ toast: { error: mocks.toastError, success: vi.fn() } }))

vi.mock("@/api/client", () => ({
  api: {
    training: {
      datasets: { list: mocks.datasets },
      jobs: { list: mocks.jobs },
      wakeword: { jobs: { list: mocks.wakeword } },
      options: mocks.options,
    },
  },
}))

vi.mock("@/pages/training/StorageCard", () => ({ StorageCard: () => null }))
vi.mock("@/pages/training/TrainingJobDialog", () => ({
  TrainingJobDialog: ({ open, initial }: { open: boolean; initial: { name: string } | null }) =>
    open ? <div role="dialog">Diálogo: {initial ? `duplicar ${initial.name}` : "nuevo"}</div> : null,
}))
vi.mock("@/pages/training/LoraJobsTab", () => ({
  LoraJobsTab: ({ jobs, onNew, onDuplicate }: { jobs: { name: string }[]; onNew: () => void; onDuplicate: (j: unknown) => void }) => (
    <div data-testid="lora-tab">
      {jobs.map((j) => (
        <span key={j.name}>{j.name}</span>
      ))}
      <button type="button" onClick={onNew}>
        stub-nuevo
      </button>
      {jobs[0] && (
        <button type="button" onClick={() => onDuplicate(jobs[0])}>
          stub-duplicar
        </button>
      )}
    </div>
  ),
}))
vi.mock("@/pages/training/TrainingDatasets", () => ({
  TrainingDatasets: ({ datasets }: { datasets: { name: string }[] }) => (
    <div data-testid="datasets-tab">{datasets.map((d) => d.name).join(", ")}</div>
  ),
}))
vi.mock("@/pages/training/wakeword/WakewordTab", async (importOriginal) => {
  const real = await importOriginal<typeof import("@/pages/training/wakeword/WakewordTab")>()
  return {
    ...real,
    WakewordTab: ({ jobs, zeroData }: { jobs: { name: string }[]; zeroData: boolean }) => (
      <div data-testid="wakeword-tab">
        {zeroData ? "modo zero-data" : jobs.map((j) => j.name).join(", ")}
      </div>
    ),
  }
})

import { Training } from "@/pages/Training"

function renderAt(path = "/training") {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Training />
    </MemoryRouter>,
  )
}

const job = (name: string, status = "completed") => ({ id: name, name, status })
const dataset = (name: string, status = "ready") => ({ id: name, name, status })

function tab(name: RegExp) {
  return screen.getAllByRole("tab").find((t) => name.test(t.textContent ?? ""))!
}

describe("página Entrenamiento", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.options.mockResolvedValue({ gpus: [] })
    mocks.datasets.mockResolvedValue([dataset("mezcla-tools")])
    mocks.jobs.mockResolvedValue([job("gemma-v1"), job("gemma-v2")])
    mocks.wakeword.mockResolvedValue([job("oye-glados"), job("hey-casa"), job("ok-taller")])
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it("carga entrenamientos, datasets y palabras y cuenta cada pestaña", async () => {
    renderAt()

    expect(await screen.findByText("gemma-v1")).toBeTruthy()
    expect(screen.getByText("gemma-v2")).toBeTruthy()
    await waitFor(() => expect(tab(/Palabras de activación/).textContent).toContain("3"))
    expect(tab(/^LoRA/).textContent).toContain("2")
    expect(screen.getByRole("tab", { name: "Entrenamientos (2)" })).toBeTruthy()
    expect(screen.getByRole("tab", { name: "Datasets (1)" })).toBeTruthy()
    expect(mocks.options).toHaveBeenCalledTimes(1)
  })

  it("?tab=datasets abre la subpestaña de datasets dentro de LoRA", async () => {
    renderAt("/training?tab=datasets")
    expect((await screen.findByTestId("datasets-tab")).textContent).toBe("mezcla-tools")
    expect(screen.queryByTestId("lora-tab")).toBeNull()
    expect(screen.getByRole("tab", { name: "Datasets (1)" }).getAttribute("aria-selected")).toBe("true")
  })

  it("las palabras de activación se ven al cambiar de pestaña", async () => {
    renderAt()
    await screen.findByText("gemma-v1")

    fireEvent.mouseDown(tab(/Palabras de activación/))

    expect((await screen.findByTestId("wakeword-tab")).textContent).toBe("oye-glados, hey-casa, ok-taller")
  })

  it("sin nada todavía: pestañas a cero", async () => {
    mocks.datasets.mockResolvedValue([])
    mocks.jobs.mockResolvedValue([])
    mocks.wakeword.mockResolvedValue([])
    renderAt()

    await waitFor(() => expect(tab(/Palabras de activación/).textContent).toContain("0"))
    expect(screen.getByRole("tab", { name: "Entrenamientos (0)" })).toBeTruthy()
    expect(screen.getByRole("tab", { name: "Datasets (0)" })).toBeTruthy()
  })

  it("un error de la API se avisa con su mensaje", async () => {
    mocks.jobs.mockRejectedValue(new Error("500: database is down"))
    mocks.wakeword.mockRejectedValue(new Error("502 Bad Gateway"))
    renderAt()

    await waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith("500: database is down"))
    expect(mocks.toastError).toHaveBeenCalledWith("502 Bad Gateway")
  })

  it("en modo zero-data las palabras no dan error ni recuento", async () => {
    mocks.wakeword.mockRejectedValue(
      Object.assign(new Error("Training is disabled in zero-data privacy mode"), { status: 403 }),
    )
    renderAt("/training?tab=wakeword")

    expect((await screen.findByTestId("wakeword-tab")).textContent).toBe("modo zero-data")
    expect(mocks.toastError).not.toHaveBeenCalled()
    expect(tab(/Palabras de activación/).textContent).not.toMatch(/\d/)
  })

  it("Actualizar relee solo la pestaña activa", async () => {
    renderAt()
    await screen.findByText("gemma-v1")
    await waitFor(() => expect(mocks.wakeword).toHaveBeenCalledTimes(1))

    fireEvent.click(screen.getByRole("button", { name: /Actualizar/ }))

    await waitFor(() => expect(mocks.jobs).toHaveBeenCalledTimes(2))
    expect(mocks.datasets).toHaveBeenCalledTimes(2)
    expect(mocks.wakeword).toHaveBeenCalledTimes(1)
    expect(mocks.options).toHaveBeenCalledTimes(2)
  })

  it("mientras un entrenamiento corre relee cada 5 s; si no, no", async () => {
    vi.useFakeTimers()
    mocks.jobs.mockResolvedValue([job("gemma-v3", "training")])
    renderAt()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(mocks.jobs).toHaveBeenCalledTimes(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000)
    })
    expect(mocks.jobs).toHaveBeenCalledTimes(2)

    // Acaba: deja de sondear.
    mocks.jobs.mockResolvedValue([job("gemma-v3", "completed")])
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000)
    })
    const calls = mocks.jobs.mock.calls.length
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000)
    })
    expect(mocks.jobs).toHaveBeenCalledTimes(calls)
    // Las palabras de activación no estaban trabajando: nunca se releyeron.
    expect(mocks.wakeword).toHaveBeenCalledTimes(1)
  })

  it("«Duplicar» abre el diálogo con el trabajo de partida", async () => {
    renderAt()
    await screen.findByText("gemma-v1")

    fireEvent.click(screen.getByRole("button", { name: "stub-duplicar" }))
    expect(screen.getByRole("dialog").textContent).toBe("Diálogo: duplicar gemma-v1")
  })
})
