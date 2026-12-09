// @vitest-environment jsdom
import { act, fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { normalizeEstimate, normalizeJob, normalizeTestResult } from "@/api/wakeword"
import { ConfirmAction } from "@/pages/training/common/ConfirmAction"
import { mergeSeries, overlaySeries, seriesFromCurve } from "@/pages/training/common/CurveChart"
import { fromPercent, toPercent } from "@/pages/training/common/fields"
import { EMPTY_FILTER, filterJobs } from "@/pages/training/common/JobList"
import { StageLadder } from "@/pages/training/common/StageLadder"
import { StatusBadge } from "@/pages/training/common/StatusBadge"
import { MAX_COMPARE, readTrainingUrl, toggleCompare, writeTrainingUrl } from "@/pages/training/common/urlState"
import {
  benchmarkUrl,
  cancelDescription,
  estimateLoraDuration,
  formFromJob,
  loraCompareRows,
  nextName,
  paramsFromForm,
} from "@/pages/training/loraLogic"
import { RecipeForm } from "@/pages/training/RecipeForm"
import { quotaTotal, setAt, type JsonObject } from "@/pages/training/recipeLogic"
import { statsSections } from "@/pages/training/TrainingDatasets"
import {
  assessTake,
  countTakes,
  guidedFilename,
  promptFor,
  promptFromFilename,
  GUIDED_PROMPTS,
} from "@/pages/training/wakeword/recordingQuality"
import { mergeSuggestions } from "@/pages/training/wakeword/steps/StepPhrase"
import { testSummary } from "@/pages/training/wakeword/VoiceTestPanel"
import { esphomeYaml, manifestCutoff, waitingNotice, wakewordCompareRows } from "@/pages/training/wakeword/wakewordLogic"
import type { TrainingJob } from "@/types"

const mocks = vi.hoisted(() => ({ jobsGet: vi.fn(), setCutoff: vi.fn() }))

vi.mock("@/api/client", () => ({
  api: {
    training: {
      wakeword: {
        estimate: vi.fn().mockResolvedValue({ stages: [], totalSeconds: null, basis: null }),
        sampleSets: { list: vi.fn().mockResolvedValue([]), files: vi.fn().mockResolvedValue([]), create: vi.fn(), upload: vi.fn(), fileUrl: () => "" },
        jobs: {
          get: mocks.jobsGet,
          log: vi.fn().mockResolvedValue([]),
          cancel: vi.fn(),
          remove: vi.fn(),
          setCutoff: mocks.setCutoff,
          test: vi.fn(),
          downloadUrl: (id: string, kind: string) => `/dl/${id}/${kind}`,
        },
      },
    },
  },
}))

function loraJob(over: Partial<TrainingJob> = {}): TrainingJob {
  return {
    id: "a", name: "gemma-v1", datasetId: "d1", baseModel: "google/gemma", servedModelId: "gemma4:12b",
    params: { chat_template: "gemma-4", lora: { r: 32, alpha: 32, load_in_4bit: true }, train: { epochs: 2, max_steps: -1, learning_rate: 0.0001, batch_size: "auto", effective_batch: 16, max_seq_len: 2048, checkpoint_steps: 100 } },
    target: "local", targetSpec: { gpu: 1 }, status: "completed", phase: null, progress: { total_steps: 100 }, curve: { loss: [[1, 2], [2, 1.5]] },
    report: { train_loss: 0.5, train_s: 1000, load_s: 60, throughput: { s_per_step: 16 } }, artifacts: null, profileId: null, podId: null,
    costPerHr: null, error: null, createdAt: null, startedAt: null, finishedAt: null, ...over,
  }
}

describe("componentes comunes", () => {
  it("el badge dice «Esperando GPU» si el trabajo espera", () => {
    const { rerender } = render(<StatusBadge status="training" />)
    expect(screen.getByText("Entrenando")).toBeTruthy()
    rerender(<StatusBadge status="training" waiting />)
    expect(screen.getByText("Esperando GPU")).toBeTruthy()
  })

  it("ConfirmAction pide confirmación antes de actuar", () => {
    const onConfirm = vi.fn()
    render(<ConfirmAction title="Borrar la toma" description="No se puede deshacer" confirmLabel="Sí, borrar" onConfirm={onConfirm}>Borrar</ConfirmAction>)
    fireEvent.click(screen.getByRole("button", { name: "Borrar" }))
    expect(onConfirm).not.toHaveBeenCalled()
    expect(screen.getByText("No se puede deshacer")).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Sí, borrar" }))
    expect(onConfirm).toHaveBeenCalledOnce()
  })

  it("la escalera marca la etapa en curso", () => {
    render(<StageLadder stages={[{ id: "a", label: "A" }, { id: "b", label: "B" }, { id: "c", label: "C" }]} current={1} completed={false} active currentPct={40} />)
    expect(screen.getByText("B 40 %").getAttribute("aria-current")).toBe("step")
  })

  it("filtra por estado, tipo y texto sin acentos", () => {
    const jobs = [
      { s: "running", k: "es", t: "Oye Cabra" },
      { s: "failed", k: "es", t: "hola glados" },
      { s: "completed", k: "en", t: "hey cabrá" },
    ]
    const get = (j: (typeof jobs)[number]) => ({ status: j.s, kind: j.k, text: j.t })
    expect(filterJobs(jobs, { ...EMPTY_FILTER, search: "cabra" }, get).map((j) => j.t)).toEqual(["Oye Cabra", "hey cabrá"])
    expect(filterJobs(jobs, { ...EMPTY_FILTER, status: "active" }, get)).toHaveLength(1)
    expect(filterJobs(jobs, { ...EMPTY_FILTER, status: "failed", kind: "es" }, get).map((j) => j.t)).toEqual(["hola glados"])
  })

  it("junta series por paso y superpone trabajos con un color cada uno", () => {
    const s = seriesFromCurve({ loss: [[1, 2], [2, 1]], eval_loss: [[2, 1.5]], basura: "x" })
    expect(s.map((x) => x.key)).toEqual(["loss", "eval_loss"])
    expect(mergeSeries(s)).toEqual([{ step: 1, loss: 2 }, { step: 2, loss: 1, eval_loss: 1.5 }])
    const o = overlaySeries([{ name: "a", curve: { loss: [[1, 1]] } }, { name: "b", curve: { loss: [[1, 2]], eval_loss: [[1, 3]] } }], ["loss", "eval_loss"])
    expect(o.map((x) => x.key)).toEqual(["0:loss", "1:loss", "1:eval_loss"])
    expect(o[0].color).not.toBe(o[1].color)
    expect(o[2].dashed).toBe(true)
  })

  it("porcentajes ↔ fracciones", () => {
    expect(toPercent(0.15)).toBe(15)
    expect(fromPercent(30)).toBe(0.3)
    expect(fromPercent(toPercent(0.025))).toBe(0.025)
  })
})

describe("estado en la URL", () => {
  it("lee pestaña, trabajo, comparación y asistente", () => {
    const st = readTrainingUrl(new URLSearchParams("tab=wakeword&job=j1&compare=a,b,a,c,d&wizard=new"))
    expect(st).toEqual({ tab: "wakeword", section: "words", job: "j1", compare: ["a", "b", "c"], wizard: "new" })
    expect(readTrainingUrl(new URLSearchParams("tab=raro")).tab).toBe("jobs")
    // Apartado de palabras de activación: «dispositivos» va en la URL; uno raro (o el
    // viejo «recordings», que ahora está en la ficha de cada palabra) abre «palabras»
    expect(readTrainingUrl(new URLSearchParams("tab=wakeword&section=devices")).section).toBe("devices")
    expect(readTrainingUrl(new URLSearchParams("section=recordings")).section).toBe("words")
    expect(writeTrainingUrl(new URLSearchParams("tab=wakeword"), { section: "devices" }).get("section")).toBe("devices")
    expect(writeTrainingUrl(new URLSearchParams("tab=wakeword&section=devices"), { tab: "jobs" }).get("section")).toBeNull()
  })

  it("cambiar de pestaña limpia la selección y conserva otros parámetros", () => {
    const next = writeTrainingUrl(new URLSearchParams("job=j1&compare=a,b&otro=1"), { tab: "datasets" })
    expect(next.get("tab")).toBe("datasets")
    expect(next.get("job")).toBeNull()
    expect(next.get("compare")).toBeNull()
    expect(next.get("otro")).toBe("1")
    const back = writeTrainingUrl(next, { tab: "jobs", job: "x" })
    expect(back.get("tab")).toBeNull()
    expect(back.get("job")).toBe("x")
  })

  it("compara como mucho tres", () => {
    let list: string[] = []
    for (const id of ["a", "b", "c", "d"]) list = toggleCompare(list, id)
    expect(list).toHaveLength(MAX_COMPARE)
    expect(toggleCompare(list, "b")).toEqual(["a", "c"])
  })
})

describe("LoRA", () => {
  it("duplica con los parámetros usados y los devuelve igual", () => {
    const job = loraJob()
    const form = formFromJob(job, { train: { warmup_ratio: 0.03 } })
    expect(form).toMatchObject({ name: "gemma-v2", datasetId: "d1", served: "gemma4:12b", gpu: 1, epochs: 2, maxSteps: null, rank: 32, effective: 16, autoBatch: true, seq: 2048 })
    const params = paramsFromForm(form, undefined, { train: { warmup_ratio: 0.03 } })
    expect(params.train).toMatchObject({ epochs: 2, max_steps: -1, learning_rate: 0.0001, batch_size: "auto", effective_batch: 16, warmup_ratio: 0.03, checkpoint_steps: 100 })
    expect(params.lora).toMatchObject({ r: 32, alpha: 32 })
    expect(nextName("prueba")).toBe("prueba-2")
  })

  it("el texto de cancelar depende del checkpoint", () => {
    expect(cancelDescription(loraJob({ artifacts: null }))).toMatch(/se pierde/)
    const withCk = cancelDescription(loraJob({ target: "pod", artifacts: { checkpoint: { step: 400, path: "x", mb: 10, at: "2026-12-07" } } }))
    expect(withCk).toMatch(/podrás reanudar/)
    expect(withCk).not.toMatch(/se pierde/)
  })

  it("estima la duración con entrenamientos anteriores del mismo modelo", () => {
    // 16 s/paso con 16 por paso = 1 s/ejemplo; 1000 ejemplos × 2 épocas + 60 s de carga
    const est = estimateLoraDuration([loraJob(), loraJob({ servedModelId: "otro" })], { served: "gemma4:12b", target: "local", gpu: 1, examples: 1000, epochs: 2, maxSteps: null, effective: 8 })
    expect(est).toEqual({ seconds: 2060, basis: 1 })
    expect(estimateLoraDuration([], { served: "gemma4:12b", target: "local", gpu: 1, examples: 1000, epochs: 1, maxSteps: null, effective: 8 })).toBeNull()
  })

  it("compara métricas y enlaza Benchmarks con el perfil", () => {
    const rows = loraCompareRows([loraJob(), loraJob({ id: "b", report: { train_loss: 0.4 } })], [])
    const f = (v: number) => v.toLocaleString(undefined, { maximumFractionDigits: 4 })
    expect(rows.find(([l]) => l === "Loss final")?.[1]).toEqual([f(0.5), f(0.4)])
    expect(benchmarkUrl("gemma4:12b-pi")).toBe("/benchmarks?profile=gemma4%3A12b-pi")
  })
})

describe("receta como formulario", () => {
  const recipe: JsonObject = {
    name: "r",
    description: "d",
    seed: 1,
    eval_fraction: 0.02,
    categories: { parallel: 100, single: 50 },
    normalize: { keep_reasoning: true, max_approx_tokens: 4096 },
    sources: [{ id: "toucan", repo: "x/y", loader: { type: "parquet" }, max_rows: null, weight: { parallel: 1, default: 0.5 }, max_per_category: { parallel: 80 } }],
    notes: ["no tocar"],
  }

  it("setAt no muta y conserva el resto", () => {
    const out = setAt(recipe, ["sources", 0, "weight", "parallel"], 0.7)
    expect((recipe.sources as JsonObject[])[0].weight).toEqual({ parallel: 1, default: 0.5 })
    expect(out).toEqual({ ...recipe, sources: [{ ...(recipe.sources as JsonObject[])[0], weight: { parallel: 0.7, default: 0.5 } }] })
    expect(quotaTotal(recipe.categories as Record<string, number>)).toBe(150)
  })

  it("editar un cupo, un porcentaje y un límite cambia solo eso", () => {
    let current = recipe
    const onChange = vi.fn((r: JsonObject) => (current = r))
    const { rerender } = render(<RecipeForm recipe={current} onChange={onChange} original={recipe} />)
    fireEvent.change(screen.getAllByLabelText("parallel (llamadas en paralelo)")[0], { target: { value: "120" } })
    rerender(<RecipeForm recipe={current} onChange={onChange} original={recipe} />)
    fireEvent.change(screen.getByLabelText(/Reservado para evaluar/), { target: { value: "5" } })
    rerender(<RecipeForm recipe={current} onChange={onChange} original={recipe} />)
    fireEvent.change(screen.getByLabelText(/Filas máximas/), { target: { value: "2000" } })
    expect(current).toEqual({
      ...recipe,
      eval_fraction: 0.05,
      categories: { parallel: 120, single: 50 },
      sources: [{ ...(recipe.sources as JsonObject[])[0], max_rows: 2000 }],
    })
  })

  it("quitar una fuente permite volver a añadirla", () => {
    let current = recipe
    const onChange = (r: JsonObject) => (current = r)
    const { rerender } = render(<RecipeForm recipe={current} onChange={onChange} original={recipe} />)
    fireEvent.click(screen.getByRole("button", { name: /Quitar$/ }))
    expect(current.sources).toEqual([])
    rerender(<RecipeForm recipe={current} onChange={onChange} original={recipe} />)
    fireEvent.click(screen.getByRole("button", { name: /toucan/ }))
    expect(current).toEqual(recipe)
  })

  it("reparte las estadísticas en tablas", () => {
    const sec = statsSections({ total: 1500, by_category: { parallel: 100 }, by_source: { toucan: { kept: 10, dropped: 2 } }, weird: [1] })
    expect(sec.scalars).toEqual([["total", (1500).toLocaleString()]])
    expect(sec.maps[0][0]).toBe("by_category")
    expect(sec.matrices[0][1].columns).toEqual(["kept", "dropped"])
    expect(sec.rest).toEqual({ weird: [1] })
  })
})

describe("grabación guiada", () => {
  const tone = (amp: number, seconds: number, rate = 16000) => {
    const a = new Float32Array(Math.round(seconds * rate))
    for (let i = 0; i < a.length; i++) a[i] = amp * Math.sin((2 * Math.PI * 440 * i) / rate)
    return a
  }

  it("da por buena una toma normal y señala baja, saturada y corta", () => {
    expect(assessTake(tone(0.3, 2), 16000).ok).toBe(true)
    expect(assessTake(tone(0.005, 2), 16000).issues.join()).toMatch(/Casi no se oye/)
    const clipped = tone(1.5, 2).map((v) => Math.max(-1, Math.min(1, v)))
    expect(assessTake(clipped, 16000).issues.join()).toMatch(/Satura/)
    expect(assessTake(tone(0.3, 0.3), 16000).issues.join()).toMatch(/corta/)
  })

  it("rota indicaciones y cuenta por persona e indicación", () => {
    expect(promptFor(0).id).toBe(GUIDED_PROMPTS[0].id)
    expect(promptFor(GUIDED_PROMPTS.length + 1).id).toBe(GUIDED_PROMPTS[1].id)
    expect(GUIDED_PROMPTS.some((p) => /ruido de fondo/.test(p.text))).toBe(true)
    const name = guidedFilename("lejos", "webm", 123)
    expect(promptFromFilename(name)).toBe("lejos")
    expect(promptFromFilename("toma-123.webm")).toBeNull()
    expect(countTakes([{ speaker: "Ana", prompt: "lejos" }, { speaker: "Ana", prompt: "lejos" }, { speaker: "Luis", prompt: "normal" }])).toEqual({ Ana: { lejos: 2 }, Luis: { normal: 1 } })
  })
})

describe("palabras de activación: funciones nuevas", () => {
  beforeEach(() => vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} }))

  it("aviso de espera con el motivo y desde cuándo", () => {
    const now = Date.parse("2026-12-07T12:00:00Z")
    const w = waitingNotice({ waiting: { reason: "tráfico en whisper", since: now / 1000 - 600 } }, now)
    expect(w?.title).toMatch(/Esperando hueco en la GPU: hay tráfico de usuarios/)
    expect(w?.detail).toBe("tráfico en whisper")
    expect(w?.since).toMatch(/^desde las \d\d:\d\d \(hace 10 min\)$/)
    expect(waitingNotice({ stage: "clones" })).toBeNull()
  })

  it("muestra el aviso de espera en el detalle", async () => {
    const job = normalizeJob({ id: "w", wake_word: "oye glados", status: "preparing", phase: "clones", progress: { waiting: { reason: "cola", since: Date.now() / 1000 } } })
    mocks.jobsGet.mockResolvedValue(job)
    const { WakewordJobDetail } = await import("@/pages/training/wakeword/WakewordJobDetail")
    await act(async () => {
      render(<WakewordJobDetail job={job} onChanged={vi.fn()} onImprove={vi.fn()} />)
    })
    expect(screen.getByTestId("ww-waiting").textContent).toMatch(/Esperando hueco en la GPU/)
    expect(screen.getByText("Esperando GPU")).toBeTruthy()
  })

  it("el YAML refleja el umbral servido y se puede guardar el del deslizador", async () => {
    const ROC = [
      { cutoff: 0.5, frr: 0.02, faph: 3 },
      { cutoff: 0.9, frr: 0.06, faph: 1 },
      { cutoff: 0.95, frr: 0.1, faph: 0.5 },
    ]
    const job = normalizeJob({
      id: "j1", wake_word: "oye cabra", status: "completed", public_url: "https://h/wakewords/j1/t/oye_cabra.json",
      report: { probability_cutoff: 0.95, served_cutoff: 0.9, roc: ROC },
    })
    expect(manifestCutoff(job.report)).toBe(0.9)
    mocks.jobsGet.mockResolvedValue(job)
    mocks.setCutoff.mockResolvedValue(normalizeJob({ ...job, id: "j1", wake_word: "oye cabra", status: "completed", report: { probability_cutoff: 0.95, served_cutoff: 0.5, roc: ROC } }))
    const { WakewordJobDetail } = await import("@/pages/training/wakeword/WakewordJobDetail")
    await act(async () => {
      render(<WakewordJobDetail job={job} onChanged={vi.fn()} onImprove={vi.fn()} />)
    })
    // Con el umbral servido (0,90) el YAML no necesita probability_cutoff.
    expect(screen.getByTestId("ww-yaml").textContent).not.toContain("probability_cutoff")
    fireEvent.change(screen.getByLabelText("Umbral"), { target: { value: "0.5" } })
    expect(screen.getByTestId("ww-yaml").textContent).toContain("probability_cutoff: 0.50")
    fireEvent.click(screen.getByRole("button", { name: /Guardar umbral/ }))
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /^Guardar$/ }))
    })
    expect(mocks.setCutoff).toHaveBeenCalledWith("j1", { probability_cutoff: 0.5 })
    expect(screen.getByTestId("ww-yaml").textContent).not.toContain("probability_cutoff")
    expect(esphomeYaml("u", 0.9, 0.9)).not.toContain("probability_cutoff")
  })

  it("compara por fuente, FA/h y umbral", () => {
    const a = normalizeJob({ id: "a", wake_word: "x", report: { probability_cutoff: 0.9, expected_faph: 0.4, by_source: { user: { recall: 0.8 }, adversarial: { false_accept: 0.1 } } } })
    const b = normalizeJob({ id: "b", wake_word: "x", report: { probability_cutoff: 0.95, served_cutoff: 0.92, expected_faph: 0.2, by_source: { user_recordings: { recall: 0.9 } } } })
    const rows = Object.fromEntries(wakewordCompareRows([a, b]))
    expect(rows["Umbral servido"]).toEqual(["0.90", "0.92"])
    expect(rows["Falsas activaciones por hora"]).toEqual(["0.40", "0.20"])
    expect(rows["Acierto · Tus grabaciones"]).toHaveLength(2)
    expect(rows["Casi palabras que se cuelan"][1]).toBe("—")
  })

  it("normaliza estimación y prueba, y resume la prueba", () => {
    const est = normalizeEstimate({ stages: [{ stage: "clones", seconds: 600 }, { stage: "training", seconds: 300 }], basis: "measured" })
    expect(est).toEqual({ stages: [{ stage: "clones", seconds: 600 }, { stage: "training", seconds: 300 }], totalSeconds: 900, basis: "measured" })
    const r = normalizeTestResult({ probabilities: [[0, 0.1], [0.5, 0.97]], detections: [0.5], cutoff: 0.9, window: 5 })
    expect(testSummary(r, null)).toMatch(/una vez/)
    expect(testSummary({ ...r, detections: [] }, null)).toMatch(/No se activó: probabilidad máxima 0.97 con el umbral en 0.90/)
  })

  it("junta sugerencias de casi palabras sin repetir ni incluir la frase", () => {
    expect(mergeSuggestions(["oye cobra"], ["Oye Cobra", "hoy cabra", "oye cabra", " "], "oye cabra")).toEqual(["oye cobra", "hoy cabra"])
  })
})

describe("filtro STT por fuente", () => {
  it("suma entrenamiento y prueba y avisa si una fuente pierde la mayoría", async () => {
    const { sttFilterRows } = await import("@/pages/training/wakeword/wakewordLogic")
    const rows = sttFilterRows({
      stt_filter: {
        seen: { piper: { kept: 635, rejected: 2365 }, qw: { kept: 979, rejected: 331 } },
        holdout: { hold: { kept: 0, rejected: 400 }, qw: { kept: 54, rejected: 18 } },
      },
    })
    const piper = rows.find((r) => r.source === "piper")!
    expect(piper.kept).toBe(635)
    expect(piper.rejected).toBe(2765)
    expect(piper.warn).toBe(true)
    expect(rows.find((r) => r.source === "qw")!.warn).toBe(false)
    expect(sttFilterRows(null)).toEqual([])
  })
})
