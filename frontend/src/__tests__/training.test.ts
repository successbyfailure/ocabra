import { describe, expect, it } from "vitest"
import { curveRows } from "@/pages/training/TrainingJobDetail"
import { podCostCap } from "@/pages/training/TrainingJobDialog"
import { statsTable } from "@/pages/training/TrainingDatasets"
import { elapsed, jobProgressPct } from "@/pages/training/trainingFormat"
import type { CloudGpuType, TrainingJob } from "@/types"

const job = (extra: Partial<TrainingJob>): TrainingJob => ({
  id: "j", name: "n", datasetId: null, baseModel: "b", servedModelId: null, params: {}, target: "local",
  targetSpec: { gpu: 1 }, status: "running", phase: null, progress: null, curve: null, report: null,
  artifacts: null, profileId: null, podId: null, costPerHr: null, error: null, createdAt: null,
  startedAt: null, finishedAt: null, ...extra,
})

describe("entrenamiento", () => {
  it("junta loss y eval por paso para la gráfica", () => {
    expect(curveRows({ loss: [[10, 1.2], [20, 1.0]], eval_loss: [[20, 1.1]] })).toEqual([
      { step: 10, loss: 1.2 },
      { step: 20, loss: 1.0, eval_loss: 1.1 },
    ])
    expect(curveRows(null)).toEqual([])
  })

  it("calcula el progreso y el tiempo", () => {
    expect(jobProgressPct(job({ progress: { step: 50, total_steps: 200 } }))).toBe(25)
    expect(jobProgressPct(job({ progress: null }))).toBeNull()
    expect(jobProgressPct(job({ status: "completed" }))).toBe(100)
    expect(elapsed("2026-12-03T00:00:00Z", "2026-12-03T01:05:00Z")).toBe("1 h 5 min")
    expect(elapsed(null, null)).toBe("")
  })

  it("acota el coste del pod con el tope de horas", () => {
    const gpu = { price_secure: 0.59, price_community: 0.35 } as CloudGpuType
    expect(podCostCap(gpu, "SECURE", 6)).toBeCloseTo(3.54)
    expect(podCostCap(gpu, "COMMUNITY", 2)).toBeCloseTo(0.7)
    expect(podCostCap(undefined, "SECURE", 6)).toBeNull()
  })

  it("monta la tabla por fuente si stats la trae", () => {
    const table = statsTable({ by_source: { "nvidia/When2Call": { read: 100, kept: 80, note: "x" } } })
    expect(table?.columns).toEqual(["read", "kept"])
    expect(table?.rows[0][0]).toBe("nvidia/When2Call")
    expect(statsTable({ total: 3 })).toBeNull()
  })
})

describe("estadísticas del entrenamiento", () => {
  it("resume velocidad, tokens, coste y versiones", async () => {
    const { reportFacts } = await import("@/pages/training/TrainingJobDetail")
    const facts = Object.fromEntries(
      reportFacts({
        throughput: { tokens_per_s: 1234.5, s_per_step: 9.87 },
        tokens: { input_tokens: 19000000, trained_tokens: 4000000 },
        cost_usd: 1.234,
        pod_hours: 5.6,
        versions: { torch: "2.11.0", trl: "1.18.0" },
      }),
    )
    expect(Object.keys(facts)).toEqual([
      "Velocidad", "Por paso", "Tokens del dataset", "Tokens que se entrenan", "Coste del pod", "Versiones",
    ])
    expect(facts.Versiones).toBe("torch 2.11.0 · trl 1.18.0")
  })

  it("estima lo que falta y el coste en marcha", async () => {
    const { liveEstimate } = await import("@/pages/training/TrainingJobDetail")
    const running = job({
      status: "running", target: "pod", costPerHr: 0.6, startedAt: "2026-12-03T00:00:00Z",
      progress: { step: 100, total_steps: 400, eta_s: 3 * 3600 + 600 },
    })
    expect(liveEstimate(running, Date.parse("2026-12-03T02:00:00Z"))).toBe("faltan 3 h 10 min · ~1.20 $ hasta ahora")
    expect(liveEstimate(job({ status: "queued" }))).toBeNull()
  })
})

describe("memoria del entrenamiento", () => {
  it("estima memoria y batch que cabe", async () => {
    const { estimateMemory } = await import("@/pages/training/TrainingJobDialog")
    const base = { served_model_id: "m", base_model: "b", chat_template: "gemma-4", memory: { qlora_gc: { fixed_gib: 7.6, per_1k_tokens_gib: 0.37 } } }
    const opts = { fourBit: true, checkpointing: true, seq: 4096, effective: 8, auto: true, batch: 2 }
    // A40 (48 GB): cabe batch 8 (~19.7 GiB, como se midió).
    expect(estimateMemory(base, opts, 48)).toMatchObject({ batch: 8, fits: true })
    // 3060 (12 GB): batch 2 (~10.6 GiB) dentro del 90 %.
    expect(estimateMemory(base, opts, 12)).toMatchObject({ batch: 2, fits: true })
    // 8 GB: ni batch 1 cabe con margen.
    expect(estimateMemory(base, opts, 8)).toMatchObject({ batch: 1, fits: false })
    // Sin 4 bits no hay medidas: null.
    expect(estimateMemory(base, { ...opts, fourBit: false }, 48)).toBeNull()
  })
})

describe("prueba tras entrenar", () => {
  it("resume los dos modos y nombra los casos fallidos", async () => {
    const { smokeText } = await import("@/pages/training/TrainingJobDetail")
    const text = smokeText({
      ok: false,
      modes: { plain: { ok: 4, total: 4 }, thinking: { ok: 3, total: 4 } },
      cases: [
        { case: "parallel", thinking: true, problems: ["empty_thought"] },
        { case: "json", thinking: false, problems: [] },
      ],
    })
    expect(text).toBe("sin pensar 4/4 · pensando 3/4 — parallel (pensando): empty_thought")
    expect(smokeText({ ok: null, error: "OOM" })).toBe("no se pudo hacer: OOM")
  })
})
