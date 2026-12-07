import { describe, expect, it } from "vitest"
import { normalizeJob } from "@/api/wakeword"
import type { WakewordEstimate } from "@/types/wakeword"
import {
  PHASES,
  STAGES,
  clockTime,
  currentStage,
  etaText,
  faphPhrase,
  fmtInt,
  iteratePayload,
  iteratedConfig,
  matchAmbientSet,
  matchPositiveSet,
  newTakes,
  normalizePhrase,
  phaseRows,
  progressKey,
  remainingTime,
  resultSummary,
  stageDetail,
  stageFraction,
  stageProgressPct,
} from "@/pages/training/wakeword/wakewordLogic"

const NOW = new Date(2026, 11, 7, 12, 0, 0).getTime()
const S = NOW / 1000

const ESTIMATE: WakewordEstimate = {
  stages: [
    { stage: "assets", seconds: 60 },
    { stage: "generating", seconds: 600 },
    { stage: "clones", seconds: 3600 },
    { stage: "filtering", seconds: 900 },
    { stage: "features", seconds: 1200 },
    { stage: "training", seconds: 5400 },
    { stage: "exporting", seconds: 60 },
    { stage: "evaluating", seconds: 120 },
  ],
  totalSeconds: 11940,
  basis: "measured",
}

function job(extra: Record<string, unknown>) {
  return normalizeJob({ id: "j1", wake_word: "oye cabra", language: "es", status: "preparing", config: {}, ...extra })
}

describe("fases", () => {
  it("agrupa las 8 etapas en 4 fases sin perder ninguna", () => {
    expect(PHASES.map((p) => p.label)).toEqual(["Voces sintéticas", "Tus muestras y preparación", "Entrenamiento", "Comprobación y publicación"])
    expect(PHASES.flatMap((p) => p.stages)).toEqual(STAGES.map((s) => s.id))
  })

  it("marca hechas, en curso y pendientes con tiempos y detalle", () => {
    const j = job({
      phase: "clones",
      progress: { stage: "clones", done: 1050, total: 2620, stage_current: "clones", stage_started_at: S - 600 },
      report: { stage_seconds: { assets: 30, generating: 300 } },
    })
    const rows = phaseRows(j, NOW)
    expect(rows.map((r) => r.state)).toEqual(["running", "pending", "pending", "pending"])
    expect(rows[0].detail).toBe("Clonando locutores reales: 1.050 de 2.620")
    expect(rows[0].seconds).toBe(930)
  })

  it("durante el entrenamiento las de antes están hechas con su duración", () => {
    const j = job({
      status: "training",
      phase: "training",
      progress: { stage: "training", step: 12000, total_steps: 25000, stage_current: "training", stage_started_at: S - 60 },
      report: { stage_seconds: { assets: 30, generating: 300, clones: 3000, filtering: 400, features: 900 } },
    })
    const rows = phaseRows(j, NOW)
    expect(rows.map((r) => r.state)).toEqual(["done", "done", "running", "pending"])
    expect(rows[0].seconds).toBe(3730)
    expect(rows[2].detail).toBe("Paso 12.000 de 25.000")
  })

  it("no retrocede cuando la ejecución de entrenar repasa los recursos", () => {
    const j = job({
      status: "training",
      phase: "assets",
      progress: { stage_current: "assets", stage_started_at: S - 5 },
      report: { stage_seconds: { assets: 30, generating: 300, filtering: 400 } },
    })
    expect(currentStage(j, NOW).index).toBe(4)
    expect(phaseRows(j, NOW).map((r) => r.state)).toEqual(["done", "running", "pending", "pending"])
  })

  it("esperando GPU y fallida", () => {
    const waiting = job({ phase: "clones", progress: { stage_current: "clones", stage_started_at: S - 10, waiting: { reason: "tráfico", since: S - 120 } } })
    expect(phaseRows(waiting, NOW)[0].state).toBe("waiting")
    const failed = job({ status: "failed", phase: "training", report: { stage_seconds: { assets: 1, features: 2 } } })
    expect(phaseRows(failed, NOW).map((r) => r.state)).toEqual(["done", "done", "failed", "pending"])
    const cancelled = job({ status: "cancelled", phase: null, report: { stage_seconds: { assets: 1 } } })
    expect(phaseRows(cancelled, NOW)[0].state).toBe("cancelled")
  })

  it("no usa done/total de otra etapa", () => {
    expect(stageDetail("filtering", { stage: "clones", done: 5, total: 10 }, false)).toBe("Filtrando lo que no se entiende")
    expect(stageDetail("generating", { stage: "generating", source: "libritts", done: 200, total: 3000 }, true)).toBe(
      "Generando con voces LibriTTS (inglés adaptado): 200 de 3.000",
    )
  })

  it("formatea miles con punto", () => {
    expect(fmtInt(1050)).toBe("1.050")
    expect(fmtInt(25000)).toBe("25.000")
    expect(fmtInt(999)).toBe("999")
  })
})

describe("tiempo restante", () => {
  it("entrenamiento por ritmo medido más las etapas que faltan", () => {
    const j = job({
      status: "training",
      phase: "training",
      progress: { stage: "training", step: 10000, total_steps: 25000, stage_current: "training", stage_started_at: S - 1000 },
    })
    const eta = remainingTime(j, ESTIMATE, NOW)!
    expect(eta.basis).toBe("rate")
    expect(eta.current).toBe(1500)
    expect(eta.future).toBe(180)
    expect(eta.total).toBe(1680)
    expect(eta.finishAt).toBe(NOW + 1680_000)
  })

  it("sin ritmo: estimación de la etapa menos lo transcurrido, con mínimo", () => {
    const j = job({ phase: "clones", progress: { stage_current: "clones", stage_started_at: S - 600 } })
    const eta = remainingTime(j, ESTIMATE, NOW)!
    expect(eta.basis).toBe("estimate")
    expect(eta.current).toBe(3000)
    expect(eta.approx).toBe(true)
    const late = job({ phase: "clones", progress: { stage_current: "clones", stage_started_at: S - 99999 } })
    expect(remainingTime(late, ESTIMATE, NOW)!.current).toBe(60)
  })

  it("subtareas: ritmo entre dos lecturas, nunca menos que la estimación", () => {
    const p = { stage: "clones", done: 200, total: 2000, stage_current: "clones", stage_started_at: S - 100 }
    const j = job({ phase: "clones", progress: p })
    const sample = { key: progressKey(p)!, done: 100, at: NOW - 100_000 }
    // 1 s por clip × 1800 = 1800 s < estimación (3600-100): manda la estimación.
    expect(remainingTime(j, ESTIMATE, NOW, sample)!.current).toBe(3500)
    const slow = { ...sample, done: 190 }
    // 10 s por clip × 1800 = 18000 s.
    expect(remainingTime(j, ESTIMATE, NOW, slow)!.current).toBe(18000)
    // Lectura de otra subtarea: no vale.
    expect(remainingTime(j, ESTIMATE, NOW, { ...slow, key: "x" })!.current).toBe(3500)
  })

  it("con la subtarea de la etapa: fracción exacta y tiempo por ritmo", () => {
    // 2 de 3, a mitad: (1 + 0,5) / 3 = 0,5 de la etapa en 600 s → quedan 600 s.
    const p = { stage: "clones", done: 60, total: 120, task: 2, tasks: 3, task_label: "Clones de prueba", stage_current: "clones", stage_started_at: S - 600 }
    expect(stageFraction(p)).toBe(0.5)
    expect(stageProgressPct(p)).toBe(50)
    const j = job({ phase: "clones", progress: p })
    const eta = remainingTime(j, ESTIMATE, NOW)!
    expect(eta.basis).toBe("rate")
    // 400 s por subtarea: 200 de esta + 400 de la que falta.
    expect(eta.current).toBe(600)
    // Ritmo medido de la subtarea en curso: 1 s por clip × 60 = 60 s + 400.
    const sample = { key: progressKey(p)!, done: 40, at: NOW - 20_000 }
    expect(remainingTime(j, ESTIMATE, NOW, sample)!.current).toBe(460)
    expect(stageDetail("clones", p, true)).toBe("Clonando locutores reales (2 de 3: clones de prueba): 60 de 120")
    expect(stageDetail("generating", { stage: "generating", source: "libritts", task: 2, tasks: 4, task_label: "LibriTTS" }, true)).toBe(
      "Generando con voces LibriTTS (inglés adaptado) (2 de 4: LibriTTS)",
    )
  })

  it("subtarea sin done/total o recién empezada: cuenta lo hecho y, si es muy poco, la estimación", () => {
    expect(stageFraction({ stage: "features", task: 3, tasks: 4, done: 0, total: null })).toBe(0.5)
    // Fuera de las etapas con subtareas o con datos raros: nada
    expect(stageFraction({ stage: "training", task: 1, tasks: 2 })).toBeNull()
    expect(stageFraction({ stage: "clones", task: 4, tasks: 3 })).toBeNull()
    expect(stageFraction({ stage: "clones", done: 5, total: 10 })).toBeNull()
    const j = job({ phase: "clones", progress: { stage: "clones", done: 0, total: null, task: 1, tasks: 3, stage_current: "clones", stage_started_at: S - 600 } })
    const eta = remainingTime(j, ESTIMATE, NOW)!
    expect(eta.basis).toBe("estimate")
    expect(eta.current).toBe(3000)
  })

  it("la clave de la subtarea cambia con task", () => {
    const a = progressKey({ stage: "clones", done: 1, total: 10, task: 1 })
    expect(a).not.toBe(progressKey({ stage: "clones", done: 1, total: 10, task: 2 }))
  })

  it("esperando GPU no da cuenta atrás", () => {
    const j = job({ phase: "clones", progress: { stage_current: "clones", stage_started_at: S - 10, waiting: { reason: "x", since: S - 300 } } })
    const eta = remainingTime(j, ESTIMATE, NOW)!
    expect(eta.total).toBeNull()
    expect(eta.finishAt).toBeNull()
    expect(etaText(eta, NOW)).toBe(`Esperando hueco en la GPU (hay tráfico de usuarios) desde las ${clockTime((S - 300) * 1000, NOW)}`)
  })

  it("en cola: duración total sin hora de fin; terminado: nada", () => {
    const eta = remainingTime(job({ status: "queued" }), ESTIMATE, NOW)!
    expect(eta.total).toBe(11940)
    expect(etaText(eta, NOW)).toBe("Tardará ≈ 3 h 19 min cuando empiece")
    expect(remainingTime(job({ status: "completed" }), ESTIMATE, NOW)).toBeNull()
  })

  it("sin estimación y sin ritmo: no se sabe", () => {
    const j = job({ phase: "clones", progress: { stage_current: "clones", stage_started_at: S - 10 } })
    expect(remainingTime(j, null, NOW)!.total).toBeNull()
    expect(etaText(remainingTime(j, null, NOW), NOW)).toBeNull()
  })

  it("hora de fin legible", () => {
    expect(clockTime(new Date(2026, 11, 7, 15, 40).getTime(), NOW)).toBe("15:40")
    expect(clockTime(new Date(2026, 11, 8, 2, 5).getTime(), NOW)).toBe("mañana 02:05")
    expect(etaText({ waiting: null, current: 10, future: 0, total: 4800, finishAt: new Date(2026, 11, 7, 13, 20).getTime(), approx: true, basis: "estimate" }, NOW)).toBe(
      "Quedan ≈ 1 h 20 min · acabará hacia las 13:20",
    )
  })
})

describe("resumen del resultado", () => {
  it("frases con lo que hay en el informe", () => {
    const j = job({
      status: "completed",
      report: {
        probability_cutoff: 0.95,
        expected_faph: 0.5,
        expected_frr: 0.22,
        roc: [],
        by_source: {
          synthetic_unseen: { recall: 0.4, count: 400 },
          clones_unseen: { recall: 0.941, count: 400 },
          user_recordings: { recall: 0.9, count: 30 },
          near_misses: { false_accept: 0.015, count: 400 },
        },
      },
    })
    expect(resultSummary(j.report)).toEqual([
      "Se activa con 94 de cada 100 personas que no ha oído nunca (clones de locutores reales).",
      "Con vuestras grabaciones reservadas para la prueba acierta 90 de cada 100 (30 tomas).",
      "Con conversación normal se dispara por error ≈1 vez cada 2 h.",
      "Con ruido de fondo fuerte y eco no responde 22 de cada 100 veces que se dice la palabra.",
      "Frases parecidas («casi palabras»): se cuelan 2 de cada 100.",
    ])
  })

  it("no inventa lo que falta", () => {
    expect(resultSummary(null)).toEqual([])
    const j = job({ status: "completed", report: { expected_faph: 3, by_source: { synthetic_unseen: { recall: 0.5 } } } })
    expect(resultSummary(j.report)).toEqual([
      "Se activa con 50 de cada 100 voces sintéticas que no ha oído nunca.",
      "Con conversación normal se dispara por error ≈3 veces por hora.",
    ])
  })

  it("falsas activaciones en palabras", () => {
    expect(faphPhrase(0)).toContain("ni una vez")
    expect(faphPhrase(0.01)).toBe("se dispara por error menos de una vez al día")
    expect(faphPhrase(1)).toBe("se dispara por error ≈1 vez por hora")
  })
})

describe("mejorar con tu voz", () => {
  const set = (id: string, kind: string, phrase: string | null, sampleCount: number, language = "es") => ({ id, kind, phrase, sampleCount, language })

  it("normaliza la frase", () => {
    expect(normalizePhrase("  ¡Oye, Cábra! ")).toBe("oye cabra")
  })

  it("encuentra el conjunto de la palabra: el usado por el trabajo primero, luego el más grande", () => {
    const sets = [set("a", "positive", "Oye Cabra", 10), set("b", "positive", "oye cabra", 40), set("c", "positive", "oye cabra", 99, "en"), set("d", "ambient", null, 5)]
    expect(matchPositiveSet(sets, job({}))?.id).toBe("b")
    expect(matchPositiveSet(sets, job({ config: { sources: { user_sets: ["a"] } } }))?.id).toBe("a")
    expect(matchPositiveSet(sets, job({ wake_word: "hola casa" }))).toBeNull()
    expect(matchAmbientSet(sets, job({}))?.id).toBe("d")
  })

  it("cuenta las tomas nuevas", () => {
    const s = set("a", "positive", "oye cabra", 50)
    expect(newTakes(s, [s], job({}))).toBe(50)
    const used = job({ config: { sources: { user_sets: ["a"] } }, report: { user_samples: { train: 28, holdout: 12 } } })
    expect(newTakes(s, [s], used)).toBe(10)
    expect(newTakes(s, [s], job({ config: { sources: { user_sets: ["a"] } } }))).toBeNull()
  })

  it("payload de iterar: conserva los conjuntos y reutiliza las muestras", () => {
    const j = job({ config: { sources: { user_sets: ["x"], piper: { enabled: true, count: 3000 } }, negatives: { ambient_sets: [] } } })
    const payload = iteratePayload(j, "a", "amb")
    expect(payload).toEqual({ config: { reuse_samples_from: "j1", sources: { user_sets: ["x", "a"] }, negatives: { ambient_sets: ["amb"] } } })
    expect(iteratePayload(j, "x").config.sources?.user_sets).toEqual(["x"])
    const merged = iteratedConfig(j, payload)
    expect(merged.sources.user_sets).toEqual(["x", "a"])
    expect(merged.sources.piper.count).toBe(3000)
    expect(merged.reuse_samples_from).toBe("j1")
  })
})

describe("recorte de una prueba para añadirla como toma", async () => {
  const { clampWindow, encodeWav, energyCenter, probabilityPeak } = await import("@/pages/training/wakeword/takeClip")

  it("ventana de 2,5 s que acaba poco después del pico, dentro de la grabación", () => {
    expect(clampWindow(5, 10)).toEqual([3, 5.5])
    expect(clampWindow(0.5, 10)).toEqual([0, 2.5])
    expect(clampWindow(9.9, 10)).toEqual([7.5, 10])
    expect(clampWindow(1, 2)).toEqual([0, 2])
  })

  it("pico solo si el modelo reaccionó algo", () => {
    expect(probabilityPeak({ probabilities: [[1, 0.2], [2, 0.6], [3, 0.1]] })).toBe(2)
    expect(probabilityPeak({ probabilities: [[1, 0.02], [2, 0.05]] })).toBeNull()
  })

  it("tramo con más voz y WAV válido", () => {
    const rate = 1000
    const samples = new Float32Array(10 * rate)
    for (let i = 6 * rate; i < 7 * rate; i++) samples[i] = 0.5
    expect(Math.abs(energyCenter(samples, rate) - 6.5)).toBeLessThan(1)
    const wav = new DataView(encodeWav(new Float32Array([0, 1, -1]), 16000))
    expect(String.fromCharCode(wav.getUint8(0), wav.getUint8(1), wav.getUint8(2), wav.getUint8(3))).toBe("RIFF")
    expect(wav.getUint32(24, true)).toBe(16000)
    expect(wav.getUint32(40, true)).toBe(6)
    expect(wav.getInt16(46, true)).toBe(32767)
  })
})

describe("hora con preposición", () => {
  it("pone el día delante: «mañana hacia las 03:58», no «hacia las mañana 03:58»", async () => {
    const { atClock } = await import("@/pages/training/wakeword/wakewordLogic")
    const now = new Date(2026, 11, 7, 23, 56).getTime()
    expect(atClock("hacia", new Date(2026, 11, 8, 3, 58).getTime(), now)).toBe("mañana hacia las 03:58")
    expect(atClock("hacia", new Date(2026, 11, 7, 23, 59).getTime(), now)).toBe("hacia las 23:59")
    expect(atClock("desde", new Date(2026, 11, 6, 22, 10).getTime(), now)).toBe("ayer desde las 22:10")
    expect(atClock("hacia", new Date(2026, 11, 9, 10, 0).getTime(), now)).toBe("el mié 9 dic hacia las 10:00")
  })
})

describe("nombre del trabajo en la lista", () => {
  it("no repite la palabra cuando el nombre es el mismo", async () => {
    const { shownName } = await import("@/pages/training/wakeword/WakewordTab")
    expect(shownName({ name: "Oye Pepe", wakeWord: "Oye Pepe" })).toBe("")
    expect(shownName({ name: "oye pepe ", wakeWord: "Oye Pepe" })).toBe("")
    expect(shownName({ name: "Verificación 0.186", wakeWord: "Oye Glados" })).toBe("Verificación 0.186")
    expect(shownName({ name: null, wakeWord: "Oye Glados" })).toBe("")
  })
})
