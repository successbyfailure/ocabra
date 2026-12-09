import { describe, expect, it } from "vitest"
import { normalizeJob, normalizeSampleSet } from "@/api/wakeword"
import { retrainReasons } from "@/pages/training/wakeword/wakewordLogic"
import { basicNearPhrases } from "@/pages/training/wakeword/NearMissPhrases"
import {
  contributionStatus,
  guidedFilename,
  nearMissScript,
  nextScriptItem,
  phraseSlug,
  positiveScript,
  promptFromFilename,
  scriptProgress,
} from "@/pages/training/wakeword/recordingQuality"

describe("guion de grabación", () => {
  const script = positiveScript("Oye Pepe")

  it("bloque A primero, luego B y el F opcional al final", () => {
    expect(nextScriptItem(script, {})?.id).toBe("a_normal")
    expect(nextScriptItem(script, { a_normal: 3 })?.id).toBe("a_pregunta")
    const allRequired = Object.fromEntries(script.filter((s) => !s.optional).map((s) => [s.id, s.target]))
    expect(nextScriptItem(script, allRequired)?.id).toBe("f_susurro")
    expect(nextScriptItem(script, { ...allRequired, f_susurro: 5 })).toBeNull()
    // Saltar va a la siguiente pendiente
    expect(nextScriptItem(script, {}, 1)?.id).toBe("a_pregunta")
  })

  it("progreso por bloque sin pasarse del objetivo", () => {
    const blocks = scriptProgress(script, { a_normal: 5, a_pregunta: 1, b_normal: 2 })
    expect(blocks.map((b) => [b.block, b.done, b.target, b.optional])).toEqual([
      ["A", 4, 10, false],
      ["B", 2, 10, false],
      ["F", 0, 5, true],
    ])
  })

  it("frases parecidas: una línea por frase, sin repetir", () => {
    const near = nearMissScript(["Oye, Pepa.", "oye pepa", "Hoy viene Pepe.", "¿Dónde está el pepino?"])
    expect(near.map((n) => n.id)).toEqual(["d_oye_pepa", "d_hoy_viene_pepe", "d_donde_esta_el_pepino"])
    expect(phraseSlug("Ojo, Pepe")).toBe("ojo_pepe")
    expect(basicNearPhrases("Oye Pepe")).toEqual(["Oye.", "Pepe.", "Oye, pues mira.", "Hoy viene Pepe.", "Le he dicho a Pepe que sí."])
  })

  it("el nombre del fichero lleva la línea del guion", () => {
    expect(promptFromFilename(guidedFilename("a_pregunta", "wav", 123))).toBe("a_pregunta")
    expect(promptFromFilename(guidedFilename("d_oye_pepa", "wav", 9))).toBe("d_oye_pepa")
    expect(promptFromFilename("toma-lejos-123.webm")).toBe("lejos")
    expect(promptFromFilename("toma-raro-123.webm")).toBeNull()
  })
})

describe("estado del guion en la ficha", () => {
  it("por bloque y persona: hecho, a medias, pendiente u opcional", () => {
    const positive = positiveScript("Oye Pepe")
    const near = nearMissScript(["Oye, Pepa", "Pepe"])
    const blocks = contributionStatus(
      {
        Ana: { a_normal: 3, a_pregunta: 2, a_rapido: 2, a_bajo: 2, a_llamar: 1, b_normal: 2 },
        Luis: { a_normal: 1 },
      },
      { Ana: { d_oye_pepa: 1 } },
      positive,
      near,
    )
    const by = Object.fromEntries(blocks.map((b) => [b.block, b]))
    expect(blocks.map((b) => b.block)).toEqual(["A", "B", "D", "F"])
    expect(by.A.state).toBe("done")
    expect(by.A.people).toEqual([
      { speaker: "Ana", done: 10, target: 10 },
      { speaker: "Luis", done: 1, target: 10 },
    ])
    expect(by.B.state).toBe("partial")
    expect(by.D.state).toBe("partial")
    expect(by.D.people[0]).toEqual({ speaker: "Ana", done: 1, target: 2 })
    expect(by.F.state).toBe("optional")
  })
})

it("los conjuntos de frases parecidas no se confunden con tomas de la palabra", () => {
  expect(normalizeSampleSet({ id: "n", kind: "near_miss", phrase: "Oye Glados" }).kind).toBe("near_miss")
  expect(normalizeSampleSet({ id: "a", kind: "ambient" }).kind).toBe("ambient")
  expect(normalizeSampleSet({ id: "p", kind: "positive" }).kind).toBe("positive")
})

describe("aviso de reentrenar", () => {
  const update = { version: 2, text: "Recorta el silencio de vuestras tomas.", needs_user_takes: true }
  const set = (id: string, kind: string, sample_count: number, total_seconds = 0) =>
    normalizeSampleSet({ id, kind, language: "es", phrase: "oye pepe", sample_count, total_seconds })

  it("tomas nuevas, frases parecidas y ruido sin usar, y mejoras del entrenador que le afectan", () => {
    const job = normalizeJob({
      id: "j",
      status: "completed",
      config: { sources: { user_sets: ["p"] }, negatives: { ambient_sets: [] } },
      report: { user_samples: { train: 7, holdout: 3 } },
      trainer_updates: [update],
    })
    const positive = set("p", "positive", 25)
    const near = set("n", "near_miss", 12)
    const ambient = set("a", "ambient", 4, 900)
    const reasons = retrainReasons(job, { positive, near, ambient, all: [positive, near, ambient] })
    expect(reasons.map((r) => r.kind)).toEqual(["takes", "near", "ambient", "trainer"])
    expect(reasons[0].text).toContain("15 tomas")
    expect(reasons[2].text).toContain("15 min")
  })

  it("sin tomas propias, la mejora del recorte no le afecta; sin terminar, nada", () => {
    const job = normalizeJob({ id: "j", status: "completed", config: { sources: { user_sets: [] } }, trainer_updates: [update] })
    expect(retrainReasons(job, { positive: null, near: null, ambient: null, all: [] })).toEqual([])
    const running = normalizeJob({ id: "j", status: "training", trainer_updates: [{ ...update, needs_user_takes: false }] })
    expect(retrainReasons(running, { positive: null, near: null, ambient: null, all: [] })).toEqual([])
  })
})
