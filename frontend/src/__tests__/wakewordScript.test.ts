import { describe, expect, it } from "vitest"
import { basicNearPhrases } from "@/pages/training/wakeword/NearMissPhrases"
import {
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
