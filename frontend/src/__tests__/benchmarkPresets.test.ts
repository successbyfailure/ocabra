import { expect, it } from "vitest"
import { benchmarkPreset } from "@/pages/Benchmarks"

it("encola las baterías corta y larga de forma independiente", () => {
  const short = benchmarkPreset("criba", 2)
  const full = benchmarkPreset("final", 2)
  expect(short.map(item => item.suite)).toEqual(["rapida", "criba", "criba", "criba", "criba", "criba", "criba_documentos", "criba_fuentes"])
  expect(full.map(item => item.suite)).toEqual(["full", "core", "llm", "llm", "orquestacion", "documentos", "fuentes", "velocidad"])
  for (const items of [short, full]) {
    expect(items.some(item => item.app === "ocabra" && item.suite === "criba")).toBe(false)
    expect(items.find(item => item.app === "bfcl")?.suite_args).toEqual(["--concurrency", "2"])
  }
})
