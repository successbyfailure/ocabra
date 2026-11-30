import { expect, it } from "vitest"
import type { BenchmarkRun } from "@/types"
import { benchmarkPreset, referenceSuite } from "@/pages/Benchmarks"

it("encola las baterías corta y larga de forma independiente", () => {
  const short = benchmarkPreset("criba", 2)
  const full = benchmarkPreset("final", 2)
  expect(short.map(item => item.suite)).toEqual(["rapida", "criba", "criba_mixta", "criba", "criba", "criba", "criba_documentos", "criba_fuentes", "criba_capacidades"])
  expect(full.map(item => item.suite)).toEqual(["full", "core", "llm", "llm", "orquestacion", "documentos", "fuentes", "capacidades"])
  expect(benchmarkPreset("rendimiento", 2)).toEqual([{ app: "ocabra", suite: "velocidad" }])
  for (const items of [short, full]) {
    expect(items.some(item => item.app === "ocabra" && item.suite === "criba")).toBe(false)
    expect(items.find(item => item.app === "bfcl")?.suite_args).toEqual(["--concurrency", "2"])
  }
})


it("identifica las pruebas de referencia aunque cambie la concurrencia", () => {
  const run = { app: "ifeval", suite: "full", suiteArgs: ["--concurrency=12"] } as BenchmarkRun
  expect(referenceSuite(run)).toBe(true)
  expect(referenceSuite({ ...run, suiteArgs: ["--concurrency", "4", "--limit", "12"] })).toBe(false)
  expect(referenceSuite({ ...run, suite: "criba" })).toBe(false)
})
