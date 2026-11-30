import { expect, it } from "vitest"
import type { BenchmarkAttempt, BenchmarkRun } from "@/types"
import { latestSpeedRows, speedObservations } from "@/pages/benchmarks/speedHistory"

function attempt(id: string, date: string, backend: string, cards: string[], host: string): BenchmarkAttempt {
  return {
    id, model: "model", status: "completed", startedAt: date, finishedAt: date,
    attemptNumber: 1, returnCode: 0, error: null, externalRequests: [],
    environment: {
      model: { backends: [backend] },
      hardware: { nodes: [host], gpus: cards.map((name, index) => ({ index, name })) },
    },
    result: {
      benchmark: "speed", metrics: { decode_tok_s: 42 }, samples: [],
      parallel_batches: [{ concurrency: 1, batch_elapsed_s: 32 }, { concurrency: 4, batch_elapsed_s: 11 }],
    },
  }
}

function run(attempts: BenchmarkAttempt[], app = "ocabra", suite = "velocidad"): BenchmarkRun {
  return { app, suite, id: "run", attempts, result: {} } as BenchmarkRun
}

it("mantiene separadas las medidas por hardware, host y backend", () => {
  const latest = attempt("new", "2026-11-28", "llamacpp_mks", ["RTX 3060", "RTX 3090"], "local")
  const same = attempt("old", "2026-11-27", "llamacpp_mks", ["RTX 3090", "RTX 3060"], "local")
  const backend = attempt("ollama", "2026-11-26", "ollama", ["RTX 3060", "RTX 3090"], "local")
  const remote = attempt("remote", "2026-11-25", "llamacpp_mks", ["RTX 3090"], "peer")
  const rows = speedObservations([run([same, remote, latest, backend])])
  expect(latestSpeedRows(rows).map(row => row.key)).toEqual(["new", "ollama", "remote"])
  expect(rows[0]).toMatchObject({
    hardware: "RTX 3060 + RTX 3090", host: "Hub", generation: 42,
    batches: { 1: { batch_elapsed_s: 32 }, 4: { batch_elapsed_s: 11 } },
  })
})

it("mantiene las tasas históricas y no atribuye al pod las GPUs del hub", () => {
  const remote = attempt("remote", "2026-11-24", "llamacpp_mks", ["RTX 3090"], "local")
  if (remote.environment.hardware) remote.environment.hardware.source = "hub"
  remote.environment.node = { name: "pod" }
  remote.result = { metrics: [{ suite: "suite", speed: { decode_tok_s_p50: 28 } }] }
  expect(speedObservations([run([remote], "corrala", "llm")])[0]).toMatchObject({
    hardware: "Hardware remoto sin verificar", host: "pod",
    generation: 28, batches: {}, suite: "Corrala · histórico",
  })
})

it("separa el rendimiento dedicado de embeddings", () => {
  const embedding = attempt("embedding", "2026-11-29", "llamacpp_mks", ["RTX 3090"], "local")
  embedding.model = "qwen3-embedding:0.6b"
  embedding.result = {
    benchmark: "embeddings_speed",
    metrics: { embedding_tokens_s: 12000, embedding_items_s: 180 },
    samples: [],
    parallel_batches: [{ concurrency: 4, batch_elapsed_s: 0.25, batch_tokens_s: 15000 }],
  }
  embedding.environment.model = {
    backends: ["llamacpp_mks"], snapshot: { loadOverrides: { gpuLayers: 0 } },
  }
  expect(speedObservations([run([embedding], "ocabra", "velocidad_embeddings")])[0]).toMatchObject({
    suite: "Embeddings", generation: 12000, hardware: "CPU",
    batches: { 4: { batch_elapsed_s: 0.25, batch_tokens_s: 15000 } },
  })
})
