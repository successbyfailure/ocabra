import { describe, expect, it } from "vitest"
import {
  EMPTY_FILTERS,
  applyFilters,
  fromHF,
  fromOllama,
  hfKind,
  kindMatches,
  parseParamSize,
  sizeMatches,
} from "@/lib/modelSearch"
import type { HFModelCard, OllamaModelCard } from "@/types"

const GPU24 = [{ index: 0, name: "RTX 3090", totalVramMb: 24576 }]

const hf = (over: Partial<HFModelCard>): HFModelCard => ({
  repoId: "org/model",
  modelName: "model",
  task: "text-generation",
  downloads: 1,
  likes: 0,
  sizeGb: null,
  tags: [],
  gated: false,
  suggestedBackend: "llama_cpp",
  ...over,
})

const ollama = (over: Partial<OllamaModelCard>): OllamaModelCard => ({
  name: "m",
  description: "",
  tags: [],
  sizeGb: null,
  pulls: 0,
  ...over,
})

describe("modelSearch", () => {
  it("parses Ollama parameter sizes", () => {
    expect(parseParamSize("8b")).toBe(8)
    expect(parseParamSize("270m")).toBeCloseTo(0.27)
    expect(parseParamSize("e4b")).toBe(4)
    expect(parseParamSize("8x7b")).toBe(56)
    expect(parseParamSize("latest")).toBeNull()
  })

  it("unknown size never counts as small", () => {
    expect(sizeMatches(null, "tiny")).toBe(false)
    expect(sizeMatches(null, "")).toBe(true)
    expect(sizeMatches(30.5, "medium")).toBe(true)
  })

  it("classifies HF repos by task, name and format", () => {
    expect(hfKind(hf({ task: "sentence-similarity" }))).toBe("embedding")
    expect(hfKind(hf({ repoId: "BAAI/bge-reranker-v2-m3", task: "text-classification" }))).toBe("rerank")
    expect(hfKind(hf({ task: null, formats: ["gguf"] }))).toBe("llm")
    expect(kindMatches("vision", "llm")).toBe(true)
    expect(kindMatches("llm", "vision")).toBe(false)
  })

  it("judges fit and filters by it, format, backend and gated", () => {
    const small = fromHF(hf({ repoId: "a/small", sizeGb: 5, formats: ["gguf"] }), GPU24)
    const huge = fromHF(hf({ repoId: "a/huge", sizeGb: 140, formats: ["safetensors"], gated: true }), GPU24)
    expect(small.fit).toBe("gpu")
    expect(huge.fit).toBe("ram") // RAM unknown: may run with RAM
    expect(applyFilters([small, huge], { ...EMPTY_FILTERS, fit: "gpu" })).toEqual([small])
    expect(applyFilters([small, huge], { ...EMPTY_FILTERS, format: "safetensors" })).toEqual([huge])
    expect(applyFilters([small, huge], { ...EMPTY_FILTERS, hideGated: true })).toEqual([small])
  })

  it("an Ollama family fits by its largest size that runs on GPU", () => {
    const r = fromOllama(
      ollama({ name: "qwen3", sizes: ["0.6b", "8b", "30b", "235b"], capabilities: ["tools"] }),
      GPU24,
    )
    expect(r.fit).toBe("gpu")
    expect(r.largestOnGpu).toBe("30b")
    expect(r.paramsB).toEqual([0.6, 8, 30, 235])
    expect(applyFilters([r], { ...EMPTY_FILTERS, size: "large" })).toEqual([r])
    expect(applyFilters([r], { ...EMPTY_FILTERS, kind: "embedding" })).toEqual([])
  })
})
