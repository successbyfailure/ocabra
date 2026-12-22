import { describe, expect, it } from "vitest"
import { getProbePreconfigurationNotice, getRecipeProbeDifferenceNotice, hfVariantOptionText } from "@/pages/GetModels"
import type { HFModelVariant } from "@/types"

describe("getProbePreconfigurationNotice", () => {
  it("returns a notice when probe recommendation exists", () => {
    const variant: HFModelVariant = {
      variantId: "standard",
      label: "standard",
      artifact: null,
      sizeGb: 4,
      format: "safetensors",
      quantization: null,
      backendType: "vllm",
      isDefault: true,
      installable: true,
      compatibility: "warning",
      compatibilityReason: null,
      vllmSupport: {
        classification: "transformers_backend",
        label: "transformers backend",
        modelImpl: "transformers",
        runner: "generate",
        taskMode: "generate",
        requiredOverrides: [],
        recipeId: "qwen3",
        recipeNotes: [],
        recipeModelImpl: "vllm",
        recipeRunner: "generate",
        suggestedConfig: {},
        suggestedTuning: {},
        runtimeProbe: {
          status: "supported_transformers_backend",
          reason: null,
          recommendedModelImpl: "transformers",
          recommendedRunner: "generate",
          tokenizerLoad: true,
          configLoad: true,
          observedAt: "2026-03-14T12:00:00Z",
        },
      },
    }

    expect(getProbePreconfigurationNotice(variant)).toContain("preconfiguracion automatica")
    expect(getProbePreconfigurationNotice(variant)).toContain("model_impl=transformers")
    expect(getProbePreconfigurationNotice(variant)).toContain("runner=generate")
  })

  it("returns null when probe has no recommendation", () => {
    const variant: HFModelVariant = {
      variantId: "standard",
      label: "standard",
      artifact: null,
      sizeGb: 4,
      format: "safetensors",
      quantization: null,
      backendType: "vllm",
      isDefault: true,
      installable: true,
      compatibility: "compatible",
      compatibilityReason: null,
      vllmSupport: {
        classification: "native_vllm",
        label: "native",
        modelImpl: "vllm",
        runner: "generate",
        taskMode: "generate",
        requiredOverrides: [],
        recipeId: null,
        recipeNotes: [],
        recipeModelImpl: null,
        recipeRunner: null,
        suggestedConfig: {},
        suggestedTuning: {},
        runtimeProbe: {
          status: "supported_native",
          reason: null,
          recommendedModelImpl: null,
          recommendedRunner: null,
          tokenizerLoad: true,
          configLoad: true,
          observedAt: null,
        },
      },
    }

    expect(getProbePreconfigurationNotice(variant)).toBeNull()
  })

  it("returns a difference notice when recipe and probe disagree", () => {
    const variant: HFModelVariant = {
      variantId: "standard",
      label: "standard",
      artifact: null,
      sizeGb: 4,
      format: "safetensors",
      quantization: null,
      backendType: "vllm",
      isDefault: true,
      installable: true,
      compatibility: "warning",
      compatibilityReason: null,
      vllmSupport: {
        classification: "transformers_backend",
        label: "transformers backend",
        modelImpl: "transformers",
        runner: "generate",
        taskMode: "generate",
        requiredOverrides: [],
        recipeId: "qwen3",
        recipeNotes: [],
        recipeModelImpl: "vllm",
        recipeRunner: "generate",
        suggestedConfig: {},
        suggestedTuning: {},
        runtimeProbe: {
          status: "supported_transformers_backend",
          reason: null,
          recommendedModelImpl: "transformers",
          recommendedRunner: "generate",
          tokenizerLoad: true,
          configLoad: true,
          observedAt: "2026-03-14T12:00:00Z",
        },
      },
    }

    expect(getRecipeProbeDifferenceNotice(variant)).toContain("recipe base")
    expect(getRecipeProbeDifferenceNotice(variant)).toContain("recipe model_impl=vllm")
    expect(getRecipeProbeDifferenceNotice(variant)).toContain("final model_impl=transformers")
  })
})

describe("download naming and default backend", () => {
  it("suggests a public name per source", async () => {
    const { suggestModelKey } = await import("@/pages/GetModels")
    expect(suggestModelKey("ollama", "gemma4:e4b")).toBe("gemma4:e4b")
    expect(suggestModelKey("huggingface", "Qwen/Qwen3-8B")).toBe("qwen3-8b")
    const gguf = {
      variantId: "q4",
      label: "Q4_K_M",
      artifact: "Qwen3-8B-Q4_K_M.gguf",
      sizeGb: 5,
      format: "gguf",
      quantization: "Q4_K_M",
      backendType: "llamacpp_mks" as const,
      isDefault: true,
    }
    expect(suggestModelKey("huggingface", "Qwen/Qwen3-8B", gguf)).toBe("qwen3-8b-q4_k_m")
    expect(suggestModelKey("huggingface", "Qwen/Qwen3-8B-GGUF", gguf)).toBe("qwen3-8b-q4_k_m")
  })

  it("prefers llamacpp_mks for GGUF only when installed", async () => {
    const { pickDefaultBackend } = await import("@/pages/GetModels")
    const entry = (backend: "llamacpp_mks" | "llama_cpp" | "vllm", installed: boolean) => ({
      backend,
      status: "compatible" as const,
      installed,
      reason: "",
    })
    expect(pickDefaultBackend([entry("llama_cpp", true), entry("llamacpp_mks", true)], { gguf: true })).toBe(
      "llamacpp_mks",
    )
    expect(
      pickDefaultBackend([entry("llamacpp_mks", false), entry("llama_cpp", true)], {
        gguf: true,
        variantBackend: "llamacpp_mks",
      }),
    ).toBe("llama_cpp")
    expect(pickDefaultBackend([entry("llamacpp_mks", true), entry("vllm", true)], { gguf: false, variantBackend: "vllm" })).toBe(
      "vllm",
    )
  })
})

describe("hfVariantOptionText", () => {
  const base: HFModelVariant = {
    variantId: "a",
    label: "Q8_0",
    artifact: "Qwen4-35B-A3B-Q8_0.gguf",
    sizeGb: 21.7,
    format: "gguf",
    quantization: "Q8_0",
    backendType: "llamacpp_mks",
    isDefault: false,
  }

  it("shows the file name so variants with the same label can be told apart", () => {
    const other = { ...base, variantId: "b", artifact: "other/Qwen4-35B-A3B-alt-Q8_0.gguf" }
    const a = hfVariantOptionText(base)
    const b = hfVariantOptionText(other)
    expect(a).toContain("Qwen4-35B-A3B-Q8_0.gguf")
    expect(b).toContain("Qwen4-35B-A3B-alt-Q8_0.gguf")
    expect(a).toContain("21.7 GB")
    expect(a).not.toBe(b)
    // The quantization is already the label: not repeated.
    expect(a.match(/Q8_0 ·/g)?.length).toBe(1)
  })

  it("leaves variants without a file as they were", () => {
    const standard = { ...base, label: "standard (safetensors/bin)", artifact: null, quantization: null, backendType: "vllm" as const }
    expect(hfVariantOptionText(standard)).toBe("standard (safetensors/bin) · 21.7 GB · vllm")
  })
})
