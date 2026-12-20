import type { BackendBuildFlavor } from "@/types"

/** Backends published in several GPU builds (see backend_installer.prebuilt_flavor). */
export const GPU_FLAVORED_BACKENDS = new Set(["llama_cpp", "llamacpp_mks"])

export const FLAVOR_LABELS: Record<BackendBuildFlavor, string> = {
  auto: "automático",
  vulkan: "Vulkan",
  rocm: "ROCm",
  cuda: "CUDA",
}

/** The explicit choices offered next to «auto», with what each is for. */
export const FLAVOR_CHOICES: { flavor: Exclude<BackendBuildFlavor, "auto">; hint: string }[] = [
  { flavor: "vulkan", hint: "AMD, cualquier Radeon" },
  { flavor: "rocm", hint: "AMD RDNA2+, más rápido, necesita /dev/kfd" },
  { flavor: "cuda", hint: "NVIDIA" },
]
