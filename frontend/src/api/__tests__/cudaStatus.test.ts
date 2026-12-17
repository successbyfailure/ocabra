import { describe, expect, it } from "vitest"
import { toCudaStatus } from "@/api/gpus"

describe("toCudaStatus", () => {
  it("lleva el aviso cuando las GPU se ven pero CUDA falla", () => {
    const s = toCudaStatus({ ok: false, devices: 0, error: "cuInit failed with CUDA error 100", driver_cuda: "13.2", gpus_seen: 1, message: "La GPU se ve pero CUDA no funciona" })
    expect(s).toEqual({ ok: false, error: "cuInit failed with CUDA error 100", driverCuda: "13.2", gpusSeen: 1, message: "La GPU se ve pero CUDA no funciona" })
  })

  it("sin driver no hay aviso", () => {
    expect(toCudaStatus({ ok: null, devices: 0, error: "libcuda.so.1 not found", gpus_seen: 0, message: null }).message).toBeNull()
  })
})
