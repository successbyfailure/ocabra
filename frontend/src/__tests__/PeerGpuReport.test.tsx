// @vitest-environment jsdom
import { describe, expect, it } from "vitest"
import { render, screen } from "@testing-library/react"
import { GpuReportSection, type GpuReport } from "@/components/federation/PeerDiagnostics"

const report: GpuReport = {
  vendor: "amd",
  amdCards: [{ index: 0, name: "AMD Radeon RX 6650 XT", pciSlot: "0000:03:00.0", gfxTarget: "gfx1032", vramTotalMb: 8176 }],
  host: {
    kernel: "6.8.0",
    uid: 1000,
    groups: [1000],
    renderNodes: [{ path: "/dev/dri/renderD128", gid: 992, accessible: false }],
    kfd: false,
    composeFile: "docker-compose.yml:docker-compose.cpu.yml:docker-compose.amd.yml",
  },
  llamaBuilds: [
    {
      backend: "llamacpp_mks",
      installed: true,
      version: "7ccc9a612f",
      installSource: "oci",
      ociRef: "ghcr.io/successbyfailure/ocabra-backends:llamacpp_mks-vulkan",
      gpuRuntime: "vulkan",
      mesa: "25.0.7-2~bpo12+1",
      listDevices: { ok: true, devices: [], output: "ggml_vulkan: No devices found." },
    },
    {
      backend: "llama_cpp",
      installed: true,
      version: "e339c7d31d",
      installSource: "oci",
      ociRef: null,
      gpuRuntime: "vulkan",
      mesa: null,
      listDevices: { ok: true, devices: [{ name: "Vulkan0", description: "AMD Radeon RX 6650 XT (RADV NAVI23)" }], output: "" },
    },
  ],
  problems: ["La api ve /dev/dri pero no puede abrirlo"],
}

describe("GpuReportSection", () => {
  it("shows the problems, the permissions and what each build sees", () => {
    render(<GpuReportSection report={report} />)
    expect(screen.getByText(/no puede abrirlo/)).toBeTruthy()
    expect(screen.getByText(/sin permiso/)).toBeTruthy()
    expect(screen.getByText(/gfx1032/)).toBeTruthy()
    expect(screen.getByText("no ve GPUs")).toBeTruthy()
    expect(screen.getByText(/Vulkan0: AMD Radeon RX 6650 XT/)).toBeTruthy()
    expect(screen.getByText(/Mesa 25.0.7/)).toBeTruthy()
  })
})

describe("GpuReportSection with ROCm", () => {
  it("shows /dev/kfd, the gfx override and the ROCm build", () => {
    render(
      <GpuReportSection
        report={{
          ...report,
          amdCards: [{ ...report.amdCards[0], hsaOverride: "10.3.0" }],
          host: { ...report.host, kfd: true, kfdAccessible: true },
          llamaBuilds: [
            {
              ...report.llamaBuilds[1],
              gpuRuntime: "rocm",
              mesa: null,
              rocm: "7.2.4",
              hipTargets: "gfx1030;gfx1100",
              listDevices: { ok: true, devices: [{ name: "ROCm0", description: "AMD Radeon RX 6650 XT" }], output: "" },
            },
          ],
          problems: [],
        }}
      />,
    )
    expect(screen.getByText(/\/dev\/kfd: sí/)).toBeTruthy()
    expect(screen.getByText(/ROCm como 10.3.0/)).toBeTruthy()
    expect(screen.getByText(/ROCm 7.2.4/)).toBeTruthy()
    expect(screen.getByText(/ROCm0: AMD Radeon/)).toBeTruthy()
  })
})
