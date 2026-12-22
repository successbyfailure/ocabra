import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

vi.mock("@/api/client", () => ({
  api: { downloads: { list: vi.fn(), cancel: vi.fn(), streamProgress: vi.fn() } },
}))

import { DownloadQueue } from "@/components/downloads/DownloadQueue"
import type { DownloadJob } from "@/types"

function job(jobId: string, artifact: string | null, status: DownloadJob["status"]): DownloadJob {
  return {
    jobId,
    source: "huggingface",
    modelRef: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
    artifact,
    status,
    progressPct: 0,
    speedMbS: null,
    etaSeconds: null,
    error: status === "failed" ? "boom" : null,
    startedAt: new Date().toISOString(),
    completedAt: status === "failed" ? new Date().toISOString() : null,
    kind: "install",
  }
}

describe("DownloadQueue", () => {
  it("names each job's file, so two jobs of one repo are not shown alike", () => {
    // Only the repo was shown: a failed Q3_K_XL job looked like any other
    // build of the same repo (tester, 2026-12-21).
    render(
      <DownloadQueue
        jobs={[
          job("a", "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf", "failed"),
          job("b", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", "failed"),
          job("c", null, "failed"),
        ]}
      />,
    )
    fireEvent.click(screen.getByRole("button", { name: /Cola de descargas/ }))
    const names = screen.getAllByTestId("download-artifact").map((el) => el.textContent)
    expect(names).toEqual([
      "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf",
      "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
    ])
  })
})
