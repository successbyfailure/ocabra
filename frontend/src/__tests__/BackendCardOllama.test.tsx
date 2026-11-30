// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { BackendCard } from "@/components/backends/BackendCard"
import type { BackendModuleState } from "@/types"

const ollama: BackendModuleState = {
  backendType: "ollama",
  displayName: "Ollama",
  description: "",
  tags: [],
  installStatus: "not_installed",
  installedVersion: null,
  installedAt: null,
  installSource: "built-in",
  estimatedSizeMb: 0,
  actualSizeMb: null,
  modelsLoaded: 0,
  hasUpdate: false,
  installProgress: null,
  installDetail: null,
  error: null,
  alwaysAvailable: false,
  ociRef: null,
  ociDigest: null,
  packages: {},
  declaredPackages: [],
  gitRef: null,
}

describe("BackendCard · Ollama opcional", () => {
  it("offers a single Install that just starts the container", () => {
    const onInstall = vi.fn()
    render(
      <BackendCard
        backend={ollama}
        onInstall={onInstall}
        onCancelInstall={vi.fn()}
        onUninstall={vi.fn()}
        onViewLogs={vi.fn()}
      />,
    )
    expect(screen.queryByText(/Precompilado/)).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: /Instalar/ }))
    expect(onInstall).toHaveBeenCalledWith("ollama", "auto")
  })
})
