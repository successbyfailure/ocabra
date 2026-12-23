import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router"

vi.mock("@/api/client", () => ({
  api: {
    groups: { list: vi.fn(), listModels: vi.fn(), addModel: vi.fn() },
    downloads: { list: vi.fn(), cancel: vi.fn(), streamProgress: vi.fn() },
  },
}))
vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { api } from "@/api/client"
import { DownloadQueue } from "@/components/downloads/DownloadQueue"
import { ModelAccessNotice, groupsThatSee } from "@/components/models/ModelAccessNotice"
import { useAuthStore } from "@/stores/authStore"
import type { DownloadJob, Group, UserRole } from "@/types"

const groups = api.groups as unknown as {
  list: ReturnType<typeof vi.fn>
  listModels: ReturnType<typeof vi.fn>
  addModel: ReturnType<typeof vi.fn>
}

function group(id: string, name: string, extra: Partial<Group> = {}): Group {
  return {
    id,
    name,
    description: "",
    isDefault: false,
    grantsAllModels: false,
    memberCount: 0,
    modelCount: 0,
    createdAt: "2026-12-23T00:00:00Z",
    ...extra,
  }
}

function loginAs(role: UserRole) {
  useAuthStore.setState({
    user: { id: "u", username: "u", email: null, role, createdAt: "2026-12-23T00:00:00Z" },
  })
}

function renderNotice(modelKey = "gemma4:e4b", aliases: string[] = []) {
  return render(
    <MemoryRouter>
      <ModelAccessNotice modelKey={modelKey} aliases={aliases} />
    </MemoryRouter>,
  )
}

beforeEach(() => {
  vi.clearAllMocks()
  groups.addModel.mockResolvedValue(undefined)
})

afterEach(() => {
  useAuthStore.setState({ user: null })
})

describe("groupsThatSee", () => {
  const gs = [
    group("d", "default", { isDefault: true }),
    group("t", "team"),
    group("all", "todo", { grantsAllModels: true }),
  ]

  it("counts grants-all groups and groups holding any of the model's names", () => {
    const membership = { d: new Set(["otro"]), t: new Set(["llama_cpp/gemma4:e4b"]) }
    expect(groupsThatSee(gs, membership, ["gemma4:e4b", "llama_cpp/gemma4:e4b"]).map((g) => g.id)).toEqual([
      "t",
      "all",
    ])
  })

  it("is empty when no group sees the model", () => {
    expect(groupsThatSee(gs.slice(0, 2), { d: new Set(["otro"]) }, ["gemma4:e4b"])).toEqual([])
  })
})

describe("ModelAccessNotice", () => {
  it("tells an admin only admins see a new model and adds it to the default group on one click", async () => {
    loginAs("system_admin")
    groups.list.mockResolvedValue([group("t", "team"), group("d", "default", { isDefault: true })])
    groups.listModels.mockResolvedValue([])
    renderNotice()

    expect(await screen.findByText("Solo lo ven los administradores")).toBeTruthy()
    // Nothing is granted until the admin clicks.
    expect(groups.addModel).not.toHaveBeenCalled()
    const button = screen.getByRole("button", { name: "Añadir al grupo default" })
    fireEvent.click(button)

    await waitFor(() => expect(groups.addModel).toHaveBeenCalledWith("d", "gemma4:e4b"))
    expect(await screen.findByText("Quién puede usarlo")).toBeTruthy()
    expect(screen.getByText("default").tagName).toBe("STRONG")
  })

  it("lets the admin pick another group", async () => {
    loginAs("system_admin")
    groups.list.mockResolvedValue([group("d", "default", { isDefault: true }), group("t", "team")])
    groups.listModels.mockResolvedValue([])
    renderNotice()

    fireEvent.change(await screen.findByRole("combobox", { name: "Grupo" }), { target: { value: "t" } })
    fireEvent.click(screen.getByRole("button", { name: "Añadir al grupo team" }))
    await waitFor(() => expect(groups.addModel).toHaveBeenCalledWith("t", "gemma4:e4b"))
  })

  it("names the groups that already see it, with no button", async () => {
    loginAs("system_admin")
    groups.list.mockResolvedValue([
      group("d", "default", { isDefault: true }),
      group("all", "todo", { grantsAllModels: true }),
    ])
    groups.listModels.mockResolvedValue([])
    renderNotice()

    expect(await screen.findByText("Quién puede usarlo")).toBeTruthy()
    expect(screen.getByText("todo")).toBeTruthy()
    expect(screen.queryByRole("button")).toBeNull()
  })

  // Without reading every group the notice cannot claim who sees the model:
  // its key may already be granted (another deployment, a reinstall).
  function expectUnverified() {
    expect(screen.getByText("Puede que las claves de usuario no lo vean")).toBeTruthy()
    expect(screen.queryByText("Solo lo ven los administradores")).toBeNull()
    expect(screen.queryByRole("button")).toBeNull()
  }

  it("does not claim who sees it to whoever cannot manage groups, and has no button", () => {
    loginAs("model_manager")
    renderNotice()

    expectUnverified()
    expect(screen.getByText(/Un\s+administrador puede comprobarlo en Grupos/)).toBeTruthy()
    expect(groups.list).not.toHaveBeenCalled()
  })

  it("does not claim who sees it when the group list cannot be read", async () => {
    loginAs("system_admin")
    groups.list.mockRejectedValue(new Error("403"))
    renderNotice()

    expect(await screen.findByText("Puede que las claves de usuario no lo vean")).toBeTruthy()
    expectUnverified()
  })

  it("treats a group whose models cannot be read as unknown, not as lacking the model", async () => {
    loginAs("system_admin")
    groups.list.mockResolvedValue([group("d", "default", { isDefault: true }), group("t", "team")])
    groups.listModels.mockImplementation(async (id: string) => {
      if (id === "t") throw new Error("500")
      return []
    })
    renderNotice()

    expect(await screen.findByText("Puede que las claves de usuario no lo vean")).toBeTruthy()
    expectUnverified()
  })

  it("still names a group that sees it when another group cannot be read", async () => {
    loginAs("system_admin")
    groups.list.mockResolvedValue([group("d", "default", { isDefault: true }), group("t", "team")])
    groups.listModels.mockImplementation(async (id: string) => {
      if (id === "t") throw new Error("500")
      return ["gemma4:e4b"]
    })
    renderNotice()

    expect(await screen.findByText("Quién puede usarlo")).toBeTruthy()
    expect(screen.getByText("default").tagName).toBe("STRONG")
  })
})

describe("DownloadQueue access notice", () => {
  function job(jobId: string, status: DownloadJob["status"], kind: DownloadJob["kind"]): DownloadJob {
    return {
      jobId,
      source: "huggingface",
      modelRef: `org/${jobId}`,
      artifact: null,
      registerConfig: { modelKey: `${jobId}:q4` },
      status,
      progressPct: status === "completed" ? 100 : 10,
      speedMbS: null,
      etaSeconds: null,
      error: null,
      startedAt: new Date().toISOString(),
      completedAt: status === "completed" ? new Date().toISOString() : null,
      kind,
    }
  }

  it("shows who can use the model only under finished installs", async () => {
    loginAs("model_manager")
    const downloads = api.downloads as unknown as { streamProgress: ReturnType<typeof vi.fn> }
    downloads.streamProgress.mockReturnValue({ close: vi.fn() })
    render(
      <MemoryRouter>
        <DownloadQueue
          jobs={[job("nuevo", "completed", "install"), job("bajando", "downloading", "install"), job("repull", "completed", "update")]}
        />
      </MemoryRouter>,
    )
    fireEvent.click(screen.getByRole("button", { name: /Cola de descargas/ }))
    expect(screen.getAllByTestId("model-access-notice")).toHaveLength(1)
  })
})
