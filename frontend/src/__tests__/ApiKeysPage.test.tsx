// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  listKeys: vi.fn(),
  revokeKey: vi.fn(),
  purgeRevokedKeys: vi.fn(),
  oidcConfig: vi.fn(),
  listAllKeys: vi.fn(),
  listUsers: vi.fn(),
  reassignKeys: vi.fn(),
  toastError: vi.fn(),
  toastSuccess: vi.fn(),
}))

vi.mock("sonner", () => ({
  toast: { success: mocks.toastSuccess, error: mocks.toastError, warning: vi.fn() },
}))

vi.mock("@/api/client", () => ({
  api: {
    auth: {
      listKeys: mocks.listKeys,
      revokeKey: mocks.revokeKey,
      purgeRevokedKeys: mocks.purgeRevokedKeys,
      oidcConfig: mocks.oidcConfig,
      createKey: vi.fn(),
      setKeyScopes: vi.fn(),
    },
    users: {
      listAllKeys: mocks.listAllKeys,
      list: mocks.listUsers,
      reassignKeys: mocks.reassignKeys,
      purgeRevokedKeys: vi.fn(),
    },
  },
}))

import { ApiKeys } from "@/pages/ApiKeys"
import { useAuthStore } from "@/stores/authStore"
import type { AdminApiKey, ApiKey, UserRole } from "@/types"

function key(over: Partial<ApiKey> & { id: string; name: string }): ApiKey {
  return {
    keyPrefix: `sk-ocabra-${over.id}`,
    expiresAt: null,
    lastUsedAt: null,
    isRevoked: false,
    createdAt: "2026-12-01T00:00:00Z",
    ...over,
  }
}

function login(role: UserRole) {
  useAuthStore.setState({
    user: { id: "u1", username: "ana", email: null, role, createdAt: "2026-01-01T00:00:00Z" },
  })
}

function renderPage() {
  return render(
    <MemoryRouter>
      <ApiKeys />
    </MemoryRouter>,
  )
}

describe("página API Keys", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.oidcConfig.mockResolvedValue({ enabled: false })
    mocks.listAllKeys.mockResolvedValue([])
    mocks.listUsers.mockResolvedValue([])
  })

  afterEach(() => {
    useAuthStore.setState({ user: null })
  })

  it("lista las keys propias con su estado y solo deja revocar las activas", async () => {
    login("user")
    mocks.listKeys.mockResolvedValue([
      key({ id: "a", name: "portatil" }),
      key({ id: "b", name: "vieja", isRevoked: true }),
      key({ id: "c", name: "caducada", expiresAt: "2020-01-01T00:00:00Z" }),
    ])
    renderPage()

    const row = (await screen.findByText("portatil")).closest("tr")!
    expect(within(row).getByText("Activa")).toBeTruthy()
    expect(within(row).getByRole("button", { name: "Revocar" })).toBeTruthy()
    const revoked = screen.getByText("vieja").closest("tr")!
    expect(within(revoked).getByText("Revocada")).toBeTruthy()
    expect(within(revoked).queryByRole("button", { name: "Revocar" })).toBeNull()
    expect(within(screen.getByText("caducada").closest("tr")!).getByText("Expirada")).toBeTruthy()
    expect(screen.getByRole("button", { name: "Limpiar revocadas (1)" })).toBeTruthy()
    // Un usuario normal no ve la gestión de las keys de todos.
    expect(screen.queryByText("Todas las API keys (admin)")).toBeNull()
    expect(mocks.listAllKeys).not.toHaveBeenCalled()
  })

  it("sin keys invita a crear una", async () => {
    login("user")
    mocks.listKeys.mockResolvedValue([])
    renderPage()

    expect(await screen.findByText("No tienes API keys. Crea una para empezar.")).toBeTruthy()
    expect(screen.queryByRole("button", { name: /Limpiar revocadas/ })).toBeNull()
  })

  it("si la API falla avisa con el mensaje del servidor", async () => {
    login("user")
    mocks.listKeys.mockRejectedValue(new Error("502 Bad Gateway"))
    renderPage()

    await waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith("502 Bad Gateway"))
  })

  it("revocar una madre avisa de sus hijas y las marca revocadas", async () => {
    login("user")
    mocks.listKeys.mockResolvedValue([
      key({ id: "m", name: "madre" }),
      key({ id: "h", name: "hija-contenedor", parentKeyId: "m" }),
    ])
    mocks.revokeKey.mockResolvedValue(undefined)
    renderPage()

    const row = (await screen.findByText("madre")).closest("tr")!
    fireEvent.click(within(row).getByRole("button", { name: "Revocar" }))
    expect(screen.getByText(/También se revocarán las 1 key\(s\)/)).toBeTruthy()
    const dialog = screen.getByText("Revocar API Key").parentElement!
    fireEvent.click(within(dialog).getByRole("button", { name: "Revocar" }))

    await waitFor(() => expect(mocks.revokeKey).toHaveBeenCalledWith("m"))
    await waitFor(() =>
      expect(within(screen.getByText("hija-contenedor").closest("tr")!).getByText("Revocada")).toBeTruthy(),
    )
    expect(within(screen.getByText("madre").closest("tr")!).getByText("Revocada")).toBeTruthy()
    expect(mocks.toastSuccess).toHaveBeenCalledWith("API key revocada")
  })

  it("un fallo al revocar deja la key activa y lo dice", async () => {
    login("user")
    mocks.listKeys.mockResolvedValue([key({ id: "a", name: "portatil" })])
    mocks.revokeKey.mockRejectedValue(new Error("403 Forbidden"))
    renderPage()

    fireEvent.click(await screen.findByRole("button", { name: "Revocar" }))
    const dialog = screen.getByText("Revocar API Key").parentElement!
    fireEvent.click(within(dialog).getByRole("button", { name: "Revocar" }))

    await waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith("403 Forbidden"))
    expect(within(screen.getByText("portatil").closest("tr")!).getByText("Activa")).toBeTruthy()
  })

  it("un admin ve además las keys de todos con su propietario", async () => {
    login("system_admin")
    mocks.listKeys.mockResolvedValue([])
    const adminKey: AdminApiKey = { ...key({ id: "z", name: "bot-ci" }), userId: "u2", username: "berta" }
    mocks.listAllKeys.mockResolvedValue([adminKey])
    mocks.listUsers.mockResolvedValue([
      { id: "u2", username: "berta", email: null, role: "user", isActive: true, createdAt: "2026-01-01T00:00:00Z" },
    ])
    renderPage()

    expect(await screen.findByText("Todas las API keys (admin)")).toBeTruthy()
    const row = (await screen.findByText("bot-ci")).closest("tr")!
    expect(within(row).getByText(/berta/)).toBeTruthy()
    fireEvent.click(within(row).getByRole("checkbox"))
    expect(screen.getByRole("button", { name: "Reasignar 1 seleccionada" })).toBeTruthy()
  })
})
