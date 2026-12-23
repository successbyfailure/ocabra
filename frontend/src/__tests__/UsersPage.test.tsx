// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  list: vi.fn(),
  create: vi.fn(),
  update: vi.fn(),
  remove: vi.fn(),
  resetPassword: vi.fn(),
  listKeys: vi.fn(),
  revokeKey: vi.fn(),
  unlinkOidc: vi.fn(),
  toastSuccess: vi.fn(),
  toastError: vi.fn(),
}))

vi.mock("sonner", () => ({ toast: { success: mocks.toastSuccess, error: mocks.toastError } }))
vi.mock("@/api/client", () => ({
  api: {
    users: {
      list: mocks.list,
      create: mocks.create,
      update: mocks.update,
      remove: mocks.remove,
      resetPassword: mocks.resetPassword,
      listKeys: mocks.listKeys,
      revokeKey: mocks.revokeKey,
      unlinkOidc: mocks.unlinkOidc,
      setKeyMaxRole: vi.fn(),
      setKeyScopes: vi.fn(),
      createKeyForUser: vi.fn(),
    },
  },
}))

import { Users } from "@/pages/Users"
import type { AdminUser, ApiKey } from "@/types"

function user(over: Partial<AdminUser> & { id: string; username: string }): AdminUser {
  return { email: null, role: "user", isActive: true, createdAt: "2026-11-15T10:00:00Z", ...over }
}

const ANA = user({ id: "u1", username: "ana", email: "ana@example.test", role: "system_admin" })
const BERTA = user({ id: "u2", username: "berta", role: "model_manager", oidcLinked: true })
const CARLOS = user({ id: "u3", username: "carlos", isActive: false })

function row(name: string) {
  return screen.getByText(name).closest("tr")!
}

describe("página Usuarios", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.list.mockResolvedValue([ANA, BERTA, CARLOS])
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("lista los usuarios con rol, estado, email y vínculo OIDC", async () => {
    render(<Users />)

    await screen.findByText("ana")
    expect(within(row("ana")).getByText("Admin")).toBeTruthy()
    expect(within(row("ana")).getByText("ana@example.test")).toBeTruthy()
    expect(within(row("berta")).getByText("Manager")).toBeTruthy()
    expect(within(row("berta")).getByText("OIDC")).toBeTruthy()
    expect(within(row("berta")).getByTitle("Desvincular del proveedor OIDC")).toBeTruthy()
    expect(within(row("ana")).queryByTitle("Desvincular del proveedor OIDC")).toBeNull()
    expect(within(row("carlos")).getByText("Inactivo")).toBeTruthy()
    expect(within(row("carlos")).getByTitle("Activar")).toBeTruthy()
    expect(within(row("ana")).getByTitle("Desactivar")).toBeTruthy()
  })

  it("sin usuarios lo dice", async () => {
    mocks.list.mockResolvedValue([])
    render(<Users />)
    expect(await screen.findByText("No hay usuarios registrados.")).toBeTruthy()
  })

  it("si la API falla avisa con su mensaje", async () => {
    mocks.list.mockRejectedValue(new Error("403: Role 'system_admin' or higher required"))
    render(<Users />)
    await waitFor(() =>
      expect(mocks.toastError).toHaveBeenCalledWith("403: Role 'system_admin' or higher required"),
    )
  })

  it("crear un usuario valida los campos y lo añade a la tabla", async () => {
    mocks.create.mockResolvedValue(user({ id: "u4", username: "dani", email: "dani@example.test" }))
    render(<Users />)
    await screen.findByText("ana")

    fireEvent.click(screen.getByRole("button", { name: /Nuevo usuario/ }))
    const dialog = screen.getByRole("dialog")
    fireEvent.click(within(dialog).getByRole("button", { name: "Crear usuario" }))
    expect(within(dialog).getByText("El nombre de usuario es requerido.")).toBeTruthy()
    fireEvent.change(within(dialog).getByLabelText("Username *"), { target: { value: "  dani " } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Crear usuario" }))
    expect(within(dialog).getByText("La contraseña es requerida.")).toBeTruthy()
    expect(mocks.create).not.toHaveBeenCalled()

    fireEvent.change(within(dialog).getByLabelText("Contraseña *"), { target: { value: "Larga-y-Segura-42" } })
    expect(within(dialog).getByText("Fuerte")).toBeTruthy()
    fireEvent.change(within(dialog).getByLabelText("Email (opcional)"), { target: { value: "dani@example.test" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Crear usuario" }))

    await waitFor(() =>
      expect(mocks.create).toHaveBeenCalledWith({
        username: "dani",
        password: "Larga-y-Segura-42",
        role: "user",
        email: "dani@example.test",
      }),
    )
    expect(await screen.findByText("dani")).toBeTruthy()
    expect(mocks.toastSuccess).toHaveBeenCalledWith('Usuario "dani" creado correctamente.')
  })

  it("si crear falla el error se queda en el diálogo", async () => {
    mocks.create.mockRejectedValue(new Error("409: El usuario ya existe"))
    render(<Users />)
    await screen.findByText("ana")

    fireEvent.click(screen.getByRole("button", { name: /Nuevo usuario/ }))
    const dialog = screen.getByRole("dialog")
    fireEvent.change(within(dialog).getByLabelText("Username *"), { target: { value: "ana" } })
    fireEvent.change(within(dialog).getByLabelText("Contraseña *"), { target: { value: "x" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Crear usuario" }))

    expect(await within(dialog).findByText("409: El usuario ya existe")).toBeTruthy()
    expect(screen.getAllByText("ana")).toHaveLength(1)
  })

  it("eliminar pide confirmación y quita la fila", async () => {
    mocks.remove.mockResolvedValue(undefined)
    render(<Users />)
    await screen.findByText("carlos")

    fireEvent.click(within(row("carlos")).getByTitle("Eliminar"))
    const dialog = screen.getByRole("dialog")
    expect(within(dialog).getByText('Eliminar usuario "carlos"')).toBeTruthy()
    expect(mocks.remove).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole("button", { name: "Eliminar" }))

    await waitFor(() => expect(mocks.remove).toHaveBeenCalledWith("u3"))
    await waitFor(() => expect(screen.queryByText("carlos")).toBeNull())
  })

  it("si eliminar falla la fila se queda y se avisa", async () => {
    mocks.remove.mockRejectedValue(new Error("400: No puedes borrarte a ti mismo"))
    render(<Users />)
    await screen.findByText("ana")

    fireEvent.click(within(row("ana")).getByTitle("Eliminar"))
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Eliminar" }))

    await waitFor(() => expect(mocks.toastError).toHaveBeenCalledWith("400: No puedes borrarte a ti mismo"))
    expect(screen.getByText("ana")).toBeTruthy()
  })

  it("desactivar confirma y pinta el estado que devuelve la API", async () => {
    mocks.update.mockResolvedValue({ ...ANA, isActive: false })
    render(<Users />)
    await screen.findByText("ana")

    fireEvent.click(within(row("ana")).getByTitle("Desactivar"))
    const dialog = screen.getByRole("dialog")
    expect(within(dialog).getByText("El usuario no podrá iniciar sesión hasta que sea reactivado.")).toBeTruthy()
    fireEvent.click(within(dialog).getByRole("button", { name: "Desactivar" }))

    await waitFor(() => expect(mocks.update).toHaveBeenCalledWith("u1", { isActive: false }))
    await waitFor(() => expect(within(row("ana")).getByText("Inactivo")).toBeTruthy())
  })

  it("desvincular de OIDC pide confirmación del navegador", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true)
    mocks.unlinkOidc.mockResolvedValue({ ...BERTA, oidcLinked: false })
    render(<Users />)
    await screen.findByText("berta")

    fireEvent.click(within(row("berta")).getByTitle("Desvincular del proveedor OIDC"))
    expect(mocks.unlinkOidc).not.toHaveBeenCalled()
    fireEvent.click(within(row("berta")).getByTitle("Desvincular del proveedor OIDC"))

    await waitFor(() => expect(mocks.unlinkOidc).toHaveBeenCalledWith("u2"))
    await waitFor(() => expect(within(row("berta")).queryByText("OIDC")).toBeNull())
    expect(confirm).toHaveBeenCalledTimes(2)
  })

  it("restablecer contraseña exige que coincidan", async () => {
    mocks.resetPassword.mockResolvedValue(undefined)
    render(<Users />)
    await screen.findByText("carlos")

    fireEvent.click(within(row("carlos")).getByTitle("Restablecer contraseña"))
    const dialog = screen.getByRole("dialog")
    fireEvent.change(within(dialog).getByLabelText("Nueva contraseña"), { target: { value: "uno" } })
    fireEvent.change(within(dialog).getByLabelText("Confirmar contraseña"), { target: { value: "dos" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Restablecer" }))
    expect(within(dialog).getByText("Las contraseñas no coinciden.")).toBeTruthy()
    expect(mocks.resetPassword).not.toHaveBeenCalled()

    fireEvent.change(within(dialog).getByLabelText("Confirmar contraseña"), { target: { value: "uno" } })
    fireEvent.click(within(dialog).getByRole("button", { name: "Restablecer" }))
    await waitFor(() => expect(mocks.resetPassword).toHaveBeenCalledWith("u3", "uno"))
    expect(mocks.toastSuccess).toHaveBeenCalledWith('Contraseña de "carlos" restablecida.')
  })

  it("las keys de un usuario: revocar una madre se lleva a sus hijas", async () => {
    const keys: ApiKey[] = [
      { id: "k1", name: "madre", keyPrefix: "sk-ocabra-k1", expiresAt: null, lastUsedAt: null, isRevoked: false, createdAt: "2026-12-01T00:00:00Z" },
      { id: "k2", name: "hija", keyPrefix: "sk-ocabra-k2", expiresAt: null, lastUsedAt: null, isRevoked: false, createdAt: "2026-12-01T00:00:00Z", parentKeyId: "k1" },
      { id: "k3", name: "suelta", keyPrefix: "sk-ocabra-k3", expiresAt: null, lastUsedAt: null, isRevoked: false, createdAt: "2026-12-01T00:00:00Z" },
    ]
    mocks.listKeys.mockResolvedValue(keys)
    mocks.revokeKey.mockResolvedValue(undefined)
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true)
    render(<Users />)
    await screen.findByText("berta")

    fireEvent.click(within(row("berta")).getByTitle("Ver API Keys"))
    const dialog = screen.getByRole("dialog")
    await within(dialog).findByText("madre")
    expect(mocks.listKeys).toHaveBeenCalledWith("u2")
    const madre = within(dialog).getByText("madre").closest("div.rounded-md") as HTMLElement
    fireEvent.click(within(madre).getByRole("button", { name: "Revocar" }))

    expect(confirm).toHaveBeenCalledWith("¿Revocar esta API key? También se revocarán las 1 key(s) creadas con ella.")
    await waitFor(() => expect(mocks.revokeKey).toHaveBeenCalledWith("u2", "k1"))
    await waitFor(() => expect(within(dialog).queryByText("hija")).toBeNull())
    expect(within(dialog).queryByText("madre")).toBeNull()
    expect(within(dialog).getByText("suelta")).toBeTruthy()
  })
})
