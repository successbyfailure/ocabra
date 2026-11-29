import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { BenchmarkProviderFields } from "@/pages/benchmarks/BenchmarkProviderFields"
import { BenchmarkProviderModels } from "@/pages/benchmarks/BenchmarkProviderModels"

const { save, discover } = vi.hoisted(() => ({ save: vi.fn(), discover: vi.fn() }))
vi.mock("@/hooks/useAuth", () => ({ useIsAdmin: () => true }))
vi.mock("@/api/client", () => ({ api: { benchmarks: { providers: { save, models: discover } } } }))

it("guarda un proveedor nuevo y lo selecciona", async () => {
  const provider = { id: "new", name: "Nuevo", chatUrl: "https://provider.invalid/v1/chat/completions" }
  save.mockResolvedValue(provider)
  const change = vi.fn()
  const reload = vi.fn().mockResolvedValue(undefined)
  render(<BenchmarkProviderFields data={{ providers: [], environmentProvider: false }} value="" onChange={change} onSaved={reload} />)
  fireEvent.click(screen.getByRole("button", { name: "Añadir proveedor" }))
  fireEvent.change(screen.getByLabelText("Nombre"), { target: { value: provider.name } })
  fireEvent.change(screen.getByLabelText("URL base o endpoint de chat completions"), { target: { value: provider.chatUrl } })
  fireEvent.change(screen.getByLabelText("API key"), { target: { value: "test-credential" } })
  fireEvent.click(screen.getByRole("button", { name: "Guardar proveedor" }))
  await waitFor(() => expect(change).toHaveBeenCalledWith(provider.id))
  expect(save).toHaveBeenCalledWith(null, { name: provider.name, chat_url: provider.chatUrl, api_key: "test-credential" })
  expect(reload).toHaveBeenCalledOnce()
  expect(screen.queryByLabelText("API key")).toBeNull()
})

it("consulta el catálogo del proveedor y deja elegir IDs", async () => {
  const toggle = vi.fn()
  const add = vi.fn()
  discover.mockResolvedValue({ models: ["vendor/one", "vendor/two"] })
  render(<BenchmarkProviderModels provider="provider-1" selected={[]} onToggle={toggle} onAdd={add} />)
  await screen.findByRole("checkbox", { name: "vendor/two" })
  expect(discover).toHaveBeenCalledWith("provider-1")
  fireEvent.change(screen.getByRole("textbox", { name: "Buscar modelos del proveedor" }), { target: { value: "two" } })
  expect(screen.queryByRole("checkbox", { name: "vendor/one" })).toBeNull()
  fireEvent.click(screen.getByRole("checkbox", { name: "vendor/two" }))
  expect(toggle).toHaveBeenCalledWith("vendor/two")
  fireEvent.change(screen.getByRole("textbox", { name: "IDs de modelos manuales" }), { target: { value: "one, three" } })
  fireEvent.click(screen.getByRole("button", { name: "Añadir" }))
  expect(add).toHaveBeenCalledWith(["one", "three"])
})
