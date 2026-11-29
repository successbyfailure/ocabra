import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { BenchmarkProviderFields } from "@/pages/benchmarks/BenchmarkProviderFields"

const { save } = vi.hoisted(() => ({ save: vi.fn() }))
vi.mock("@/hooks/useAuth", () => ({ useIsAdmin: () => true }))
vi.mock("@/api/client", () => ({ api: { benchmarks: { providers: { save } } } }))

it("guarda un proveedor nuevo y lo selecciona", async () => {
  const provider = { id: "new", name: "Nuevo", chatUrl: "https://provider.invalid/v1/chat/completions" }
  save.mockResolvedValue(provider)
  const change = vi.fn()
  const reload = vi.fn().mockResolvedValue(undefined)
  render(<BenchmarkProviderFields data={{ providers: [], environmentProvider: false }} value="" onChange={change} onSaved={reload} />)
  fireEvent.click(screen.getByRole("button", { name: "Añadir proveedor" }))
  fireEvent.change(screen.getByLabelText("Nombre"), { target: { value: provider.name } })
  fireEvent.change(screen.getByLabelText("Endpoint de chat completions"), { target: { value: provider.chatUrl } })
  fireEvent.change(screen.getByLabelText("API key"), { target: { value: "test-credential" } })
  fireEvent.click(screen.getByRole("button", { name: "Guardar proveedor" }))
  await waitFor(() => expect(change).toHaveBeenCalledWith(provider.id))
  expect(save).toHaveBeenCalledWith(null, { name: provider.name, chat_url: provider.chatUrl, api_key: "test-credential" })
  expect(reload).toHaveBeenCalledOnce()
  expect(screen.queryByLabelText("API key")).toBeNull()
})
