import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { StorageCard } from "@/pages/training/StorageCard"

const GB = 1024 ** 3
const { storage } = vi.hoisted(() => ({ storage: vi.fn() }))
vi.mock("@/api/client", () => ({ api: { training: { storage } } }))

it("resume el disco y despliega lo que ocupa cada cosa, lo mayor primero", async () => {
  storage.mockResolvedValue({
    disk: { total: 1800 * GB, used: 1737 * GB, free: 63 * GB },
    measured_at: 1796780000,
    groups: [
      {
        id: "wakeword",
        label: "Palabras de activación",
        bytes: 48 * GB,
        items: [
          { id: "jobs", label: "Trabajos", bytes: 12 * GB, children: [{ label: "«Oye Pepe»", bytes: 9 * GB }] },
          { id: "resources", label: "Recursos", bytes: 36 * GB, children: [] },
        ],
      },
      { id: "lora", label: "LoRA", bytes: 9 * GB, items: [{ id: "jobs", label: "Trabajos LoRA", bytes: 9 * GB, children: [] }] },
    ],
  })
  render(<StorageCard />)
  await waitFor(() => expect(screen.getByText(/63.0 GB libres de 1800.0 GB/)).toBeTruthy())
  expect(screen.getByText(/el entrenamiento ocupa 57.0 GB/)).toBeTruthy()
  fireEvent.click(screen.getByRole("button", { name: /Espacio en disco/ }))
  const labels = screen.getAllByText(/^(Trabajos|Recursos)$/).map((el) => el.textContent)
  expect(labels).toEqual(["Recursos", "Trabajos"])
  expect(screen.getByText("«Oye Pepe»")).toBeTruthy()
})
