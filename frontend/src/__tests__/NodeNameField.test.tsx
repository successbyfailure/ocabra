// @vitest-environment jsdom
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { NodeNameField } from "@/components/federation/NodeNameField"

describe("NodeNameField", () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  it("saves on its own a second after typing stops", async () => {
    const onSave = vi.fn().mockResolvedValue(true)
    render(<NodeNameField savedName="ocabra" onSave={onSave} />)
    fireEvent.change(screen.getByLabelText("Nombre de este nodo"), { target: { value: "mapache" } })
    expect(screen.getByTestId("node-name-status").textContent).toContain("sin guardar")
    await act(async () => {
      vi.advanceTimersByTime(1000)
    })
    expect(onSave).toHaveBeenCalledWith("mapache")
    expect(screen.getByTestId("node-name-status").textContent).toContain("Guardado")
  })

  it("saves at once with Enter or on blur, and not when unchanged or empty", async () => {
    const onSave = vi.fn().mockResolvedValue(true)
    render(<NodeNameField savedName="ocabra" onSave={onSave} />)
    const input = screen.getByLabelText("Nombre de este nodo")
    fireEvent.change(input, { target: { value: "  " } })
    await act(async () => {
      fireEvent.blur(input)
    })
    fireEvent.change(input, { target: { value: "nodo-2" } })
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" })
    })
    expect(onSave).toHaveBeenCalledTimes(1)
    expect(onSave).toHaveBeenCalledWith("nodo-2")
  })

  it("Escape restores the saved name", () => {
    const onSave = vi.fn()
    render(<NodeNameField savedName="ocabra" onSave={onSave} />)
    const input = screen.getByLabelText("Nombre de este nodo") as HTMLInputElement
    fireEvent.change(input, { target: { value: "otro" } })
    fireEvent.keyDown(input, { key: "Escape" })
    expect(input.value).toBe("ocabra")
    vi.advanceTimersByTime(2000)
    expect(onSave).not.toHaveBeenCalled()
  })
})
