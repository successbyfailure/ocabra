import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { MaxRoleBadge, MaxRolePicker, lowerRoles } from "@/components/auth/MaxRolePicker"

describe("tope de rol de las API keys", () => {
  it("solo ofrece roles por debajo del dueño", () => {
    expect(lowerRoles("system_admin")).toEqual(["user", "model_manager"])
    expect(lowerRoles("model_manager")).toEqual(["user"])
    expect(lowerRoles("user")).toEqual([])
  })

  it("un usuario normal no ve el selector", () => {
    const { container } = render(<MaxRolePicker owner="user" value={null} onChange={() => undefined} />)
    expect(container.firstChild).toBeNull()
  })

  it("un admin puede crear una clave de Manager", () => {
    const onChange = vi.fn()
    render(<MaxRolePicker owner="system_admin" value={null} onChange={onChange} />)
    expect(screen.getByLabelText(/Los mismos que el dueño \(Admin\)/)).toBeTruthy()
    fireEvent.click(screen.getByLabelText(/Solo Manager/))
    expect(onChange).toHaveBeenCalledWith("model_manager")
    fireEvent.click(screen.getByLabelText(/Solo Usuario/))
    expect(onChange).toHaveBeenCalledWith("user")
  })

  it("la etiqueta solo sale en claves con tope", () => {
    const { container, rerender } = render(<MaxRoleBadge value={null} />)
    expect(container.firstChild).toBeNull()
    rerender(<MaxRoleBadge value="model_manager" />)
    expect(screen.getByText("solo Manager")).toBeTruthy()
  })
})
