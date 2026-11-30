// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { PermissionsForm, rulesSummary } from "@/components/federation/RulesEditor"
import type { FederationRules } from "@/types"

const base: FederationRules = {
  local_first: true,
  allow_loads: true,
  allow_evict: false,
  max_requests_per_hour: null,
  max_wh_per_month: null,
  allow_downloads: false,
  allow_admin: false,
  allow_remote_models: false,
  allow_remote_system: false,
  allow_remote_diagnostics: true,
  offered_models: null,
  hours: null,
}

describe("permisos del panel remoto", () => {
  it("summarises what the peer's panel may do", () => {
    expect(rulesSummary(base)).toContain("panel: diagnóstico")
    expect(rulesSummary({ ...base, allow_remote_diagnostics: false })).toContain("sin panel")
  })

  it("toggles each permission", () => {
    const onChange = vi.fn()
    render(<PermissionsForm value={base} onChange={onChange} />)
    fireEvent.click(screen.getByLabelText("Configurar el sistema"))
    expect(onChange).toHaveBeenCalledWith({ allow_remote_system: true })
    expect((screen.getByLabelText("Diagnóstico remoto") as HTMLInputElement).checked).toBe(true)
  })
})
