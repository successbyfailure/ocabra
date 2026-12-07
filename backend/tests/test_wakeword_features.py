

async def test_sugerencias_piden_otra_tanda_si_salen_pocas(monkeypatch):
    """El LLM repite mucho: si tras limpiar quedan menos de 8, se pide otra tanda."""
    from types import SimpleNamespace

    from ocabra.core import wakeword_manager as wm

    manager = wm.WakewordManager.__new__(wm.WakewordManager)
    answers = iter([
        '{"suggestions": ["oye dados", "oye dados", "oye lados"]}',
        '{"suggestions": ["oye gatos", "oye platos", "oye pasos", "oye vasos", "oye glosa", "oye gladio"]}',
    ])
    temps = []

    async def once(model, body, auth):
        temps.append(body["temperature"])
        return next(answers)

    async def model(_owner):
        return "recomendado-x"

    monkeypatch.setattr(manager, "_suggest_once", once)
    monkeypatch.setattr(manager, "suggest_model", model)
    out = await manager.near_misses(
        phrase="oye glados", language="es", auth_headers={"authorization": "Bearer x"},
        owner=SimpleNamespace(),
    )
    assert len(out["suggestions"]) == 8 and temps[1] > temps[0]
