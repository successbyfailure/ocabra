---
nombre: seguridad
objetivo: Cerrar lo que queda de la revisión de seguridad del 16/11 y sus residuos
prioridad: P1
estado: activa
creada: 2026-12-17
siguiente: 10
---

- [ ] #1 SEG-01 · Cuentas con contraseña por defecto o trivial
  - nota: Parcial (0.90.0): se rechazan contraseñas débiles. Falta: OCABRA_ADMIN_PASS:-ocabra por defecto en docker-compose.yml:117 crea el admin igual (no fuerza cambio ni se niega a arrancar).
  - ref: docs/REVISION-2026-11-16.md#Crítica
  - actualizada: 2026-12-17
- [ ] #2 SEG-15 · Sin cabeceras de seguridad; /metrics, /openapi.json y /docs públicos
  - estado: bloqueada
  - nota: Parcial: nosniff y Referrer-Policy en Caddy, /metrics solo redes privadas. Faltan X-Frame-Options y CSP; /openapi.json público. /docs público a propósito. Falta decisión sobre /openapi.json.
  - ref: docs/REVISION-2026-11-16.md#Media
  - actualizada: 2026-12-17
- [ ] #3 SEG-20 · Revocación de JWT falla en abierto si Redis cae; cookie sin Secure
  - estado: bloqueada
  - nota: Parcial (0.109.0): cookie Secure si la petición llega por HTTPS. Falta decidir: con Redis caído la revocación falla en abierto (_deps_auth.py:155-164).
  - ref: docs/REVISION-2026-11-16.md#Baja
  - actualizada: 2026-12-17
- [ ] #4 SEG-21 · Redis sin contraseña; hw-monitor privileged aplica límites de potencia leídos de Redis
  - nota: Parcial (0.108.0): Redis con contraseña. Falta: hw-monitor privileged y aplica limit_w de Redis sin acotarlo al rango de la GPU (hw_monitor.py:371-376).
  - ref: docs/REVISION-2026-11-16.md#Baja
  - actualizada: 2026-12-17
- [ ] #5 SEG-24 · /ocabra/stats/recent y /stats/requests muestran la actividad de todos a cualquier usuario
  - estado: borrador
  - nota: Decisión del 09/11 de dejarlo así; revisar si se quiere en multiusuario
  - ref: docs/REVISION-2026-11-16.md#Baja
  - actualizada: 2026-11-16
- [ ] #6 Residuo SEG-04: la UI no oculta los campos que model_manager no puede tocar
  - estado: borrador
  - ref: docs/REVISION-2026-11-16.md#Alta
  - actualizada: 2026-11-18
- [ ] #7 Residuo SEG-09: reducir dónde se reparte el token de servicio
  - estado: borrador
  - ref: docs/REVISION-2026-11-16.md#Media
  - actualizada: 2026-11-18
- [ ] #8 Residuo SEG-11: DNS rebinding en image_url/video_url y URLs de MCP
  - estado: borrador
  - ref: docs/REVISION-2026-11-16.md#Media
  - actualizada: 2026-11-18
- [ ] #9 Residuo SEG-19: caducidad por defecto de claves antiguas sin expiración
  - estado: borrador
  - ref: docs/REVISION-2026-11-16.md#Baja
  - actualizada: 2026-11-18
