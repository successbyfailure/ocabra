---
nombre: seguridad
objetivo: Cerrar lo que queda de la revisión de seguridad del 16/11 y sus residuos
prioridad: P1
estado: activa
creada: 2026-12-17
siguiente: 10
---

- [ ] #1 SEG-01 · Cuentas con contraseña por defecto o trivial
  - ref: docs/REVISION-2026-11-16.md#Crítica
  - actualizada: 2026-11-16
- [ ] #2 SEG-15 · Sin cabeceras de seguridad; /metrics, /openapi.json y /docs públicos
  - estado: bloqueada
  - nota: Decisión del usuario: /docs es público a propósito (documentación para clientes); falta decidir /metrics y /openapi.json
  - ref: docs/REVISION-2026-11-16.md#Media
  - actualizada: 2026-11-16
- [ ] #3 SEG-20 · Revocación de JWT falla en abierto si Redis cae; cookie sin Secure
  - estado: bloqueada
  - nota: Secure depende de servir por HTTPS (use_https=False en el hub detrás de openresty); decidir fallo cerrado vs disponibilidad
  - ref: docs/REVISION-2026-11-16.md#Baja
  - actualizada: 2026-11-16
- [ ] #4 SEG-21 · Redis sin contraseña; hw-monitor privileged aplica límites de potencia leídos de Redis
  - ref: docs/REVISION-2026-11-16.md#Baja
  - actualizada: 2026-11-16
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
