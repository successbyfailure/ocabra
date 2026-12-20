---
nombre: seguridad
objetivo: Cerrar lo que queda de la revisión de seguridad del 16/11 y sus residuos
prioridad: P1
estado: activa
creada: 2026-12-17
siguiente: 10
---

- [ ] #1 SEG-01 · Cuentas con contraseña por defecto o trivial
  - porque: Una instalación nueva arranca con el administrador y la contraseña «ocabra» si nadie la cambia.
  - nota: Parcial (0.90.0): se rechazan contraseñas débiles. Falta: OCABRA_ADMIN_PASS:-ocabra por defecto en docker-compose.yml:117 crea el admin igual (no fuerza cambio ni se niega a arrancar).
  - ref: docs/REVISION-2026-11-16.md#Crítica
  - actualizada: 2026-12-20
- [ ] #2 SEG-15 · Sin cabeceras de seguridad; /metrics, /openapi.json y /docs públicos
  - porque: Sin X-Frame-Options ni CSP el panel se puede incrustar en otra web, y /openapi.json describe la API a cualquiera.
  - nota: Parcial: nosniff y Referrer-Policy en Caddy, /metrics solo redes privadas. Faltan X-Frame-Options y CSP; /openapi.json público. /docs público a propósito.
  - espera: decisión del usuario: /openapi.json público o restringido
  - ref: docs/REVISION-2026-11-16.md#Media
  - actualizada: 2026-12-20
- [ ] #3 SEG-20 · Revocación de JWT falla en abierto si Redis cae; cookie sin Secure
  - porque: Si Redis cae, un JWT revocado al cerrar sesión vuelve a valer.
  - nota: Parcial (0.109.0): cookie Secure si la petición llega por HTTPS. Con Redis caído la revocación falla en abierto (_deps_auth.py:155-164); cerrarla deja el panel sin sesiones mientras Redis no esté.
  - espera: decisión del usuario: revocación de JWT con Redis caído (cerrar o dejar en abierto)
  - ref: docs/REVISION-2026-11-16.md#Baja
  - actualizada: 2026-12-20
- [ ] #4 SEG-21 · Redis sin contraseña; hw-monitor privileged aplica límites de potencia leídos de Redis
  - porque: hw-monitor tiene privilegios totales y aplica los límites de potencia que lee de Redis sin acotarlos al rango de la GPU.
  - nota: Parcial (0.108.0): Redis con contraseña. Falta: hw-monitor privileged y aplica limit_w de Redis sin acotarlo al rango de la GPU (hw_monitor.py:371-376).
  - ref: docs/REVISION-2026-11-16.md#Baja
  - actualizada: 2026-12-20
- [ ] #5 SEG-24 · /ocabra/stats/recent y /stats/requests muestran la actividad de todos a cualquier usuario
  - estado: borrador
  - porque: Cualquier usuario ve en estadísticas la actividad de todos; con varios usuarios puede no ser aceptable.
  - nota: Decisión del 09/11 de dejarlo así; revisar si se quiere en multiusuario
  - ref: docs/REVISION-2026-11-16.md#Baja
  - actualizada: 2026-12-20
- [ ] #6 Residuo SEG-04: la UI no oculta los campos que model_manager no puede tocar
  - estado: borrador
  - porque: Un model_manager ve campos que no puede cambiar y solo se entera con un 403 al guardar.
  - ref: docs/REVISION-2026-11-16.md#Alta
  - actualizada: 2026-12-20
- [ ] #7 Residuo SEG-09: reducir dónde se reparte el token de servicio
  - estado: borrador
  - porque: El token de servicio (nivel model_manager) sigue en el gateway y en TRELLIS; si se filtra, da mucho acceso.
  - ref: docs/REVISION-2026-11-16.md#Media
  - actualizada: 2026-12-20
- [ ] #8 Residuo SEG-11: DNS rebinding en image_url/video_url y URLs de MCP
  - estado: borrador
  - porque: Un dominio que resuelve distinto en la segunda consulta puede saltarse el filtro de URLs privadas, y las URLs de MCP no se filtran.
  - ref: docs/REVISION-2026-11-16.md#Media
  - actualizada: 2026-12-20
- [ ] #9 Residuo SEG-19: caducidad por defecto de claves antiguas sin expiración
  - estado: borrador
  - porque: Las claves antiguas sin caducidad siguen valiendo indefinidamente si se filtran.
  - ref: docs/REVISION-2026-11-16.md#Baja
  - actualizada: 2026-12-20
