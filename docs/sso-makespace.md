# SSO de Makespace Madrid en oCabra

oCabra usa el SSO del portal de socios (Keycloak, reino `Makespace`) como
proveedor OIDC opcional. El login con usuario y contraseña sigue activo. El
comportamiento general está en `docs/API.md` («Login con OIDC»); aquí, lo
propio de este despliegue.

## Cliente en el portal

Cliente `ocabra`, confidencial, creado con la API de integración del portal
(`https://member.mksmad.org/api/sso/integration`):

| Campo | Valor |
|---|---|
| Callbacks | `https://ocabra.mksmad.org/ocabra/auth/oidc/callback`, `https://ocabra.mksmad.org/login` (vuelta tras cerrar sesión) |
| Grupos | `shareGroups: true` (claim `groups`) |
| Ficha del catálogo | `https://ocabra.mksmad.org/` (borrador) |

Roles del cliente, con el mismo nombre que en oCabra:

| Rol | Alcance | En oCabra |
|---|---|---|
| `user` | `members` (cualquier socio activo) | rol `user` |
| `model_manager` | `assigned` (lo asigna el operador) | rol `model_manager` |
| `system_admin` | `assigned` (lo asigna el operador) | rol `system_admin` |

Se asignan en el portal: **Acceso SSO → Responsabilidades**. Si alguien
tiene varios, gana el de mayor nivel; se recalcula en cada inicio de sesión
y se retira cuando desaparece (salvo al último `system_admin` activo).

## Variables (`.env` del despliegue, nunca en Git)

```bash
OIDC_ENABLED=true
OIDC_ISSUER=https://identity.mksmad.org/realms/Makespace
OIDC_CLIENT_ID=ocabra
OIDC_CLIENT_SECRET=<del portal; rotar con PATCH {"rotateSecret": true}>
OIDC_REDIRECT_URI=https://ocabra.mksmad.org/ocabra/auth/oidc/callback
OIDC_BUTTON_LABEL=Entrar con Makespace
OIDC_REQUIRED_GROUPS=members-active
OIDC_DENIED_GROUPS=members-suspended
# Por defecto ya: OIDC_LINK_BY=email+username, OIDC_SYNC_ROLE=true,
# OIDC_ADMIN_ROLES=system_admin, OIDC_MODEL_MANAGER_ROLES=model_manager,
# roles leídos de resource_access.ocabra.roles.
```

Correspondencia con el `.env` genérico que entrega el portal:
`OIDC_DISCOVERY_URL` no hace falta (se deriva del emisor), `OIDC_USE_PKCE`
siempre está activo, `OIDC_END_SESSION_URL` sale del discovery,
`OIDC_GROUPS_CLAIM`/`OIDC_REQUIRED_GROUP`/`OIDC_DENIED_GROUP` son
`OIDC_GROUPS_CLAIM`/`OIDC_REQUIRED_GROUPS`/`OIDC_DENIED_GROUPS`. Ojo: el
`OIDC_REDIRECT_URI` del portal apunta a `/login`; el de oCabra es el callback
de la api.

## Despliegue

1. Migraciones `0073` y `0074` (`alembic upgrade head`).
2. Variables de arriba en el `.env` y recrear `api` (y `frontend`).
3. Antes de activarlo, asignar `system_admin` en el portal a quien administre
   oCabra: si no, su rol pasa a `user` en su primer login por SSO.

## Límites conocidos

- La sesión de oCabra no se revalida contra el SSO mientras dura (24 h, o
  30 días con «recordarme»): una suspensión se aplica en el siguiente login.
- Las cuentas creadas por el SSO no tienen contraseña hasta que un
  administrador les ponga una.
