// Tipos del dominio «auth» (REF-15).
// Extraídos de types/index.ts; el barrel index.ts los reexporta con export *.

// Auth types
export type UserRole = "user" | "model_manager" | "system_admin";

export interface AuthUser {
  id: string;
  username: string;
  email: string | null;
  role: UserRole;
  createdAt: string;
  /** Vinculado a la identidad del proveedor OIDC (SSO de Makespace). */
  oidcLinked?: boolean;
}

export interface ApiKey {
  id: string;
  name: string;
  keyPrefix: string;
  expiresAt: string | null;
  lastUsedAt: string | null;
  isRevoked: boolean;
  createdAt: string;
  groupId?: string | null;
  /** interactive (defecto) | background: cede el turno y no expulsa modelos. */
  requestClass?: ApiKeyRequestClass;
  /** Tope de rol: la clave actúa con el menor entre este y el de su dueño (null = el del dueño). */
  maxRole?: UserRole | null;
  /**
   * Qué puede llamar la clave: scopes con nombre («read», «chat»…) o reglas
   * «MÉTODO /ruta». null = todo lo que permita el rol.
   */
  scopes?: string[] | null;
  /**
   * Clave que creó esta (jerarquía de claves): null si se creó desde el panel.
   * Revocar la madre revoca a todas sus descendientes.
   */
  parentKeyId?: string | null;
  /** Cómo se creó si no fue desde el panel ni con otra clave: «oidc_exchange». */
  origin?: string | null;
}

export type ApiKeyRequestClass = "interactive" | "background";

/** Un scope con nombre del catálogo (GET /ocabra/auth/scopes). */
export interface ApiKeyScopeInfo {
  id: string;
  label: string;
  description: string;
}

export interface ApiKeyScopeCatalog {
  scopes: ApiKeyScopeInfo[];
  presets: Record<string, string[]>;
  endpointRule: string;
}

// An API key as seen by an admin in the "all keys" view, including its owner.
export interface AdminApiKey extends ApiKey {
  userId: string;
  username: string;
}

export interface Group {
  id: string;
  name: string;
  description: string;
  isDefault: boolean;
  grantsAllModels: boolean;
  memberCount: number;
  modelCount: number;
  createdAt: string;
}

// Admin user management
export interface AdminUser {
  id: string;
  username: string;
  email: string | null;
  role: UserRole;
  isActive: boolean;
  createdAt: string;
  /** Vinculado al proveedor OIDC (ha entrado con él al menos una vez). */
  oidcLinked?: boolean;
  oidcLinkedAt?: string | null;
}

/** GET /ocabra/auth/oidc/config: qué ofrece la página de login. */
export interface OidcConfig {
  enabled: boolean;
  label: string;
  loginUrl: string;
}

export interface GroupMember {
  userId: string;
  username: string;
  role: UserRole;
}

export interface CreateUserPayload {
  username: string;
  password: string;
  role: UserRole;
  email?: string | null;
}

export interface UpdateUserPayload {
  role?: UserRole;
  isActive?: boolean;
  email?: string | null;
}

export interface CreateGroupPayload {
  name: string;
  description?: string | null;
  grantsAllModels?: boolean;
}
