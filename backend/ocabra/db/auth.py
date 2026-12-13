"""SQLAlchemy ORM models for auth: User, ApiKey, Group, UserGroup, GroupModel."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Index, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ocabra.database import Base


class UserRole(str, enum.Enum):
    """Hierarchical user roles.

    Hierarchy (ascending): user < model_manager < system_admin
    """

    user = "user"
    model_manager = "model_manager"
    system_admin = "system_admin"


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # unique=True is a UNIQUE constraint (users_<col>_key) and the ix_ in
    # __table_args__ a separate plain index: that is what the migrations built.
    username: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    email: Mapped[str | None] = mapped_column(Text, unique=True, nullable=True)
    hashed_password: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(Text, nullable=False, default=UserRole.user.value, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    # Sessions issued before this are rejected; set on password change (SEG-19).
    sessions_valid_after: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Identity in the OIDC provider (core/oidc_users.py), set the first time
    # the user signs in with it («account migrated»). The password login keeps
    # working. Migration 0074.
    oidc_issuer: Mapped[str | None] = mapped_column(Text, nullable=True)
    oidc_subject: Mapped[str | None] = mapped_column(Text, nullable=True)
    oidc_linked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    api_keys: Mapped[list[ApiKey]] = relationship(
        "ApiKey", back_populates="user", cascade="all, delete-orphan"
    )
    group_memberships: Mapped[list[UserGroup]] = relationship(
        "UserGroup", back_populates="user", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_users_username", "username"),
        Index("ix_users_email", "email"),
        Index("uq_users_oidc_identity", "oidc_issuer", "oidc_subject", unique=True),
    )

    @property
    def groups(self) -> list[Group]:
        return [m.group for m in self.group_memberships if m.group is not None]


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    # UNIQUE constraint plus a plain index (__table_args__), as migrated.
    key_hash: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    key_prefix: Mapped[str] = mapped_column(Text, nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    is_revoked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    group_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("groups.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # «interactive» (default) or «background»: a background key's requests
    # yield to interactive traffic and never evict models
    # (core/background_requests.py). Migration 0066.
    request_class: Mapped[str] = mapped_column(
        Text, nullable=False, default="interactive", server_default="interactive"
    )

    # Tope de rol de la clave: la clave actúa con el menor entre este y el rol
    # de su dueño. NULL = el rol del dueño (lo de siempre). Migración 0069.
    max_role: Mapped[str | None] = mapped_column(Text, nullable=True)

    # What the key may call (core/api_key_scopes.py): named scopes ("read",
    # "chat"…) and endpoint rules ("POST /v1/chat/completions"). NULL = no
    # restriction, everything the owner's role allows. Migration 0070.
    scopes: Mapped[list[str] | None] = mapped_column(
        JSONB(none_as_null=True), nullable=True, default=None
    )

    # Key that created this one (core/api_key_tree.py): NULL for keys made
    # from a panel session (root keys). Revoking a key revokes its whole
    # subtree; deleting the row deletes the subtree. Migration 0073.
    parent_key_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("api_keys.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    # How the key was made when it was not from the panel or another key:
    # «oidc_exchange» (POST /ocabra/auth/oidc/token-exchange). Migration 0074.
    origin: Mapped[str | None] = mapped_column(Text, nullable=True)

    user: Mapped[User] = relationship("User", back_populates="api_keys")
    group: Mapped[Group | None] = relationship("Group", foreign_keys=[group_id])

    __table_args__ = (
        Index("ix_api_keys_key_hash", "key_hash"),
        CheckConstraint(
            "request_class IN ('interactive', 'background')",
            name="ck_api_keys_request_class",
        ),
        CheckConstraint(
            "max_role IS NULL OR max_role IN ('user', 'model_manager', 'system_admin')",
            name="ck_api_keys_max_role",
        ),
    )


class Group(Base):
    __tablename__ = "groups"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # UNIQUE constraint plus a plain index (__table_args__), as migrated.
    name: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    is_default: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    grants_all_models: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    model_entries: Mapped[list[GroupModel]] = relationship(
        "GroupModel", back_populates="group", cascade="all, delete-orphan"
    )
    member_entries: Mapped[list[UserGroup]] = relationship(
        "UserGroup", back_populates="group", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("ix_groups_name", "name"),)

    @property
    def models(self) -> list[str]:
        """Return the list of model_ids associated with this group."""
        return [m.model_id for m in self.model_entries]

    @property
    def members(self) -> list[User]:
        """Return the list of User objects in this group."""
        return [m.user for m in self.member_entries if m.user is not None]


class UserGroup(Base):
    """Many-to-many join table between users and groups."""

    __tablename__ = "user_groups"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    group_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("groups.id", ondelete="CASCADE"),
        primary_key=True,
    )

    user: Mapped[User] = relationship("User", back_populates="group_memberships")
    group: Mapped[Group] = relationship("Group", back_populates="member_entries")


class GroupModel(Base):
    """Many-to-many join table between groups and model IDs."""

    __tablename__ = "group_models"

    group_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("groups.id", ondelete="CASCADE"),
        primary_key=True,
    )
    model_id: Mapped[str] = mapped_column(Text, nullable=False, primary_key=True, index=True)

    group: Mapped[Group] = relationship("Group", back_populates="model_entries")
