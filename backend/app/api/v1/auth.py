"""Operator bootstrap, login (rate-limited), and profile endpoints."""

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy import func, select

from app.api.deps import CurrentOperatorDep, DbSessionDep, SettingsDep
from app.core.security import create_operator_token, hash_password, verify_password
from app.db.models.global_models import Operator
from app.schemas.auth import (
    OperatorBootstrapRequest,
    OperatorLoginRequest,
    OperatorResponse,
    TokenResponse,
)
from app.services.rate_limit import enforce_valkey_rate_limit

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/bootstrap", response_model=OperatorResponse, status_code=status.HTTP_201_CREATED)
async def bootstrap_first_admin(
    payload: OperatorBootstrapRequest,
    session: DbSessionDep,
) -> Operator:
    """Create the initial admin operator; permanently locks once any operator exists."""
    # Single-use guard: once the first operator row is created, public bootstrap is closed.
    count = (await session.execute(select(func.count()).select_from(Operator))).scalar_one()
    if count > 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Bootstrap is disabled because an operator already exists.",
        )

    operator = Operator(
        email=payload.email.lower(),
        password_hash=hash_password(payload.password),
        role="admin",
        is_active=True,
    )
    session.add(operator)
    await session.commit()
    await session.refresh(operator)
    return operator


@router.post("/login", response_model=TokenResponse)
async def login(
    payload: OperatorLoginRequest,
    request: Request,
    session: DbSessionDep,
    settings: SettingsDep,
) -> TokenResponse:
    """Authenticate an operator with email + Argon2id password and return a Bearer JWT."""
    # Brute-force protection: throttle repeated login attempts per client IP in Valkey.
    valkey = getattr(request.app.state, "valkey", None)
    if valkey is not None:
        client_ip = request.client.host if request.client else "unknown"
        await enforce_valkey_rate_limit(
            valkey,
            scope_key=f"auth:login:{client_ip}",
            max_requests=settings.login_rate_limit_requests,
            window_seconds=settings.login_rate_limit_window_seconds,
        )

    result = await session.execute(
        select(Operator).where(Operator.email == payload.email.lower())
    )
    operator = result.scalar_one_or_none()

    # Return identical 401 errors for missing user vs. wrong password to prevent user enumeration.
    if (
        operator is None
        or not operator.is_active
        or not verify_password(payload.password, operator.password_hash)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token, expires_in = create_operator_token(
        operator_id=operator.id,
        role=operator.role,
        settings=settings,
    )
    return TokenResponse(access_token=token, expires_in_seconds=expires_in)


@router.get("/me", response_model=OperatorResponse)
async def get_me(operator: CurrentOperatorDep) -> Operator:
    """Return the currently authenticated operator profile."""
    return operator
