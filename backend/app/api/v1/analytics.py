"""Operator analytics endpoint: per-tenant retainer vs LLM budget cap and usage counts."""

from decimal import ROUND_HALF_UP, Decimal
from uuid import UUID

from fastapi import APIRouter, Request
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import CurrentOperatorDep, DbSessionDep
from app.db.models.global_models import Tenant
from app.db.models.tenant_models import Conversation, Lead, Message
from app.db.session import tenant_db_session

router = APIRouter(prefix="/analytics", tags=["analytics"])


class TenantMarginRow(BaseModel):
    tenant_id: UUID
    slug: str
    name: str
    bot_preset: str
    is_demo: bool
    monthly_retainer_usd: Decimal
    monthly_llm_budget_usd: Decimal
    projected_margin_pct: Decimal
    total_conversations: int
    after_hours_conversations: int
    total_messages: int
    total_leads: int


class SpendMarginSummary(BaseModel):
    # Preserve JSON field names consumed by console/src/components/HealthSpendView.tsx
    total_active_clients: int
    total_active_demos: int
    total_monthly_retainer_usd: Decimal
    total_monthly_llm_budget_usd: Decimal
    rows: list[TenantMarginRow]


@router.get("/spend-margin", response_model=SpendMarginSummary)
async def get_spend_margin_summary(
    request: Request,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
) -> SpendMarginSummary:
    """Aggregate per-tenant retainer, LLM cap, and RLS-scoped usage counters."""
    tenants = (
        (
            await global_session.execute(
                select(Tenant).where(Tenant.is_active.is_(True)).order_by(Tenant.created_at.desc())
            )
        )
        .scalars()
        .all()
    )

    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_session_factory
    rows: list[TenantMarginRow] = []
    total_retainer = Decimal("0.00")
    total_budget = Decimal("0.00")
    active_clients = 0
    active_demos = 0

    for t in tenants:
        retainer_usd = (Decimal(t.monthly_retainer_cents) / Decimal("100")).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        budget_usd = Decimal(t.monthly_llm_budget_usd).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        if t.is_demo:
            active_demos += 1
        else:
            active_clients += 1
            total_retainer += retainer_usd
        total_budget += budget_usd

        if retainer_usd > 0:
            margin_pct = (((retainer_usd - budget_usd) / retainer_usd) * Decimal("100")).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        else:
            margin_pct = Decimal("0.00")

        async with tenant_db_session(session_factory, t.id) as ts:
            conv_total = (
                await ts.execute(select(func.count()).select_from(Conversation))
            ).scalar_one()
            after_hours = (
                await ts.execute(
                    select(func.count())
                    .select_from(Conversation)
                    .where(Conversation.is_after_hours.is_(True))
                )
            ).scalar_one()
            msg_total = (await ts.execute(select(func.count()).select_from(Message))).scalar_one()
            lead_total = (await ts.execute(select(func.count()).select_from(Lead))).scalar_one()

        rows.append(
            TenantMarginRow(
                tenant_id=t.id,
                slug=t.slug,
                name=t.name,
                bot_preset=t.bot_preset,
                is_demo=t.is_demo,
                monthly_retainer_usd=retainer_usd,
                monthly_llm_budget_usd=budget_usd,
                projected_margin_pct=margin_pct,
                total_conversations=int(conv_total),
                after_hours_conversations=int(after_hours),
                total_messages=int(msg_total),
                total_leads=int(lead_total),
            )
        )

    return SpendMarginSummary(
        total_active_clients=active_clients,
        total_active_demos=active_demos,
        total_monthly_retainer_usd=total_retainer,
        total_monthly_llm_budget_usd=total_budget,
        rows=rows,
    )
