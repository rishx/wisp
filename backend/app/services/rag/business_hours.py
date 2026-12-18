"""Deterministic timezone-aware business-hours detection."""

from datetime import UTC, datetime, time
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_WEEKDAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def is_after_hours(
    business_hours_json: dict[str, Any] | None,
    now_utc: datetime | None = None,
) -> bool:
    """Return True if current time falls outside the tenant's configured open hours.

    Expected format:
      {"timezone": "Asia/Kolkata", "days": ["mon","tue","wed","thu","fri"],
       "open": "09:00", "close": "18:00"}
    Returns False if business_hours_json is unset or incomplete.
    """
    if not business_hours_json:
        return False

    tz_name = str(business_hours_json.get("timezone", "Asia/Kolkata"))
    open_str = business_hours_json.get("open")
    close_str = business_hours_json.get("close")
    days = business_hours_json.get("days")
    if not (open_str and close_str and isinstance(days, list)):
        return False

    try:
        tz = ZoneInfo(tz_name)
        open_h, open_m = (int(x) for x in str(open_str).split(":", 1))
        close_h, close_m = (int(x) for x in str(close_str).split(":", 1))
        open_t = time(open_h, open_m)
        close_t = time(close_h, close_m)
    except (ZoneInfoNotFoundError, ValueError):
        return False

    current = (now_utc or datetime.now(UTC)).astimezone(tz)
    weekday_key = _WEEKDAY_NAMES[current.weekday()]
    allowed_days = {str(d).strip().lower()[:3] for d in days}
    if weekday_key not in allowed_days:
        return True

    local_t = current.time().replace(tzinfo=None)
    return not (open_t <= local_t < close_t)
