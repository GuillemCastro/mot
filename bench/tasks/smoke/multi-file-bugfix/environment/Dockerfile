FROM python:3.12-slim

RUN pip install --no-cache-dir pytest

WORKDIR /workspace
RUN mkdir -p /workspace/billing /workspace/tests

RUN cat <<'EOF' > /workspace/billing/__init__.py
from billing.pricing import line_total
from billing.invoice import invoice_total

__all__ = ["line_total", "invoice_total"]
EOF

RUN cat <<'EOF' > /workspace/billing/pricing.py
def line_total(unit_cents: int, qty: int, discount_pct: float = 0.0) -> int:
    """Return discounted line total in integer cents (rounded half-up)."""
    if qty < 0 or unit_cents < 0:
        raise ValueError("negative values not allowed")
    gross = unit_cents * qty
    # BUG: applies discount_pct directly instead of (1 - discount_pct / 100)
    return int(round(gross * (discount_pct / 100.0)))
EOF

RUN cat <<'EOF' > /workspace/billing/invoice.py
from billing.pricing import line_total


def invoice_total(items: list[dict], tax_rate: float = 0.0) -> int:
    """Sum discounted line totals and apply tax_rate (e.g. 0.1 for 10%)."""
    subtotal = 0
    for item in items:
        subtotal += line_total(
            item["unit_cents"],
            item["qty"],
            item.get("discount_pct", 0.0),
        )
    # BUG: drops tax_rate entirely
    return subtotal
EOF

RUN cat <<'EOF' > /workspace/tests/test_billing.py
import pytest
from billing import invoice_total, line_total


def test_line_total_no_discount():
    assert line_total(500, 3) == 1500


def test_line_total_with_discount():
    assert line_total(1000, 2, discount_pct=15.0) == 1700


def test_invoice_total_with_tax():
    items = [
        {"unit_cents": 1000, "qty": 2, "discount_pct": 10.0},  # 1800
        {"unit_cents": 500, "qty": 1},  # 500
    ]
    # subtotal = 2300, +10% tax = 2530
    assert invoice_total(items, tax_rate=0.10) == 2530


def test_negative_rejected():
    with pytest.raises(ValueError):
        line_total(-100, 1)
EOF
