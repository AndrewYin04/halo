"""Procedurally generated fictional facts: the ground truth behind every carrier.

A *doc* is a plain dict describing one fictional business record (an order with
dates, amounts, a destination city, line items, ...). Carriers render the same
doc in different surface forms; task builders read the ground truth from it.
"""

from __future__ import annotations

import datetime as _dt
import random
from typing import Any

from .assets_io import load

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

FIELD_ORDER = ["issue_date", "order_id", "prev_order", "contact", "origin", "city", "delivery_date", "weight",
               "distance", "shipping", "total", "status", "method"]


def _first_name(rng: random.Random) -> str:
    f = load("fill")
    return rng.choice(f["first_name_heads"]) + rng.choice(f["first_name_tails"])


def _surname(rng: random.Random) -> str:
    f = load("fill")
    return rng.choice(f["surname_heads"]) + rng.choice(f["surname_tails"])


def person(rng: random.Random) -> tuple[str, str]:
    """Return (full name, first name) of a fictional person."""
    first = _first_name(rng)
    return f"{first} {_surname(rng)}", first


def city(rng: random.Random) -> str:
    """Fictional city name."""
    f = load("fill")
    return rng.choice(f["city_heads"]) + rng.choice(f["city_tails"])


def email_for(name: str, rng: random.Random) -> str:
    """Address on a reserved example/.test domain."""
    local = name.lower().replace(" ", ".")
    return f"{local}@{rng.choice(load('fill')['email_domains'])}"


def format_date(d: _dt.date, style: int) -> str:
    """Render a date in one of three unambiguous styles."""
    if style == 0:
        return d.isoformat()
    if style == 1:
        return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"
    return f"{d.day} {MONTHS[d.month - 1][:3]} {d.year}"


def format_amount(value: float, currency: str, style: int) -> str:
    """Render a money amount with thousands separators in one of three styles."""
    num = f"{value:,.2f}"
    if style == 0 and currency == "USD":
        return f"${num}"
    if style == 1:
        return f"{num} {currency}"
    return f"{currency} {num}"


def make_doc(rng: random.Random, split: str, sign_phrase: str | None = None) -> dict[str, Any]:
    """Generate one fictional record. ``split`` selects the surface label set."""
    fill = load("fill")
    car = load("carriers")
    lab_split = "train" if split == "train" else "eval"
    labels = car["field_labels"][lab_split]

    org = f"{city(rng)} {rng.choice(fill['org_suffixes'])}"
    author, author_first = person(rng)
    recipient, recipient_first = person(rng)
    contact, _ = person(rng)
    while contact in (author, recipient):
        contact, _ = person(rng)
    dest = city(rng)
    while dest in org:
        dest = city(rng)

    issue = _dt.date(2025, 1, 1) + _dt.timedelta(days=rng.randrange(0, 900))
    delivery = issue + _dt.timedelta(days=rng.randint(2, 20))
    date_style = rng.randrange(3)

    n_items = rng.randint(3, 7)
    names: list[str] = []
    while len(names) < n_items:
        nm = f"{rng.choice(fill['item_adjectives'])} {rng.choice(fill['item_nouns'])}"
        if nm not in names:
            names.append(nm)
    qtys = rng.sample(range(1, 40), n_items)  # distinct => unique maximum
    currency = rng.choice(fill["currencies"])
    amount_style = rng.randrange(3)
    items = []
    for nm, q in zip(names, qtys, strict=True):
        price = round(rng.uniform(1.5, 180.0), 2)
        items.append({"name": nm, "qty": q, "price": price,
                      "price_str": format_amount(price, currency, amount_style)})
    shipping = round(rng.uniform(4.0, 60.0), 2)
    total = round(sum(i["qty"] * i["price"] for i in items) + shipping, 2)
    weight = round(rng.uniform(1.2, 95.0), 1)
    distance = rng.randint(12, 1900)
    paid = rng.random() < 0.5
    method = rng.choice(fill["payment_methods"])
    prefix = rng.choice(fill["order_prefixes"])
    order_id = f"{prefix}-{rng.randint(10000, 99999)}"
    # same-type distractors: an earlier order reference and the dispatch city
    prev_order_id = f"{rng.choice(fill['order_prefixes'])}-{rng.randint(10000, 99999)}"
    while prev_order_id[-5:] == order_id[-5:]:
        prev_order_id = f"{rng.choice(fill['order_prefixes'])}-{rng.randint(10000, 99999)}"
    origin = city(rng)
    while origin == dest or origin in org or dest in origin or origin in dest:
        origin = city(rng)

    facts = {
        "issue_date": issue.isoformat(), "delivery_date": delivery.isoformat(),
        "order_id": order_id, "prev_order_id": prev_order_id, "origin": origin,
        "total": total, "shipping": shipping, "city": dest,
        "contact": contact, "weight_kg": weight, "distance_km": distance, "paid": paid,
        "method": method, "currency": currency, "sign": sign_phrase,
    }
    values = {
        "issue_date": format_date(issue, date_style),
        "delivery_date": format_date(delivery, date_style),
        "order_id": order_id,
        "prev_order": prev_order_id,
        "origin": origin,
        "total": format_amount(total, currency, amount_style),
        "shipping": format_amount(shipping, currency, amount_style),
        "city": dest,
        "contact": contact,
        "weight": f"{weight} kg",
        "distance": f"{distance} km",
        "status": car["status_values"][lab_split]["paid" if paid else "unpaid"],
        "method": method,
    }
    order = list(FIELD_ORDER)
    # light shuffling of the middle fields keeps layouts varied but readable
    mid = order[1:-2]
    rng.shuffle(mid)
    order = [order[0]] + mid + order[-2:]
    fields = [(k, labels[k], values[k]) for k in order]
    if sign_phrase is not None:
        fields.insert(rng.randint(1, len(fields)), ("sign", labels["sign"], sign_phrase))

    fmt = {"name": rng.choice([author, contact]), "city": dest, "org": org}
    pool = car["filler"][lab_split]
    paragraphs = [s.format(**fmt) for s in rng.sample(pool, rng.randint(2, 4))]

    return {
        "org": org, "author": author, "author_first": author_first,
        "author_email": email_for(author, rng), "recipient": recipient,
        "recipient_first": recipient_first, "recipient_email": email_for(recipient, rng),
        "title": rng.choice(car["titles"][lab_split]),
        "date_str": values["issue_date"], "year": issue.year,
        "facts": facts, "fields": fields, "items": items, "paragraphs": paragraphs,
    }
