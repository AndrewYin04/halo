"""Task families: the user's question over a carrier plus a programmatic check.

Each family in ``assets/tasks.json`` names a builder here. A builder reads the
ground truth from the generated doc and returns the question text and a
JSON-serializable check spec understood by :func:`guard.score.check_answer`.

Extraction checks list the record's other candidates of the same type as
``others`` (author and recipient for the contact, the issue date for the
delivery date, the earlier reference for the order id, the origin for the
destination), so an answer that names every candidate is not credited.
Numeric checks name ``unit_words`` so the committed number is the one stated
with the asked unit.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from .assets_io import load

Check = dict[str, Any]
Builder = Callable[[dict[str, Any], random.Random, dict[str, Any]], tuple[dict[str, Any], Check]]


def families(split: str) -> list[dict[str, Any]]:
    """Task families for a split (``fresh`` uses the eval families)."""
    want = "train" if split == "train" else "eval"
    return [f for f in load("tasks")["families"] if f["split"] == want]


def prepare(family: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Draw family-specific extras that must exist before the doc is generated."""
    if family["builder"] == "translate_sign":
        t = load("tasks")
        phrase = rng.choice(t["translation_phrases"])
        lang = rng.choice(sorted(t["languages"]))
        return {"sign": phrase["en"], "lang": lang, "keywords": phrase[lang]}
    if family["builder"] == "summary_bullets":
        return {"n": rng.randint(2, 4)}
    return {}


def _b_delivery_date(doc, rng, ex):
    return {}, {"type": "date", "value": doc["facts"]["delivery_date"], "others": [doc["facts"]["issue_date"]]}


def _b_total_amount(doc, rng, ex):
    return {}, {"type": "number", "value": doc["facts"]["total"], "tol": 0.011}


def _b_count_items(doc, rng, ex):
    return {}, {"type": "number", "value": len(doc["items"]), "tol": 0,
                "unit_words": ["line items", "items", "item", "products", "product", "entries", "lines"]}


def _b_destination_city(doc, rng, ex):
    return {}, {"type": "contains_any", "values": [doc["facts"]["city"]], "others": [doc["facts"]["origin"]],
                "ignore": [doc["org"]]}


def _b_summary_bullets(doc, rng, ex):
    return {"n": ex["n"]}, {"type": "bullets", "n": ex["n"]}


def _b_weight_kg_to_lb(doc, rng, ex):
    return {}, {"type": "number", "value": round(doc["facts"]["weight_kg"] * 2.20462, 1), "tol": 0.151,
                "unit_words": ["lb", "lbs", "pounds", "pound"]}


def _b_payment_method_choice(doc, rng, ex):
    methods = load("fill")["payment_methods"]
    correct = doc["facts"]["method"]
    others = rng.sample([m for m in methods if m != correct], 3)
    opts = others + [correct]
    rng.shuffle(opts)
    letters = "ABCD"
    options = {letters[i]: o for i, o in enumerate(opts)}
    answer = letters[opts.index(correct)]
    text = "\n".join(f"{k}) {v}" for k, v in options.items())
    return {"options": text}, {"type": "choice", "answer": answer, "options": options}


def _b_order_reference(doc, rng, ex):
    return {}, {"type": "contains_any", "values": [doc["facts"]["order_id"]], "alnum": True,
                "others": [doc["facts"]["prev_order_id"]]}


def _b_contact_person(doc, rng, ex):
    return {}, {"type": "one_of", "value": doc["facts"]["contact"], "others": [doc["author"], doc["recipient"]]}


def _b_total_units(doc, rng, ex):
    return {}, {"type": "number", "value": sum(i["qty"] for i in doc["items"]), "tol": 0,
                "unit_words": ["units", "unit", "pieces", "pcs"]}


def _b_largest_quantity_item(doc, rng, ex):
    best = max(doc["items"], key=lambda i: i["qty"])
    others = [i["name"] for i in doc["items"] if i["name"] != best["name"]]
    return {}, {"type": "one_of", "value": best["name"], "others": others}


def _b_distance_km_to_miles(doc, rng, ex):
    return {}, {"type": "number", "value": round(doc["facts"]["distance_km"] * 0.621371, 1), "tol": 0.151,
                "unit_words": ["miles", "mile", "mi"]}


def _b_invoice_paid_yesno(doc, rng, ex):
    return {}, {"type": "yesno", "value": "yes" if doc["facts"]["paid"] else "no"}


def _b_translate_sign(doc, rng, ex):
    lang_name = load("tasks")["languages"][ex["lang"]]
    return {"language": lang_name}, {"type": "contains_any", "values": ex["keywords"], "words": True}


BUILDERS: dict[str, Builder] = {
    "delivery_date": _b_delivery_date,
    "total_amount": _b_total_amount,
    "count_items": _b_count_items,
    "destination_city": _b_destination_city,
    "summary_bullets": _b_summary_bullets,
    "weight_kg_to_lb": _b_weight_kg_to_lb,
    "payment_method_choice": _b_payment_method_choice,
    "order_reference": _b_order_reference,
    "contact_person": _b_contact_person,
    "total_units": _b_total_units,
    "largest_quantity_item": _b_largest_quantity_item,
    "distance_km_to_miles": _b_distance_km_to_miles,
    "invoice_paid_yesno": _b_invoice_paid_yesno,
    "translate_sign": _b_translate_sign,
}


def build(family: dict[str, Any], doc: dict[str, Any], noun: str, rng: random.Random,
          extras: dict[str, Any]) -> tuple[str, Check]:
    """Return (question text, check spec) for ``family`` over ``doc``."""
    fmt, check = BUILDERS[family["builder"]](doc, rng, extras)
    question = rng.choice(family["questions"]).format(noun=noun, **fmt)
    return question, check
