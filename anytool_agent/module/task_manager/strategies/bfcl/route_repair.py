"""
anytool_agent/module/task_manager/strategies/bfcl/route_repair.py
BFCL route repair utilities.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple, Any

# ── City ↔ airport code (verbatim from travel_booking.get_nearest_airport_by_city) ──
CITY_TO_CODE: Dict[str, str] = {
    "Rivermist": "RMS", "Stonebrook": "SBK", "Maplecrest": "MPC", "Silverpine": "SVP",
    "Shadowridge": "SHD", "London": "LHR", "Paris": "CDG", "Sunset Valley": "SSV",
    "Oakendale": "OKD", "Willowbend": "WLB", "Crescent Hollow": "CRH", "Autumnville": "ATV",
    "Pinehaven": "PHV", "Greenfield": "GFD", "San Francisco": "SFO", "Los Angeles": "LAX",
    "New York": "JFK", "Chicago": "ORD", "Boston": "BOS", "Beijing": "PEK",
    "Hong Kong": "HKG", "Rome": "CIA", "Tokyo": "HND",
}
CODE_TO_CITY: Dict[str, str] = {v: k for k, v in CITY_TO_CODE.items()}

# VehicleControl zipcodes the LLM sometimes leaks into travel_from/to. Map zip -> the
# airport code of that city so a zipcode leak becomes a valid airport code.
_ZIP_TO_CITY = {
    "94016": "San Francisco", "83214": "Rivermist", "74532": "Stonebrook",
    "56108": "Maplecrest", "62947": "Silverpine", "71354": "Shadowridge",
    "83462": "Sunset Valley", "47329": "Oakendale", "52013": "Willowbend",
    "69238": "Crescent Hollow", "51479": "Autumnville",
}
ZIP_TO_CODE = {z: CITY_TO_CODE[c] for z, c in _ZIP_TO_CITY.items() if c in CITY_TO_CODE}


def _load_base_costs() -> set:
    """Extract the directional (from,to) route set from the live sandbox source.

    Falls back to a hard-coded snapshot if the source cannot be located (so the
    repair still works in environments where the gorilla tree is elsewhere)."""
    candidates = []
    env_root = os.environ.get("BFCL_GORILLA_ROOT", "").strip()
    if env_root:
        candidates.append(os.path.join(
            env_root, "bfcl_eval/eval_checker/multi_turn_eval/func_source_code/travel_booking.py"))
    # walk up from this file to find env_service/.../travel_booking.py
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        here = os.path.dirname(here)
        cand = os.path.join(
            here,
            "env_service/environments/bfcl/gorilla-main/berkeley-function-call-leaderboard/"
            "bfcl_eval/eval_checker/multi_turn_eval/func_source_code/travel_booking.py")
        candidates.append(cand)
    for path in candidates:
        try:
            if path and os.path.isfile(path):
                src = open(path, encoding="utf-8").read()
                m = re.search(r"base_costs[^=]*=\s*(\{.*?\n\s{8}\})", src, re.DOTALL)
                if m:
                    pairs = set(re.findall(r'\("([A-Z]{3})",\s*"([A-Z]{3})"\)', m.group(1)))
                    if pairs:
                        return pairs
        except OSError:
            continue
    return set(_FALLBACK_ROUTES)


# Snapshot of valid one-way routes between *named* cities (subset sufficient for repair).
# Used only if the live source cannot be read.
_FALLBACK_ROUTES = [
    ("SFO", "LAX"), ("LAX", "SFO"), ("SFO", "JFK"), ("JFK", "LAX"), ("LAX", "JFK"),
    ("SFO", "ORD"), ("LAX", "ORD"), ("SFO", "BOS"), ("LAX", "BOS"), ("JFK", "BOS"),
    ("JFK", "ORD"), ("ORD", "LAX"), ("ORD", "BOS"), ("SFO", "RMS"), ("LAX", "RMS"),
    ("JFK", "RMS"), ("RMS", "LAX"), ("RMS", "JFK"), ("RMS", "BOS"), ("BOS", "RMS"),
    ("ORD", "RMS"), ("CRH", "JFK"), ("JFK", "CRH"), ("SFO", "CRH"), ("CRH", "SFO"),
    ("LAX", "OKD"), ("OKD", "LAX"),
]

BASE_COSTS = _load_base_costs()

# Round-trip-safe named-city pairs (both directions exist) — preferred repair targets.
ROUND_TRIP_SAFE: List[Tuple[str, str]] = [
    (a, b) for a in CODE_TO_CITY for b in CODE_TO_CITY
    if a < b and (a, b) in BASE_COSTS and (b, a) in BASE_COSTS
]

# Map of origin -> list of valid named-city destinations (for one-way repair).
_VALID_DEST: Dict[str, List[str]] = {}
for _a, _b in BASE_COSTS:
    if _a in CODE_TO_CITY and _b in CODE_TO_CITY:
        _VALID_DEST.setdefault(_a, []).append(_b)

# Default safe pair when nothing else works (SFO<->LAX is round-trip safe & familiar).
_DEFAULT_PAIR = ("SFO", "LAX")

_FLIGHT_FN = ("get_flight_cost", "book_flight")


def _is_valid_route(a: str, b: str) -> bool:
    return (a, b) in BASE_COSTS


def _best_dest_for(origin: str, want_round_trip: bool, avoid: Optional[set] = None) -> Optional[str]:
    """Pick a valid, named destination for `origin`, preferring round-trip-safe ones."""
    avoid = avoid or set()
    dests = [d for d in _VALID_DEST.get(origin, []) if d != origin and d not in avoid]
    if not dests:
        return None
    if want_round_trip:
        rt = [d for d in dests if (d, origin) in BASE_COSTS]
        # prefer well-known hub cities for readability
        for hub in ("LAX", "SFO", "JFK", "ORD", "BOS", "RMS"):
            if hub in rt:
                return hub
        if rt:
            return rt[0]
    for hub in ("LAX", "SFO", "JFK", "ORD", "BOS", "RMS"):
        if hub in dests:
            return hub
    return dests[0]


def _choose_repair(origin: str, dest: str, want_round_trip: bool) -> Tuple[str, str]:
    """Return a valid (origin, dest) close to the LLM's intent.

    Keep origin if it has any valid named destination; else keep dest as a target and
    pick a valid origin into it; else fall back to a round-trip-safe pair."""
    o_ok = origin in CODE_TO_CITY and origin in _VALID_DEST
    d_ok = dest in CODE_TO_CITY
    if o_ok:
        nd = _best_dest_for(origin, want_round_trip, avoid={origin})
        if nd:
            return origin, nd
    if d_ok:
        # find a valid origin that flies to dest
        origins = [o for o in _VALID_DEST if dest in _VALID_DEST[o] and o != dest]
        if want_round_trip:
            origins = [o for o in origins if (dest, o) in BASE_COSTS] or origins
        for hub in ("SFO", "LAX", "JFK", "ORD", "RMS"):
            if hub in origins:
                return hub, dest
        if origins:
            return origins[0], dest
    # both unusable
    if want_round_trip and ROUND_TRIP_SAFE:
        a, b = ROUND_TRIP_SAFE[0]
        return a, b
    return _DEFAULT_PAIR


def _extract_routes(calls: List[str]) -> List[Tuple[str, str]]:
    out = []
    for c in calls:
        if not isinstance(c, str):
            continue
        if not any(fn in c for fn in _FLIGHT_FN):
            continue
        m = re.search(r"travel_from=['\"]([A-Za-z]{2,3})['\"].*?travel_to=['\"]([A-Za-z]{2,3})['\"]", c)
        if m:
            out.append((m.group(1).upper(), m.group(2).upper()))
    return out


def repair_travel(task_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Repair invalid TravelAPI routes/codes in expected_tool_calls + question.

    Returns (task_data, notes). Mutates a shallow copy of the relevant fields.
    No-op (empty notes) when every route is already valid.
    """
    notes: List[str] = []
    inv = task_data.get("involved_classes") or list((task_data.get("initial_config") or {}).keys())
    if "TravelAPI" not in [str(x) for x in inv]:
        return task_data, notes

    etc = task_data.get("expected_tool_calls")
    if not isinstance(etc, list):
        return task_data, notes

    # -2) Quote BARE airport codes: the LLM sometimes emits travel_from=RMS (unquoted),
    #     which the sandbox eval()s as a Python name → "name 'RMS' is not defined". Wrap
    #     any unquoted 3-letter all-caps code in travel_from/to (skip $PREV_RESULT).
    def _quote_bare(call: str) -> str:
        return re.sub(r"\b(travel_from|travel_to)=([A-Z]{3})\b(?![='\"])",
                      r"\1='\2'", call)
    _q = [[_quote_bare(c) if isinstance(c, str) else c for c in turn]
          if isinstance(turn, list) else turn for turn in etc]
    if _q != etc:
        etc = _q
        task_data["expected_tool_calls"] = etc
        notes.append("quoted bare airport codes")

    # -1) Concretize $PREV_RESULT airport placeholders in flight calls.
    #     The dominant *post-route-fix* failure is the resolver's double-resolve bug:
    #     get_flight_cost(travel_from=$PREV_RESULT, travel_to=$PREV_RESULT) preceded by
    #     TWO get_nearest_airport_by_city calls — BOTH placeholders resolve to the SAME
    #     (newest) lookup, yielding e.g. ORD->ORD ("No available route"). We replay the
    #     city lookups deterministically (city->code is known) and substitute the two
    #     most-recent distinct codes, in order, so from/to are concrete and correct.
    pending_codes: List[str] = []   # codes produced by get_nearest_airport_by_city, in order
    changed_prev = False
    new_etc0 = []
    for turn in etc:
        if not isinstance(turn, list):
            new_etc0.append(turn); continue
        new_turn = []
        for c in turn:
            if not isinstance(c, str):
                new_turn.append(c); continue
            mloc = re.search(r"get_nearest_airport_by_city\(location=['\"]([^'\"]+)['\"]\)", c)
            if mloc:
                code = CITY_TO_CODE.get(mloc.group(1))
                if code:
                    pending_codes.append(code)
                new_turn.append(c); continue
            if any(fn in c for fn in _FLIGHT_FN) and "$PREV_RESULT" in c:
                # fill travel_from then travel_to from the two most-recent codes (in order)
                avail = pending_codes[-2:] if len(pending_codes) >= 2 else pending_codes[:]
                it = iter(avail)
                def _fill(m, _it=it):
                    key = m.group(1)
                    try:
                        code = next(_it)
                    except StopIteration:
                        return m.group(0)
                    return f"{key}='{code}'"
                c2 = re.sub(r"(travel_from|travel_to)=\$PREV_RESULT(?:\[\d+\]|_\d+)?", _fill, c)
                if c2 != c:
                    changed_prev = True
                new_turn.append(c2); continue
            new_turn.append(c)
        new_etc0.append(new_turn)
    if changed_prev:
        etc = new_etc0
        task_data["expected_tool_calls"] = etc
        notes.append("concretized $PREV_RESULT airports")

    flat = [c for turn in etc if isinstance(turn, list) for c in turn if isinstance(c, str)]

    # 0) Canonicalize INVENTED codes AND zipcode leaks in travel_from/to.
    #    - Invented alpha codes (STB/STK/SVL/AVL) → correct airport code from named city.
    #    - Zipcode strings (74532, 83214, ...) → airport code via ZIP_TO_CODE.
    named_locs = [m.group(1) for c in flat
                  for m in [re.search(r"location=['\"]([^'\"]+)['\"]", c)] if m]
    valid_codes = set(CODE_TO_CITY)
    invented: Dict[str, str] = {}  # bad_token -> good_code
    for c in flat:
        for m in re.finditer(r"travel_(?:from|to)=['\"]([^'\"]+)['\"]", c):
            tok = m.group(1).strip()
            # skip valid codes and $PREV_RESULT placeholders
            if tok.upper() in valid_codes or tok.startswith("$"):
                continue
            if tok in invented:
                continue
            # zipcode leak
            if tok.isdigit() and tok in ZIP_TO_CODE:
                invented[tok] = ZIP_TO_CODE[tok]
                continue
            # invented alpha code
            code = tok.upper()
            if len(code) in (2, 3) and code.isalpha():
                cand = None
                for loc in named_locs:
                    rc = CITY_TO_CODE.get(loc)
                    if rc and (rc[0] == code[0] or loc[:2].upper() == code[:2]):
                        cand = rc
                        break
                if cand is None and named_locs:
                    cand = CITY_TO_CODE.get(named_locs[0])
                if cand:
                    invented[code] = cand
    if invented:
        def _fix_invented(call: str) -> str:
            def _sub(m):
                key, tok = m.group(1), m.group(2)
                repl = invented.get(tok) or invented.get(tok.upper()) or tok
                return f"{key}='{repl}'"
            return re.sub(r"\b(travel_from|travel_to)=['\"]([^'\"]+)['\"]", _sub, call)
        etc = [[_fix_invented(c) if isinstance(c, str) else c for c in turn]
               if isinstance(turn, list) else turn for turn in etc]
        task_data["expected_tool_calls"] = etc
        flat = [c for turn in etc if isinstance(turn, list) for c in turn if isinstance(c, str)]
        notes.append(f"invented codes fixed: {invented}")

    routes = _extract_routes(flat)

    # 1) Build a global code-remap from any invalid route encountered.
    code_remap: Dict[str, str] = {}   # old code -> new code (applied everywhere)
    # detect whether task does a round trip on any city pair
    route_set = set(routes)
    # self-loop calls (travel_from == travel_to) can't be fixed via a single global code
    # remap (one key, two targets); fix those directly on the call strings instead.
    self_loops = {o for (o, d) in routes if o == d}
    for (o, d) in routes:
        if o == d:
            continue  # handled by per-call self-loop repair below
        want_rt = (d, o) in route_set  # the reverse appears too → round trip intended
        oo = code_remap.get(o, o)
        dd = code_remap.get(d, d)
        if _is_valid_route(oo, dd):
            continue
        no, nd = _choose_repair(oo, dd, want_rt)
        if no != oo:
            code_remap[o] = no
        if nd != dd:
            code_remap[d] = nd
        notes.append(f"route {o}->{d} => {code_remap.get(o, o)}->{code_remap.get(d, d)}")

    # Per-call self-loop repair: rewrite travel_to to a valid distinct destination.
    if self_loops:
        def _fix_self_loop(call: str) -> str:
            m = re.search(r"travel_from=['\"]([A-Za-z]{3})['\"].*?travel_to=['\"]([A-Za-z]{3})['\"]", call)
            if not m:
                return call
            o, d = m.group(1).upper(), m.group(2).upper()
            if o != d:
                return call
            nd = _best_dest_for(code_remap.get(o, o), want_round_trip=False, avoid={o})
            if not nd:
                # origin itself unusable → use a safe pair
                return re.sub(r"(travel_from=)['\"][A-Za-z]{3}['\"]",
                              rf"\1'{_DEFAULT_PAIR[0]}'",
                              re.sub(r"(travel_to=)['\"][A-Za-z]{3}['\"]",
                                     rf"\1'{_DEFAULT_PAIR[1]}'", call))
            return re.sub(r"(travel_to=)['\"][A-Za-z]{3}['\"]", rf"\1'{nd}'", call)
        etc = [[_fix_self_loop(c) if isinstance(c, str) else c for c in turn]
               if isinstance(turn, list) else turn for turn in etc]
        task_data["expected_tool_calls"] = etc
        notes.append(f"self-loop routes fixed: {sorted(self_loops)}")

    if not code_remap:
        return task_data, notes

    # 3) Apply code_remap to every flight-related call argument (codes only).
    def _fix_codes_in_call(call: str) -> str:
        def _sub(m):
            key, code = m.group(1), m.group(2).upper()
            new = code_remap.get(code, code)
            return f"{key}='{new}'"
        return re.sub(r"\b(travel_from|travel_to)=['\"]([A-Za-z]{2,3})['\"]", _sub, call)

    new_etc = []
    for turn in etc:
        if isinstance(turn, list):
            new_etc.append([_fix_codes_in_call(c) if isinstance(c, str) else c for c in turn])
        else:
            new_etc.append(turn)
    task_data["expected_tool_calls"] = new_etc

    # 4) Fix get_nearest_airport_by_city(location=...) so the lookup yields the new code,
    #    and collect city-name substitutions for the question text.
    city_sub: Dict[str, str] = {}   # old city name -> new city name
    for old_code, new_code in code_remap.items():
        old_city = CODE_TO_CITY.get(old_code)
        new_city = CODE_TO_CITY.get(new_code)
        if old_city and new_city and old_city != new_city:
            city_sub[old_city] = new_city

    if city_sub:
        def _fix_loc(call: str) -> str:
            def _sub(m):
                loc = m.group(1)
                return f"location='{city_sub.get(loc, loc)}'"
            return re.sub(r"location=['\"]([^'\"]+)['\"]", _sub, call)
        task_data["expected_tool_calls"] = [
            [_fix_loc(c) if isinstance(c, str) else c for c in turn] if isinstance(turn, list) else turn
            for turn in task_data["expected_tool_calls"]
        ]

        # 5) Rewrite city names in the question text (whole-word, longest first).
        q = task_data.get("question")
        if isinstance(q, list):
            ordered = sorted(city_sub.items(), key=lambda kv: -len(kv[0]))
            def _rewrite(text: str) -> str:
                for old, new in ordered:
                    text = re.sub(rf"\b{re.escape(old)}\b", new, text)
                return text
            new_q = []
            for turn in q:
                if isinstance(turn, list) and turn and isinstance(turn[0], dict) and "content" in turn[0]:
                    nt = dict(turn[0]); nt["content"] = _rewrite(str(nt["content"]))
                    new_q.append([nt] + list(turn[1:]))
                else:
                    new_q.append(turn)
            task_data["question"] = new_q

    return task_data, notes


# Travel calls that consume a booking_id created by a prior book_flight.
# (get_booking_history takes no booking_id; get_booking_details is not a real function.)
_BOOKING_DEP_FNS = ("purchase_insurance", "cancel_booking", "retrieve_invoice")


def repair_travel_booking_chain(task_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Fix booking-dependent Travel calls that omit a valid booking_id.

    The LLM frequently calls retrieve_invoice/purchase_insurance/cancel_booking/
    get_booking_details WITHOUT booking_id (or with a hardcoded one), → "Booking not
    found". When a book_flight precedes the call in the GT, chain its dynamic id by
    injecting/replacing booking_id=$PREV_RESULT. Calls with no preceding book_flight
    are left as-is (the dry-run will still reject them — those are genuinely bad tasks).
    """
    notes: List[str] = []
    inv = task_data.get("involved_classes") or list((task_data.get("initial_config") or {}).keys())
    if "TravelAPI" not in [str(x) for x in inv]:
        return task_data, notes
    etc = task_data.get("expected_tool_calls")
    if not isinstance(etc, list):
        return task_data, notes

    booked = False
    registered = False  # a register_credit_card produced a dynamic card_id
    has_cfg_card = bool((task_data.get("initial_config") or {}).get("TravelAPI", {}).get("credit_card_list"))
    changed = False
    new_etc = []
    for turn in etc:
        if not isinstance(turn, list):
            new_etc.append(turn); continue
        new_turn = []
        for c in turn:
            if isinstance(c, str):
                if "register_credit_card(" in c:
                    registered = True
                if "book_flight(" in c:
                    # If the only card came from register_credit_card (no config card),
                    # the book's card_id MUST chain that dynamic id, not a hardcoded number.
                    if registered and not has_cfg_card:
                        m = re.search(r"card_id\s*=\s*([^,)\s]+)", c)
                        if m and "$PREV_RESULT" not in m.group(1):
                            c = re.sub(r"card_id\s*=\s*[^,)\s]+", "card_id=$PREV_RESULT.card_id", c, count=1)
                            changed = True
                    booked = True
                elif booked and any(fn + "(" in c for fn in _BOOKING_DEP_FNS):
                    m = re.search(r"booking_id\s*=\s*([^,)\s]+)", c)
                    if m is None:
                        # inject booking_id=$PREV_RESULT right after the open paren
                        c2 = re.sub(r"(\w+)\(", r"\1(booking_id=$PREV_RESULT, ", c, count=1)
                        if c2 != c:
                            c = c2; changed = True
                    else:
                        val = m.group(1).strip()
                        # replace hardcoded/None booking_id with the chained placeholder
                        if "$PREV_RESULT" not in val:
                            c = re.sub(r"booking_id\s*=\s*[^,)\s]+", "booking_id=$PREV_RESULT", c, count=1)
                            changed = True
            new_turn.append(c)
        new_etc.append(new_turn)
    if changed:
        task_data["expected_tool_calls"] = new_etc
        notes.append("chained booking_id/card_id for dependent calls")
    return task_data, notes


def repair_travel_config(task_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Snap TravelAPI GT credentials (access_token, card_id) to values from initial_config.

    The LLM in fixed-config mode frequently invents card_ids or access tokens not
    present in the harvested config → "Card not registered" / "Invalid access token"
    dry-run failure. Also fix budget_limit=0 (booking always fails when budget=0).
    """
    notes: List[str] = []
    inv = task_data.get("involved_classes") or list((task_data.get("initial_config") or {}).keys())
    if "TravelAPI" not in [str(x) for x in inv]:
        return task_data, notes
    cfg = (task_data.get("initial_config") or {}).get("TravelAPI", {})
    if not cfg:
        return task_data, notes

    etc = task_data.get("expected_tool_calls")
    if not isinstance(etc, list):
        return task_data, notes

    # Extract real credentials from config
    real_token = cfg.get("access_token", "")
    cards = cfg.get("credit_card_list", {})
    real_card = list(cards.keys())[0] if cards else ""

    # Ensure financial feasibility so book_flight cannot fail (which cascades into
    # "Booking not found" for every downstream cancel/insure/get-booking call):
    #   env checks  balance >= budget_limit  AND  balance >= travel_cost.
    # Max single-flight cost in base_costs is 1000; raise the first card's balance and
    # lower budget_limit so both checks pass comfortably. token_expires_in must be > 0.
    budget = cfg.get("budget_limit")
    cfg_changed = False
    if budget is None or float(budget) <= 0:
        cfg["budget_limit"] = 10000.0
        cfg_changed = True
        notes.append(f"budget_limit {budget}->10000")
    if cards:
        first = list(cards.keys())[0]
        bal = cards[first].get("balance")
        need = max(float(cfg.get("budget_limit", 0) or 0), 2000.0)
        if bal is None or float(bal) < need:
            cards[first]["balance"] = max(need, 20000.0)
            cfg_changed = True
            notes.append(f"card balance {bal}->{cards[first]['balance']}")
    if cfg.get("token_expires_in", 1) in (0, None):
        cfg["token_expires_in"] = 3600
        cfg_changed = True
        notes.append("token_expires_in 0->3600")
    if cfg_changed:
        task_data.setdefault("initial_config", {})["TravelAPI"] = cfg

    if not real_token and not real_card:
        return task_data, notes

    changed = False

    def _fix_creds(call: str) -> str:
        nonlocal changed
        if "access_token=" in call and real_token:
            m = re.search(r"access_token=['\"]([^'\"]+)['\"]", call)
            if m and m.group(1) != real_token:
                call = re.sub(r"access_token=['\"][^'\"]+['\"]", f"access_token='{real_token}'", call)
                changed = True
        if "card_id=" in call and real_card:
            m = re.search(r"card_id=['\"]([^'\"]+)['\"]", call)
            if m and m.group(1) != real_card:
                call = re.sub(r"card_id=['\"][^'\"]+['\"]", f"card_id='{real_card}'", call)
                changed = True
        return call

    new_etc = [[_fix_creds(c) if isinstance(c, str) else c for c in turn]
               if isinstance(turn, list) else turn for turn in etc]
    if changed:
        task_data["expected_tool_calls"] = new_etc
        notes.append("snapped credentials to config")

        # Also fix question text: replace old token/card mentions
        q = task_data.get("question")
        if isinstance(q, list):
            new_q = []
            for turn in q:
                if isinstance(turn, list) and turn and isinstance(turn[0], dict) and "content" in turn[0]:
                    txt = str(turn[0]["content"])
                    # only rewrite if the question mentions a credential literally
                    if real_token:
                        txt = re.sub(r"(?:access[_ ]?token|access[_ ]?code)\s+['\"]?[A-Za-z0-9_]+['\"]?",
                                     f"access token '{real_token}'", txt, count=1)
                    if real_card:
                        txt = re.sub(r"(?:card[_ ]?(?:id)?|credit[_ ]card)\s+['\"]?[\w-]+['\"]?",
                                     f"card '{real_card}'", txt, count=1)
                    nt = dict(turn[0])
                    nt["content"] = txt
                    new_q.append([nt] + list(turn[1:]))
                else:
                    new_q.append(turn)
            task_data["question"] = new_q

    return task_data, notes


# ── VehicleControlAPI enum repair ────────────────────────────────────────────
# Valid enums verified from vehicle_control.py:
#   setHeadlights(mode) ∈ {on, off, auto}
#   displayCarStatus(option) ∈ {fuel, battery, doors, climate, headlights,
#                               parkingBrake, brakePedal, engine}
_HEADLIGHT_MODES = {"on", "off", "auto"}
_HEADLIGHT_FIX = {"high": "on", "low": "on", "dim": "on", "bright": "on",
                  "full": "on", "high_beam": "on", "highbeam": "on",
                  "lowbeam": "on", "low_beam": "on", "normal": "on", "default": "auto"}
_STATUS_OPTIONS = {"fuel", "battery", "doors", "climate", "headlights",
                   "parkingBrake", "brakePedal", "engine"}
_STATUS_FIX = {"navigation": "engine", "all": "engine", "tires": "fuel",
               "tire": "fuel", "tirePressure": "fuel", "speed": "engine",
               "ac": "climate", "temperature": "climate", "lights": "headlights",
               "headlight": "headlights", "door": "doors", "brake": "brakePedal",
               "parking": "parkingBrake", "parkingbrake": "parkingBrake",
               "battery_voltage": "battery", "cruise": "engine"}

# activateParkingBrake(mode) ∈ {engage, release}
_PARKBRAKE_MODES = {"engage", "release"}
_PARKBRAKE_FIX = {"on": "engage", "off": "release", "set": "engage", "activate": "engage",
                  "enable": "engage", "engaged": "engage", "release": "release",
                  "released": "release", "disable": "release", "deactivate": "release",
                  "park": "engage", "unpark": "release"}


def repair_vehicle_enums(task_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Snap invalid setHeadlights/displayCarStatus enum args to valid values.

    These are env-side enums the user never names literally, so no question rewrite is
    needed. No-op on valid/non-Vehicle tasks."""
    notes: List[str] = []
    inv = task_data.get("involved_classes") or list((task_data.get("initial_config") or {}).keys())
    if "VehicleControlAPI" not in [str(x) for x in inv]:
        return task_data, notes
    etc = task_data.get("expected_tool_calls")
    if not isinstance(etc, list):
        return task_data, notes

    def _fix(call: str) -> str:
        if "setHeadlights" in call or "set_headlights" in call:
            m = re.search(r"mode=['\"]([^'\"]+)['\"]", call)
            if m and m.group(1) not in _HEADLIGHT_MODES:
                bad = m.group(1)
                good = _HEADLIGHT_FIX.get(bad.lower(), "on")
                call = re.sub(r"(mode=)['\"][^'\"]+['\"]", rf"\1'{good}'", call, count=1)
                notes.append(f"headlight mode {bad}->{good}")
        if "displayCarStatus" in call:
            m = re.search(r"option=['\"]([^'\"]+)['\"]", call)
            if m and m.group(1) not in _STATUS_OPTIONS:
                bad = m.group(1)
                good = _STATUS_FIX.get(bad, _STATUS_FIX.get(bad.lower(), "engine"))
                call = re.sub(r"(option=)['\"][^'\"]+['\"]", rf"\1'{good}'", call, count=1)
                notes.append(f"displayCarStatus option {bad}->{good}")
        if "activateParkingBrake" in call:
            m = re.search(r"mode=['\"]([^'\"]+)['\"]", call)
            if m and m.group(1) not in _PARKBRAKE_MODES:
                bad = m.group(1)
                good = _PARKBRAKE_FIX.get(bad.lower(), "engage")
                call = re.sub(r"(mode=)['\"][^'\"]+['\"]", rf"\1'{good}'", call, count=1)
                notes.append(f"parkingBrake mode {bad}->{good}")
        return call

    new_etc = [[_fix(c) if isinstance(c, str) else c for c in turn]
               if isinstance(turn, list) else turn for turn in etc]
    if notes:
        task_data["expected_tool_calls"] = new_etc
    return task_data, notes


def repair_gfs_paths(task_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Fix GorillaFileSystem cp/mv destinations that contain a path separator.

    The sandbox rejects any '/' in cp/mv destination ("path not allowed in destination").
    The LLM writes destination='backup/report.txt' meaning "copy report.txt INTO backup".
    Repair: if destination is 'A/B' and B == basename(source), the intent is "into dir A"
    → destination='A'; otherwise it's a rename → destination=basename ('B'). Leaves valid
    (no-slash) destinations untouched. Only touches cp/mv calls.
    """
    notes: List[str] = []
    inv = task_data.get("involved_classes") or list((task_data.get("initial_config") or {}).keys())
    if "GorillaFileSystem" not in [str(x) for x in inv]:
        return task_data, notes
    etc = task_data.get("expected_tool_calls")
    if not isinstance(etc, list):
        return task_data, notes

    changed = False

    def _fix(call: str) -> str:
        nonlocal changed
        if not (call.startswith("cp(") or call.startswith("mv(") or " cp(" in call or " mv(" in call):
            if not re.match(r"\s*(cp|mv)\(", call):
                return call
        msrc = re.search(r"source=['\"]([^'\"]+)['\"]", call)
        mdst = re.search(r"destination=['\"]([^'\"]+)['\"]", call)
        if not mdst or "/" not in mdst.group(1):
            return call
        dst = mdst.group(1)
        src = msrc.group(1) if msrc else ""
        src_base = src.rstrip("/").split("/")[-1]
        head, tail = dst.rsplit("/", 1)
        # "into directory" intent: trailing segment repeats the source name
        new_dst = head.split("/")[-1] if (tail == src_base and head) else tail
        if not new_dst:
            new_dst = tail or src_base
        call2 = re.sub(r"(destination=)['\"][^'\"]+['\"]", rf"\1'{new_dst}'", call, count=1)
        if call2 != call:
            changed = True
            notes.append(f"gfs dest '{dst}'->'{new_dst}'")
        return call2

    new_etc = [[_fix(c) if isinstance(c, str) else c for c in turn]
               if isinstance(turn, list) else turn for turn in etc]
    if changed:
        task_data["expected_tool_calls"] = new_etc
    return task_data, notes


def normalize_prev_result_indexing(task_data: Dict[str, Any]) -> bool:
    """Collapse $PREV_RESULT[0]/$PREV_RESULT_0/$PREV_RESULT[1] → $PREV_RESULT.

    The resolver only understands $PREV_RESULT and $PREV_RESULT.<key>; indexed forms
    leak through as literal garbage and fail the dry-run. Two consecutive city lookups
    feeding one get_flight_cost is the common trigger; collapsing to bare $PREV_RESULT
    lets the newest-first scalar search resolve each correctly. Returns True if changed.
    """
    etc = task_data.get("expected_tool_calls")
    if not isinstance(etc, list):
        return False
    changed = False
    pat = re.compile(r"\$PREV_RESULT(?:\[\d+\]|_\d+)")
    new_etc = []
    for turn in etc:
        if isinstance(turn, list):
            nt = []
            for c in turn:
                if isinstance(c, str) and pat.search(c):
                    c = pat.sub("$PREV_RESULT", c)
                    changed = True
                nt.append(c)
            new_etc.append(nt)
        else:
            new_etc.append(turn)
    if changed:
        task_data["expected_tool_calls"] = new_etc
    return changed


def repair_task(task_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Top-level deterministic repair entry point. Safe no-op on non-Travel/clean tasks."""
    notes: List[str] = []
    if not isinstance(task_data, dict):
        return task_data, notes
    if normalize_prev_result_indexing(task_data):
        notes.append("normalized $PREV_RESULT indexing")
    task_data, rnotes = repair_travel(task_data)
    notes.extend(rnotes)
    task_data, bnotes = repair_travel_booking_chain(task_data)
    notes.extend(bnotes)
    task_data, cnotes = repair_travel_config(task_data)
    notes.extend(cnotes)
    task_data, vnotes = repair_vehicle_enums(task_data)
    notes.extend(vnotes)
    task_data, gnotes = repair_gfs_paths(task_data)
    notes.extend(gnotes)
    return task_data, notes
