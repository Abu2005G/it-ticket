"""Synthetic, labelled ticket + KB generator. Everything is tagged is_synthetic=1."""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone

from .config import get_config
from .db import jdump
from .synth_clusters import CLUSTERS, NOVEL, VAGUE

FIRST = ["Priya", "Marcus", "Elena", "Tomas", "Aisha", "Jonas", "Mei", "Carlos", "Fatima", "Liam", "Sofia", "Raj"]
LAST = ["Nair", "Webb", "Rossi", "Novak", "Khan", "Berg", "Lin", "Mendez", "Ali", "Walsh", "Costa", "Iyer"]
OPENERS = ["", "", "Hi team. ", "Hello, ", "Urgent: ", "Hi, this is {name}. "]
CLOSERS = ["", "", " Thanks, {name}", " Regards, {name}", " My laptop is {host}.", " I am on {ip}.", " Contact me on {phone} or {email}."]
ENVS = ["prod"] * 7 + ["test"] * 2 + ["dev"]
PRIO = ["P1", "P2", "P3", "P4"]
EXTRA_KB = ["Quick fix", "Root causes", "Verification and prevention", "Escalation notes"]


def _t(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _fill(s: str, c: dict, rng: random.Random) -> str:
    return s.replace("{app}", c["application"]).replace("{code}", rng.choice(c["codes"]))


def _person(rng):
    n = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    return {"name": n, "email": f"{n.split()[0].lower()}.{n.split()[1].lower()}@acme-example.com",
            "host": f"LAP-{rng.randint(1000, 9999)}-{rng.choice('ABCDEF')}", "ip": f"10.{rng.randint(1, 250)}.{rng.randint(1, 250)}.{rng.randint(2, 250)}",
            "phone": f"555-{rng.randint(200, 999)}-{rng.randint(1000, 9999)}"}


IMPACT = {
    "P1": ["Production is down for many users.", "Whole team is blocked and customers are affected.", "This is a critical outage affecting the entire department."],
    "P2": ["Several users are affected and there is no workaround.", "A major function is unusable for our group.", "This is blocking month-end work for multiple people."],
    "P3": ["Only I am affected and I have a workaround for now.", "It is annoying but I can still work partly.", "One user affected."],
    "P4": ["Not urgent, whenever you have time.", "Low impact, just a nice-to-have.", "No rush on this."],
}


def make_ticket(c: dict, rng: random.Random) -> dict:
    p = _person(rng)
    title = _fill(rng.choice(c["titles"]), c, rng)
    syms = rng.sample(c["symptoms"], k=rng.choice([1, 2]))
    body = rng.choice(OPENERS) + " ".join(_fill(s, c, rng) for s in syms) + " " + " ".join(rng.sample(c["tried"], k=rng.choice([1, 2])))
    body += rng.choice(CLOSERS)
    body = body.format(**p).replace("{name}", p["name"]).strip()
    prio = rng.choices(PRIO, weights=[w + 0.01 for w in c["prio"]])[0]
    cue = prio if rng.random() < 0.85 else rng.choice(PRIO)  # impact wording is a noisy signal of priority
    body = body.rstrip() + " " + rng.choice(IMPACT[cue])
    return {"title": title, "description": body, "priority": prio, "fix": rng.choice(c["fixes"])}


def generate(n: int = 2000, n_open: int = 60, seed: int = 7) -> dict:
    rng = random.Random(seed)
    cfg = get_config()
    start, end = datetime(2025, 1, 1, tzinfo=timezone.utc), datetime(2026, 11, 25, tzinfo=timezone.utc)
    span = (end - start).total_seconds()
    times = sorted(start + timedelta(seconds=rng.random() * span) for _ in range(n))
    tickets = []
    hours = {"P1": 2, "P2": 6, "P3": 20, "P4": 48}
    for i, ts in enumerate(times):
        c = rng.choice(CLUSTERS)
        t = make_ticket(c, rng)
        res_h = max(0.2, rng.lognormvariate(0, 0.6) * hours[t["priority"]])
        split = "train" if i < n * 0.70 else "val" if i < n * 0.85 else "test"
        tickets.append(dict(
            id=f"T-{10000 + i}", title=t["title"], description=t["description"], symptoms="", error_codes="",
            application=c["application"], affected_service=c["service"], environment=rng.choice(ENVS),
            category=c["category"], subcategory=c["subcategory"], priority=t["priority"], intent=c["intent"],
            status="resolved", assignment_group=cfg["assignment_groups"][c["category"]],
            access_level=rng.choices([1, 2, 3], weights=[89, 8, 3])[0], resolution_notes=t["fix"],
            created_at=_t(ts), recommended_at=None, resolved_at=_t(ts + timedelta(hours=res_h)),
            handled_with_assistant=0, is_synthetic=1, cluster_id=c["id"], split=split))
    # open tickets in the last two weeks (targets for duplicate detection)
    o_start = datetime(2026, 11, 26, tzinfo=timezone.utc)
    for j in range(n_open):
        c = rng.choice(CLUSTERS)
        t = make_ticket(c, rng)
        ts = o_start + timedelta(hours=rng.random() * 24 * 13)
        tickets.append(dict(
            id=f"T-{10000 + n + j}", title=t["title"], description=t["description"], symptoms="", error_codes="",
            application=c["application"], affected_service=c["service"], environment=rng.choice(ENVS),
            category=c["category"], subcategory=c["subcategory"], priority=t["priority"], intent=c["intent"],
            status="open", assignment_group=cfg["assignment_groups"][c["category"]], access_level=1, resolution_notes=None,
            created_at=_t(ts), recommended_at=None, resolved_at=None, handled_with_assistant=0, is_synthetic=1,
            cluster_id=c["id"], split="open"))

    kb, k = [], 100
    for c in CLUSTERS:
        codes = ", ".join(c["codes"])
        for idx, heading in enumerate(EXTRA_KB):
            k += 1
            if idx == 0:
                sec = f"## Resolution\n{c['fixes'][0]}"
            elif idx == 1:
                sec = f"## Cause and fix\n{c['fixes'][1]}\n\n## Related checks\nConfirm the affected service ({c['service']}) is healthy before changing the client."
            elif idx == 2:
                sec = f"## Steps\n1. {c['fixes'][0]}\n2. {c['fixes'][1]}\n\n## Verification\nAsk the user to repeat the failing action in {c['application']} and confirm the error is gone."
            else:
                sec = (f"## When to escalate\nIf none of the fixes work, route to {cfg['assignment_groups'][c['category']]} with the error codes and a log extract.\n\n"
                       f"## Known fixes\n{c['fixes'][0]} Alternatively: {c['fixes'][1]}")
            approved = 0 if k % 8 == 0 else 1
            if not approved:
                sec = "## Resolution\nDRAFT, unverified: reinstall the operating system and restore from backup."
            body = (f"# {c['application']}: {heading} for {c['titles'][0].replace('{app}', c['application'])}\n\n"
                    f"## Symptoms\n{c['symptoms'][0].replace('{code}', c['codes'][0])} Typical codes: {codes}.\n\n{sec}")
            kb.append(dict(id=f"KB-{k}", title=f"{c['application']}: {heading} ({c['subcategory'].replace('_', ' ')})", body=body,
                           application=c["application"], category=c["category"], approved=approved,
                           owner=cfg["assignment_groups"][c["category"]], updated_at="2026-06-01T00:00:00Z",
                           access_level=1 if rng.random() < 0.93 else 2, cluster_id=c["id"], is_synthetic=1))

    lowband = []
    for _ in range(30):
        lowband.append({"kind": "vague", "title": rng.choice(VAGUE), "description": rng.choice(["Please help.", "", "It happened again.", "Not sure what is wrong."])})
    for i in range(30):
        lowband.append({"kind": "novel", "title": NOVEL[i % len(NOVEL)], "description": rng.choice(["It stopped working this morning.", "Nobody here knows how to fix it.", "We just installed it last week."])})
    for _ in range(20):
        a, b = rng.sample(CLUSTERS, 2)
        while a["category"] == b["category"]:
            b = rng.choice(CLUSTERS)
        lowband.append({"kind": "contradictory", "title": _fill(rng.choice(a["titles"]), a, rng),
                        "description": _fill(rng.choice(a["symptoms"]), a, rng) + " But also " + _fill(rng.choice(b["symptoms"]), b, rng).lower() + " Everything works fine though."})
    return {"tickets": tickets, "kb": kb, "lowband": lowband}


def load_into_db(con, data: dict) -> None:
    from .ingest import normalise
    for t in data["tickets"]:
        n = normalise(t["title"], t["description"])  # masks PII + derives symptoms/error codes, as at real ingestion
        t = {**t, "title": n["title"], "description": n["description"], "symptoms": n["symptoms"], "error_codes": jdump(n["error_codes"])}
        cols = ",".join(t)
        con.execute(f"INSERT OR REPLACE INTO tickets ({cols}) VALUES ({','.join('?' * len(t))})", list(t.values()))
    for a in data["kb"]:
        con.execute(f"INSERT OR REPLACE INTO kb_articles ({','.join(a)}) VALUES ({','.join('?' * len(a))})", list(a.values()))
    con.commit()


def save_lowband(data: dict, path) -> None:
    with open(path, "w") as f:
        json.dump(data["lowband"], f, indent=1)
