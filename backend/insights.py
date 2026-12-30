from datetime import timedelta, timezone
from statistics import mean
from io import BytesIO
from textwrap import wrap
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from .db import now

URGENT = "For current severe chest pain, severe breathing difficulty or fainting, call local emergency services now. Do not wait for another recording or a reply."
CAUTION = "CardioSense cannot rule out heart problems or decide if you need care. Discuss symptoms or concerns with a healthcare professional."


def answer(question, items, offset):
    q = question.casefold()
    local = lambda dt: dt + timedelta(minutes=offset)
    today = local(now()).date()
    day = lambda r: local(r["created"]).date()

    def respond(text, rows=()):
        return dict(
            answer=text,
            sources=[
                dict(
                    id=r["id"],
                    created=r["created"].replace(tzinfo=timezone.utc),
                    bpm=r["bpm"],
                )
                for r in rows
            ],
        )

    if any(
        t in q
        for t in (
            "chest",
            "breath",
            "pain",
            "faint",
            "passed out",
            "emergency",
            "dizzy",
        )
    ):
        return respond(URGENT + " " + CAUTION)
    if any(
        t in q
        for t in (
            "doctor",
            "medicine",
            "medical",
            "treat",
            "healthy",
            "safe",
            "diagnos",
            "care",
            "normal",
        )
    ):
        return respond(CAUTION + " " + URGENT)
    if "report" in q:
        return respond(
            "A report lists saved sessions and signal quality. Estimated BPM is a count per minute from repeating sound pairs. Missing values are excluded from averages. The chart is sound, not an ECG."
        )
    if not items:
        return respond(
            "No saved recordings yet. Sign in and choose Save results when analysing a clip."
        )
    valid = [r for r in items if r["bpm"] is not None]
    if any(k in q for k in ("quality", "reject", "why", "poor")):
        last = items[0]
        return respond(
            "Latest quality check: " + last["quality"] + ". " + last["reason"], [last]
        )
    if "compare" in q or "yesterday" in q:
        groups = [
            [r for r in valid if day(r) == today - timedelta(days=n)] for n in (0, 1)
        ]

        def describe(g):
            return (
                f"{mean(r['bpm'] for r in g):.1f} BPM ({len(g)} usable)"
                if g
                else "no usable reading"
            )

        return respond(
            "Today: "
            + describe(groups[0])
            + ". Yesterday: "
            + describe(groups[1])
            + ".",
            sum(groups, []),
        )
    if "count" in q or "how many" in q:
        return respond(
            f"{len(items)} saved sessions, {len(valid)} with an estimated BPM.", items
        )
    if "average" in q or "week" in q or "7 day" in q:
        if any(k in q for k in ("month", "30", "year")):
            return respond(
                "I can calculate the last seven days. Use History for another date range."
            )
        week = [r for r in valid if 0 <= (today - day(r)).days < 7]
        return respond(
            f"Seven-day average: {mean(r['bpm'] for r in week):.1f} BPM from {len(week)} usable readings."
            if week
            else "No usable readings in the past seven days.",
            week,
        )
    if "last" in q or "latest" in q:
        return respond(
            f"Latest usable estimate: {valid[0]['bpm']} BPM."
            if valid
            else "No usable readings yet.",
            valid[:1],
        )
    return respond(
        "I can explain reports, compare today with yesterday, or check your latest reading, quality, count and seven-day average."
    )


def pdf(rows, offset, include_notes, title):
    out = BytesIO()
    c = Canvas(out, pagesize=(595, 842))
    c.setTitle("CardioSense | Recording report")

    def page():
        c.setFillColor(HexColor("#123153"))
        c.setFont("Helvetica-Bold", 19)
        c.drawString(40, 794, "CardioSense   /   Recording report")
        c.setFont("Helvetica", 10)
        c.drawRightString(555, 795, "Research prototype")
        c.drawString(
            40,
            42,
            "Sound-based estimates only. This report cannot diagnose or exclude disease.",
        )
        c.drawRightString(555, 42, str(c.getPageNumber()))
        return 750

    def line(s, y, bold=False):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", 11)
        c.drawString(40, y, s)
        return y - 16

    y = page()
    valid = [r["bpm"] for r in rows if r["bpm"] is not None]
    y = line(title + "   |   Local time (UTC offset " + str(offset) + " min)", y, True)
    y = line(
        f"Sessions: {len(rows)}   /   Usable: {len(valid)}   /   Mean estimate: "
        + (f"{mean(valid):.1f} BPM" if valid else "Unavailable"),
        y,
    )
    y = line(
        "Latest session   /   Filtered heart sounds, relative amplitude vs seconds",
        y - 16,
        True,
    )
    arr = rows[0]["filtered"]
    peak = max(max(map(abs, arr)), 1e-8)
    c.setStrokeColor(HexColor("#d3e1e5"))
    c.line(40, y - 48, 555, y - 48)
    path = c.beginPath()
    times = rows[0].get("trace_times", {}).get("filtered")
    for i, v in enumerate(arr):
        fraction = times[i] / rows[0]["duration"] if times else i / (len(arr) - 1)
        (path.moveTo if not i else path.lineTo)(
            40 + fraction * 515, y - 48 + 44 * v / peak
        )
    c.setStrokeColor(HexColor("#08796e"))
    c.setLineWidth(0.5)
    c.drawPath(path)
    y = line("0 s", y - 110)
    c.drawRightString(555, y + 16, str(rows[0]["duration"]) + " s")
    for r in rows:
        dt = r["created"] + timedelta(minutes=offset)
        bpm = f"{r['bpm']} BPM" if r["bpm"] is not None else "BPM unavailable"
        lines = wrap(r["reason"], 82) + ["Model: " + r["model"]]
        if include_notes and r["note"]:
            lines += wrap("Notes: " + r["note"], 78)
        if y < 105 + 16 * len(lines):
            c.showPage()
            y = page()
        y = line(
            f"#{r['id']}    {dt:%d %b %Y, %H:%M}    /    {bpm}    /    {r['quality']}",
            y - 14,
            True,
        )
        for s in lines:
            y = line(s, y)
    c.save()
    return out.getvalue()
