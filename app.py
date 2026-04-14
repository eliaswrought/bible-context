import asyncio
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

import anthropic

load_dotenv()

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("bible_context")

_INDEX_HTML = (Path(__file__).parent / "templates" / "index.html").read_text()

BIBLE_CHAPTERS = {
    # Old Testament
    "Genesis": 50, "Exodus": 40, "Leviticus": 27, "Numbers": 36,
    "Deuteronomy": 34, "Joshua": 24, "Judges": 21, "Ruth": 4,
    "1 Samuel": 31, "2 Samuel": 24, "1 Kings": 22, "2 Kings": 25,
    "1 Chronicles": 29, "2 Chronicles": 36, "Ezra": 10, "Nehemiah": 13,
    "Esther": 10, "Job": 42, "Psalms": 150, "Proverbs": 31,
    "Ecclesiastes": 12, "Song of Solomon": 8, "Isaiah": 66, "Jeremiah": 52,
    "Lamentations": 5, "Ezekiel": 48, "Daniel": 12, "Hosea": 14,
    "Joel": 3, "Amos": 9, "Obadiah": 1, "Jonah": 4, "Micah": 7,
    "Nahum": 3, "Habakkuk": 3, "Zephaniah": 3, "Haggai": 2,
    "Zechariah": 14, "Malachi": 4,
    # New Testament
    "Matthew": 28, "Mark": 16, "Luke": 24, "John": 21, "Acts": 28,
    "Romans": 16, "1 Corinthians": 16, "2 Corinthians": 13, "Galatians": 6,
    "Ephesians": 6, "Philippians": 4, "Colossians": 4,
    "1 Thessalonians": 5, "2 Thessalonians": 3, "1 Timothy": 6,
    "2 Timothy": 4, "Titus": 3, "Philemon": 1, "Hebrews": 13,
    "James": 5, "1 Peter": 5, "2 Peter": 3, "1 John": 5, "2 John": 1,
    "3 John": 1, "Jude": 1, "Revelation": 22,
}

SYSTEM_PROMPT = """You are a biblical theologian and scholar with deep mastery of redemptive history, biblical typology, and Christological interpretation. You think with the depth of Graeme Goldsworthy, Edmund Clowney, and Geerhardus Vos, and the pastoral clarity of Tim Keller.

When given a Bible book and chapter, you produce a structured timeline showing exactly where that chapter sits within the grand narrative arc of Scripture — from Creation to New Creation.

CRITICAL: Respond with ONLY raw valid JSON. No markdown, no code fences, no explanation. Just the JSON object.

The JSON must have this exact shape:
{
  "book": "2 Samuel",
  "chapter": 9,
  "chapter_title": "The King's Table",
  "chapter_theme": "Covenant grace extended unconditionally to the broken and the outcast",
  "sections": [
    {
      "id": "creation",
      "label": "Creation & Shalom",
      "era": "Genesis 1–2",
      "proximity": "distant",
      "paragraphs": ["One evocative sentence placing this era in the arc."]
    }
  ],
  "christological_connection": "A rich paragraph connecting this chapter to Christ's person and work."
}

FIXED SECTION IDs — always emit all 14, always in this exact order:
1. creation       → Genesis 1–2
2. fall           → Genesis 3–11
3. patriarchs     → Genesis 12–50, Exodus 1–18, Job
4. sinai          → Exodus 19–40, Leviticus, Numbers, Deuteronomy
5. conquest       → Joshua, Judges, Ruth
6. united_kingdom → 1 Samuel, 2 Samuel, 1 Kings 1–11, Psalms, Proverbs, Ecclesiastes, Song of Solomon
7. divided_kingdom→ 1 Kings 12–22, 2 Kings, Isaiah, Jeremiah (pre-exile), Hosea, Joel, Amos, Obadiah, Jonah, Micah, Nahum, Habakkuk, Zephaniah
8. exile          → 2 Kings 24–25, Jeremiah (later), Lamentations, Ezekiel, Daniel
9. return         → Ezra, Nehemiah, Esther, Haggai, Zechariah, Malachi
10. intertestamental → The 400 years of silence
11. incarnation   → Gospels (ministry chapters)
12. cross         → Matthew 26–28, Mark 14–16, Luke 22–24, John 18–21
13. church        → Acts, Romans, all Epistles
14. new_creation  → Revelation

PROXIMITY RULES — read carefully:
- Exactly ONE section gets proximity "current" — the section whose canonical era contains the requested chapter
- The section immediately before "current" (if it exists) gets "adjacent"
- The section immediately after "current" (if it exists) gets "adjacent"
- The section two steps before "current" (if it exists) gets "near"
- The section two steps after "current" (if it exists) gets "near"
- All remaining sections get "distant"

CONTENT DEPTH BY PROXIMITY:
- "current": 5–7 rich, theologically layered sentences. Name the specific chapter, its central figures and action, what this moment means in the arc, what came before to make it possible, what it anticipates. Make the reader feel the weight and beauty of standing at this precise point in God's story.
- "adjacent": 3–4 sentences of meaningful narrative context. What is God doing here, how does it connect forward and backward?
- "near": 2 sentences. Core movement and canonical significance.
- "distant": Exactly 1 sentence. A single crisp, evocative summary.

Write in flowing scholarly prose. No bullet points. Each paragraph is a plain prose string. Paragraphs array contains one string per paragraph."""

_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

app = FastAPI()


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(_INDEX_HTML)


@app.get("/api/books")
async def get_books():
    return JSONResponse(BIBLE_CHAPTERS)


@app.post("/api/context")
async def get_context(request: Request):
    body = await request.json()
    book = body.get("book", "").strip()
    chapter = body.get("chapter")

    if book not in BIBLE_CHAPTERS:
        return JSONResponse({"error": f"Unknown book: {book}"}, status_code=400)

    try:
        chapter = int(chapter)
    except (TypeError, ValueError):
        return JSONResponse({"error": "Invalid chapter number"}, status_code=400)

    max_ch = BIBLE_CHAPTERS[book]
    if chapter < 1 or chapter > max_ch:
        return JSONResponse(
            {"error": f"{book} has {max_ch} chapter{'s' if max_ch > 1 else ''}"},
            status_code=400,
        )

    log.info("Fetching context for %s %d", book, chapter)

    def call_claude():
        return _client.messages.create(
            model="claude-opus-4-6",
            max_tokens=4096,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": json.dumps({"book": book, "chapter": chapter}),
                }
            ],
        )

    resp = await asyncio.get_event_loop().run_in_executor(None, call_claude)
    raw = resp.content[0].text.strip()

    # Strip accidental markdown fences
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        log.error("JSON parse error: %s\nRaw: %s", e, raw[:500])
        return JSONResponse({"error": "Failed to parse response"}, status_code=500)

    return JSONResponse(data)
