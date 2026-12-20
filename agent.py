#!/usr/bin/env python3
"""Night-watch agent for the TDS GA6 "chart without a CSV" question.

Loop: reload the exam page -> chart open? -> screenshot + extract -> Claude reads
the chart and writes the report -> push to GitHub Pages -> paste link -> Check ->
read feedback -> retry if not full marks.
"""
import base64
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone

from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

EXAM_URL = os.environ.get("EXAM_URL", "https://exam.sanand.workers.dev/tds-2026-09-ga6")
TITLE = os.environ.get("QUESTION_TITLE", "The chart without a CSV")
POLL = int(os.environ.get("POLL_SECONDS", "15"))
MAX_RUNTIME = int(os.environ.get("MAX_RUNTIME_SECONDS", "19800"))  # 5.5 h
MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", "6"))
FULL = float(os.environ.get("FULL_SCORE", "1"))
GEMINI_KEY = os.environ["GEMINI_API_KEY"]
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "").strip()  # optional override

OUT = pathlib.Path("out")
DOCS = pathlib.Path("docs")
OUT.mkdir(exist_ok=True)
DOCS.mkdir(exist_ok=True)


def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


# ---------- page helpers ----------
def load(page):
    page.goto(EXAM_URL, wait_until="domcontentloaded", timeout=45000)
    try:
        page.locator(".card").filter(has_text=TITLE).first.wait_for(timeout=20000)
        return True
    except PWTimeout:
        return False


def get_card(page):
    cards = page.locator(".card").filter(has_text=TITLE)
    return cards.first if cards.count() else page.locator("body")


def is_open(text):
    return "No chart currently available" not in text


def best_score(text):
    m = re.search(r"Best score:\s*([\d.]+)\s*(%?)", text)
    if not m:
        return None
    v = float(m.group(1))
    return v / 100 if m.group(2) else v


def collect_evidence(page, card):
    ts = stamp()
    shots = []
    card.scroll_into_view_if_needed()
    p = OUT / f"card-{ts}.png"
    card.screenshot(path=str(p))
    shots.append(p)
    for sel in ("canvas", "svg", "img"):
        els = card.locator(sel)
        for i in range(min(els.count(), 4)):
            if len(shots) >= 5:
                break
            try:
                el = els.nth(i)
                bb = el.bounding_box()
                if bb and bb["width"] > 150 and bb["height"] > 100:
                    p = OUT / f"{sel}-{i}-{ts}.png"
                    el.screenshot(path=str(p))
                    shots.append(p)
            except Exception:
                pass
    text = card.inner_text()
    html = card.inner_html()[:60000]
    js = None
    try:
        js = page.evaluate(
            """() => {
              const o = {};
              try { if (window.Chart && Chart.instances)
                o.chartjs = Object.values(Chart.instances).map(c => ({type: c.config.type, data: c.config.data})); } catch(e){}
              try { o.plotly = [...document.querySelectorAll('.js-plotly-plot')].map(e => ({data: e.data, layout: e.layout})); } catch(e){}
              return JSON.stringify(o);
            }"""
        )
        js = js[:30000]
    except Exception:
        pass
    (OUT / f"card-{ts}.txt").write_text(text)
    return shots, text, html, js


# ---------- LLM ----------
PROMPT = """You are an autonomous agent completing a timed exam question. The chart has just opened and will close soon.

QUESTION CARD TEXT (follow every instruction in it exactly - report format, filenames, headings, units, ordering, precision):
-----
{text}
-----

CARD HTML (may contain chart data, SVG text, data attributes):
-----
{html}
-----

CHART LIBRARY DATA FOUND VIA JS (may be empty):
{js}

The attached images are screenshots of the card and the chart.

Task: read EVERY data point off the chart: all categories / x labels, series names, and values. Prefer exact numbers from the HTML/JS data or on-chart data labels; otherwise read carefully against the axis scale and gridlines. Never skip or merge points.
Then write the report file that the question asks for. If the question specifies no format, write a standalone HTML page with an <h1>, the chart type, and a <table> listing every data point (label, series, value).
{feedback}
Output ONLY the file, in exactly this form (no other text):
<file name="report.html">
...file contents...
</file>
"""


def _http(url, body=None, timeout=120):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


_MODELS = None


def pick_models():
    """Ask Google which models this key can use; prefer newest non-lite flash models."""
    global _MODELS
    if _MODELS:
        return _MODELS
    if GEMINI_MODEL:
        _MODELS = [GEMINI_MODEL]
        return _MODELS
    data = _http(f"https://generativelanguage.googleapis.com/v1beta/models?pageSize=200&key={GEMINI_KEY}")
    cands = []
    for m in data.get("models", []):
        n = m["name"].split("/")[-1]
        if "generateContent" not in m.get("supportedGenerationMethods", []):
            continue
        if "flash" not in n or any(x in n for x in ("lite", "image", "tts", "live", "audio", "exp", "robotics", "thinking")):
            continue
        v = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        cands.append((float(v.group(1)) if v else 0, "preview" not in n, n))
    cands.sort(reverse=True)
    _MODELS = [n for _, _, n in cands] or ["gemini-2.5-flash"]
    log("models to try:", _MODELS[:5])
    return _MODELS


def gemini_generate(parts):
    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 16000},
    }
    last = None
    for model in pick_models()[:5]:
        for attempt in range(3):
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_KEY}"
                r = _http(url, body)
                text = "".join(p.get("text", "") for p in r["candidates"][0]["content"].get("parts", []))
                if text.strip():
                    log("model used:", model)
                    return text
                last = RuntimeError("empty response from " + model)
            except urllib.error.HTTPError as e:
                last = RuntimeError(f"{model} HTTP {e.code}: {e.read()[:300]}")
                log(str(last))
                if e.code in (429, 500, 503):
                    time.sleep(5 * (attempt + 1))
                    continue
                break  # 400/403/404: try next model
            except Exception as e:  # network etc.
                last = e
                time.sleep(3)
    raise RuntimeError(f"all Gemini models failed: {last}")


def ask_llm(shots, text, html, js, feedback=None, prev=None):
    content = []
    for p in shots[:5]:
        data = base64.b64encode(p.read_bytes()).decode()
        content.append({"inline_data": {"mime_type": "image/png", "data": data}})
    fb = ""
    if feedback:
        fb = (
            "\nYOUR PREVIOUS ATTEMPT WAS NOT FULL MARKS. Grader feedback shown on the page:\n"
            f"{feedback[:4000]}\n\nPrevious report:\n{(prev or '')[:20000]}\n"
            "Re-read the chart carefully and fix wrong or missing values.\n"
        )
    content.append({"text": PROMPT.format(text=text[:8000], html=html, js=js or "none", feedback=fb)})
    out = gemini_generate(content)
    m = re.search(r'<file name="([^"]+)">\n?(.*?)</file>', out, re.S)
    if not m:
        raise RuntimeError("LLM output had no <file> block: " + out[:300])
    name = re.sub(r"[^\w.\-]", "_", pathlib.Path(m.group(1)).name) or "report.html"
    return name, m.group(2)


# ---------- publish ----------
def sh(*a, check=True):
    return subprocess.run(a, check=check, capture_output=True, text=True)


def publish(name, content):
    ts = stamp()
    d = DOCS / ts
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(content)
    (DOCS / ".nojekyll").touch()
    ref = os.environ.get("GITHUB_REF_NAME", "main")
    sh("git", "config", "user.name", "exam-agent")
    sh("git", "config", "user.email", "exam-agent@users.noreply.github.com")
    sh("git", "add", "docs")
    sh("git", "commit", "-m", f"report {ts}")
    for _ in range(3):
        if sh("git", "push", "origin", f"HEAD:{ref}", check=False).returncode == 0:
            break
        sh("git", "pull", "--rebase", "origin", ref, check=False)
    owner, repo = os.environ["GITHUB_REPOSITORY"].split("/")
    base = f"https://{owner}.github.io" + ("" if repo.lower() == f"{owner.lower()}.github.io" else f"/{repo}")
    return f"{base}/{ts}/{name}"


def wait_live(url, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if urllib.request.urlopen(url, timeout=10).status == 200:
                log("page live:", url)
                return True
        except Exception:
            pass
        time.sleep(5)
    log("WARNING: page not live after", timeout, "s; submitting anyway")
    return False


# ---------- submit ----------
def submit(page, url):
    card = get_card(page)
    box = card.locator("input[type=text], input[type=url], input:not([type]), textarea").first
    if box.count() == 0:
        log("no input in card; falling back to first textbox on page")
        box = page.locator("input[type=text], input[type=url], input:not([type]), textarea").first
    box.fill(url)
    card.get_by_role("button", name="Check", exact=True).click()
    time.sleep(8)
    text = get_card(page).inner_text()
    page.screenshot(path=str(OUT / f"after-check-{stamp()}.png"), full_page=True)
    log("after check:", text[:500].replace("\n", " | "))
    return text


# ---------- one chart window ----------
def run_window(page):
    feedback = prev = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        card = get_card(page)
        if not is_open(card.inner_text()):
            log("chart closed")
            return
        log(f"attempt {attempt}")
        shots, text, html, js = collect_evidence(page, card)
        name, content = ask_llm(shots, text, html, js, feedback, prev)
        url = publish(name, content)
        wait_live(url)
        result = submit(page, url)
        sc = best_score(result)
        log("best score:", sc)
        if sc is not None and sc >= FULL:
            return
        feedback, prev = result, content


def main():
    start = time.time()
    state = json.loads(os.environ["STORAGE_STATE"])
    fails = 0
    last = None
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(
            storage_state=state, viewport={"width": 1400, "height": 1000}, device_scale_factor=2
        )
        page = ctx.new_page()
        while time.time() - start < MAX_RUNTIME:
            try:
                if not load(page):
                    fails += 1
                    log(f"question card not found ({fails}) - login expired?")
                    page.screenshot(path=str(OUT / f"notfound-{stamp()}.png"))
                    if fails >= 4:
                        log("giving up: refresh STORAGE_STATE secret")
                        return 2
                    time.sleep(POLL)
                    continue
                fails = 0
                card = get_card(page)
                text = card.inner_text()
                status = "open" if is_open(text) else "closed"
                if status != last:
                    log("status:", status, "|", text[:200].replace("\n", " | "))
                    last = status
                sc = best_score(text)
                if sc is not None and sc >= FULL:
                    log("FULL SCORE already reached. Done.")
                    return 0
                if status == "open":
                    run_window(page)
            except Exception:
                log("error:\n" + traceback.format_exc())
            time.sleep(POLL)
    log("max runtime reached; the next scheduled run continues the watch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
