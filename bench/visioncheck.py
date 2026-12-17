#!/usr/bin/env python3
"""Vision check for the Flare stack. Builds its own images with Pillow, so the
expected answers are known. Cases 1-8 are scored; case 9 is a long-context stress
probe (tiny solid image after about 20K tokens of filler text) and is reported but
not scored. Usage:

  python3 visioncheck.py [--url http://127.0.0.1:8002] [--model qwen4-35b-a3b]
      [--effort xhigh]

Needs Pillow (system python3 usually has it; a bench venv may not).
"""
import argparse
import base64
import io
import json
import re
import time
import urllib.request
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--url", default="http://127.0.0.1:8002",
                help="server base URL (default: %(default)s)")
ap.add_argument("--model", default="qwen4-35b-a3b", help="model name (default: %(default)s)")
ap.add_argument("--effort", default=None, help="optional reasoning effort (e.g. xhigh)")
args = ap.parse_args()

BASE = args.url.rstrip("/")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
font = lambda size, path=FONT: ImageFont.truetype(path, size)


def png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def solid(color, size=256):
    return Image.new("RGB", (size, size), color)


def shapes():
    img = Image.new("RGB", (640, 400), "white")
    d = ImageDraw.Draw(img)
    for x in (60, 260, 460):
        d.ellipse((x, 60, x + 110, 170), fill=(30, 80, 220))
    for x in (150, 380):
        d.rectangle((x, 240, x + 100, 340), fill=(30, 160, 60))
    return img


def checkout():  # a web-form screenshot: the kind of thing the vision subagent gets
    img = Image.new("RGB", (900, 560), (246, 247, 249))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 900, 64), fill=(22, 33, 62))
    d.text((24, 18), "Harbor Supply  |  Checkout", font=font(26), fill="white")
    d.text((40, 100), "Email", font=font(20), fill=(60, 60, 60))
    d.rectangle((40, 130, 520, 176), outline=(180, 180, 180), fill="white")
    d.text((52, 141), "captain@example.com", font=font(20), fill=(30, 30, 30))
    for i, (item, price) in enumerate((("Dock line, 25 ft", "$48.00"), ("Bilge pump 1100", "$236.50"),
                                       ("Marine battery", "$1,000.00"))):
        d.text((40, 220 + i * 40), item, font=font(20), fill=(30, 30, 30))
        d.text((420, 220 + i * 40), price, font=font(20), fill=(30, 30, 30))
    d.line((40, 345, 520, 345), fill=(160, 160, 160), width=2)
    d.text((40, 360), "Order total", font=font(24), fill=(10, 10, 10))
    d.text((400, 360), "$1,284.50", font=font(24), fill=(10, 10, 10))
    d.rounded_rectangle((600, 440, 860, 510), 10, fill=(214, 40, 40))
    d.text((640, 458), "Place Order", font=font(26), fill="white")
    return img


def bars():
    img = Image.new("RGB", (640, 420), "white")
    d = ImageDraw.Draw(img)
    d.line((60, 360, 600, 360), fill="black", width=2)
    for i, (label, h) in enumerate(zip("ABCD", (120, 210, 300, 160))):
        x = 100 + i * 125
        d.rectangle((x, 360 - h, x + 70, 360), fill=(90, 90, 200))
        d.text((x + 25, 370), label, font=font(24), fill="black")
    d.text((200, 20), "Weekly sales by store", font=font(24), fill="black")
    return img


def code():
    img = Image.new("RGB", (760, 220), (30, 30, 30))
    d = ImageDraw.Draw(img)
    for i, line in enumerate(("def add(a, b):", "    \"\"\"Return the sum of a and b.\"\"\"", "    return a - b")):
        d.text((24, 30 + i * 50), line, font=font(26, MONO), fill=(220, 220, 170))
    return img


def arrow():
    img = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(img).polygon(((60, 150), (180, 60), (180, 115), (340, 115), (340, 185), (180, 185), (180, 240)),
                                fill="black")
    return img


FILLER = " ".join(f"Line {i}: the harbor log notes calm water, steady wind and no new arrivals." for i in range(1400))

CASES = [  # (name, content parts, check on lowercased answer, scored)
    ("solid colour", [solid((220, 20, 20)), "What single colour fills this image? Answer with one word."],
     lambda a: "red" in a, True),
    ("count shapes", [shapes(), "How many blue circles are in this image? Answer with a number."],
     lambda a: re.search(r"\b(3|three)\b", a), True),
    ("form screenshot: total", [checkout(), "What is the order total shown on this checkout page?"],
     lambda a: "1,284.50" in a or "1284.50" in a, True),
    ("form screenshot: button", [checkout(), "What does the red button say? Quote its label exactly."],
     lambda a: "place order" in a, True),
    ("bar chart", [bars(), "Which store letter has the tallest bar? Answer with the letter."],
     lambda a: re.search(r"\bc\b", a), True),
    ("code screenshot bug", [code(), "This function has a bug. What is wrong with it? One sentence."],
     lambda a: any(w in a for w in ("subtract", "minus", "a - b", "a-b", "difference", "- instead of +",
                                    "instead of addition", "instead of adding")), True),
    ("arrow direction", [arrow(), "Which way does the arrow point: left, right, up or down? One word."],
     lambda a: "left" in a, True),
    ("two images", [solid((240, 220, 20)), solid((120, 30, 160)),
                    "Name the colour of the first image and then the second image."],
     lambda a: "yellow" in a and "purple" in a and a.find("yellow") < a.find("purple")
     or "yellow" in a and "violet" in a, True),
    ("stress: tiny image after 20K tokens", [FILLER, solid((0, 200, 0), 28),
                                             "Ignore the log above. What colour is the small image? One word."],
     lambda a: "green" in a, False),
]

ok = scored = 0
for name, parts, check, counts in CASES:
    content = [{"type": "image_url", "image_url": {"url": png(p)}} if isinstance(p, Image.Image)
               else {"type": "text", "text": p} for p in parts]
    body = {"model": args.model, "messages": [{"role": "user", "content": content}], "max_tokens": 16384}
    if args.effort:
        body["reasoning_effort"] = args.effort
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            BASE + "/v1/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"}), timeout=900))
        answer = (r["choices"][0]["message"].get("content") or "").strip()
        toks = r.get("usage", {}).get("completion_tokens")
    except Exception as e:  # an engine that rejects images fails the case, it does not stop the run
        answer, toks = f"ERROR {e}", None
    good = bool(check(answer.lower()))
    if counts:
        scored += 1
        ok += good
    tag = ("OK " if good else "BAD") if counts else ("info-ok " if good else "info-bad")
    print(f"{tag} {name} ({time.time() - t0:.0f}s, {toks} tok) -> {answer[-160:]!r}")
print(f"VISION {ok}/{scored}")