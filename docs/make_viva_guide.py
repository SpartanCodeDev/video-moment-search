"""Build the Video Moment Search viva guide PDF (simple-language study guide)."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, KeepTogether, ListFlowable, ListItem, CondPageBreak)
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

FONT_DIR = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", FONT_DIR + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", FONT_DIR + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", FONT_DIR + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DV-BI", FONT_DIR + "DejaVuSans-BoldOblique.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

INK = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#52606d")
ACCENT = colors.HexColor("#2563a8")
ACCENT_LIGHT = colors.HexColor("#e8f0fa")
GREEN = colors.HexColor("#2f855a")
GREEN_LIGHT = colors.HexColor("#e6f4ea")
ORANGE = colors.HexColor("#c05621")
ORANGE_LIGHT = colors.HexColor("#fdf0e6")
GRID = colors.HexColor("#cbd2d9")
ROW_ALT = colors.HexColor("#f5f7fa")

BODY = ParagraphStyle("body", fontName="DV", fontSize=10.5, leading=15, textColor=INK, spaceAfter=6)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=9, leading=12.5, textColor=MUTED)
H1 = ParagraphStyle("h1", fontName="DV-B", fontSize=17, leading=22, textColor=ACCENT, spaceBefore=4, spaceAfter=8)
H2 = ParagraphStyle("h2", fontName="DV-B", fontSize=12.5, leading=17, textColor=INK, spaceBefore=8, spaceAfter=4)
CELL = ParagraphStyle("cell", fontName="DV", fontSize=9.5, leading=12.5, textColor=INK)
CELL_B = ParagraphStyle("cellb", parent=CELL, fontName="DV-B")
CELL_HEAD = ParagraphStyle("cellh", parent=CELL, fontName="DV-B", textColor=colors.white)
Q = ParagraphStyle("q", fontName="DV-B", fontSize=10.5, leading=14.5, textColor=ACCENT, spaceBefore=6, spaceAfter=2)
A = ParagraphStyle("a", parent=BODY, leftIndent=10, spaceAfter=4)
BOX = ParagraphStyle("box", parent=BODY, spaceAfter=0)
TITLE = ParagraphStyle("title", fontName="DV-B", fontSize=30, leading=36, textColor=ACCENT, alignment=TA_LEFT)
SUBTITLE = ParagraphStyle("subtitle", fontName="DV", fontSize=14, leading=20, textColor=MUTED)

story = []
W = A4[0] - 4 * cm  # usable width


def p(text, style=BODY):
    story.append(Paragraph(text, style))


def h1(text):
    story.append(CondPageBreak(5 * cm))
    story.append(Paragraph(text, H1))
    story.append(Line_(W))


def h2(text):
    story.append(CondPageBreak(3 * cm))
    story.append(Paragraph(text, H2))


def Line_(width):
    d = Drawing(width, 6)
    d.add(Line(0, 3, width, 3, strokeColor=ACCENT, strokeWidth=1.2))
    return d


def bullets(items, style=BODY):
    story.append(ListFlowable([ListItem(Paragraph(t, style), leftIndent=12, value="•") for t in items],
                              bulletType="bullet", start="•", leftIndent=14, bulletFontName="DV", bulletColor=ACCENT))
    story.append(Spacer(1, 4))


def steps(items):
    story.append(ListFlowable([ListItem(Paragraph(t, BODY), leftIndent=16) for t in items],
                              bulletType="1", leftIndent=18, bulletFontName="DV-B", bulletColor=ACCENT))
    story.append(Spacer(1, 4))


def table(rows, widths, head=True, bold_first_col=False):
    data = []
    for i, r in enumerate(rows):
        cells = []
        for j, c in enumerate(r):
            if head and i == 0:
                cells.append(Paragraph(c, CELL_HEAD))
            elif bold_first_col and j == 0:
                cells.append(Paragraph(c, CELL_B))
            else:
                cells.append(Paragraph(c, CELL))
        data.append(cells)
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if head else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.5, GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if head:
        style.append(("BACKGROUND", (0, 0), (-1, 0), ACCENT))
    for i in range(1 if head else 0, len(rows)):
        if (i % 2 == 0) == head:
            style.append(("BACKGROUND", (0, i), (-1, i), ROW_ALT))
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 8))


def box(text, kind="say"):
    bg, edge, label = {"say": (GREEN_LIGHT, GREEN, "Say this"), "note": (ACCENT_LIGHT, ACCENT, "Remember"),
                       "warn": (ORANGE_LIGHT, ORANGE, "Careful")}[kind]
    t = Table([[Paragraph(f"<b>{label}:</b> {text}", BOX)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9)]))
    story.append(KeepTogether([t, Spacer(1, 8)]))


def qa(q, a):
    story.append(KeepTogether([Paragraph(q, Q), Paragraph(a, A)]))


# ---------- diagrams ----------
def arrow(d, x1, y, x2, color=MUTED):
    d.add(Line(x1, y, x2 - 5, y, strokeColor=color, strokeWidth=1.4))
    d.add(Polygon([x2, y, x2 - 7, y + 4, x2 - 7, y - 4], fillColor=color, strokeColor=color))


def pipeline_diagram():
    d = Drawing(W, 120)
    boxes = [("1. Read", "FFmpeg puts audio\nand frames on\none clock"),
             ("2. Listen", "CLAP scores\nthe sound\nevery 0.25 s"),
             ("3. Watch", "X-CLIP scores\nthe action\nevery 0.25 s"),
             ("4. Events", "Scores above\nthreshold become\nstart–end events"),
             ("5. Match", "Keep the sound\nonly if it\noverlaps the action")]
    n = len(boxes)
    gap = 14
    bw = (W - gap * (n - 1)) / n
    for i, (title, body) in enumerate(boxes):
        x = i * (bw + gap)
        fill = ACCENT_LIGHT if i not in (1, 2) else colors.HexColor("#eef6ee")
        d.add(Rect(x, 8, bw, 100, rx=6, ry=6, fillColor=fill, strokeColor=ACCENT, strokeWidth=1))
        d.add(String(x + bw / 2, 88, title, fontName="DV-B", fontSize=10.5, fillColor=ACCENT, textAnchor="middle"))
        for k, line in enumerate(body.split("\n")):
            d.add(String(x + bw / 2, 68 - k * 13, line, fontName="DV", fontSize=8.3, fillColor=INK, textAnchor="middle"))
        if i < n - 1:
            arrow(d, x + bw + 1, 58, x + bw + gap - 1)
    return d


def overlap_diagram():
    d = Drawing(W, 150)
    rows = [("Overlap", 48, 160, 120, 152, "MATCH: they share time", GREEN),
            ("Touching", 48, 160, 160, 192, "NO match: only touching", ORANGE),
            ("Apart", 48, 160, 208, 240, "NO match: sound comes after", ORANGE)]
    for i, (name, a1, a2, s1, s2, verdict, col) in enumerate(rows):
        y = 112 - i * 46
        d.add(String(0, y + 4, name, fontName="DV-B", fontSize=9.5, fillColor=INK))
        d.add(Rect(70 + a1, y + 10, a2 - a1, 10, fillColor=colors.HexColor("#9ec5e8"), strokeColor=None))
        d.add(String(70 + a1, y + 23, "door closing", fontName="DV", fontSize=7.5, fillColor=MUTED))
        d.add(Rect(70 + s1, y - 4, s2 - s1, 10, fillColor=colors.HexColor("#f2a65a"), strokeColor=None))
        d.add(String(70 + s1, y - 14, "gunshot", fontName="DV", fontSize=7.5, fillColor=MUTED))
        d.add(String(70 + 262, y + 4, verdict, fontName="DV-B", fontSize=9, fillColor=col))
    return d


def clip_timeline():
    d = Drawing(W, 120)
    x0, x1 = 30, W - 10
    scale = (x1 - x0) / 30.0

    def X(t):
        return x0 + t * scale

    d.add(Line(x0, 30, x1, 30, strokeColor=MUTED))
    for t in range(0, 31, 5):
        d.add(Line(X(t), 27, X(t), 33, strokeColor=MUTED))
        d.add(String(X(t), 15, f"{t} s", fontName="DV", fontSize=7.5, fillColor=MUTED, textAnchor="middle"))
    for a, b in ((7.8, 9.4), (23.8, 25.4)):
        d.add(Rect(X(a), 70, X(b) - X(a), 14, fillColor=colors.HexColor("#9ec5e8"), strokeColor=None))
        d.add(String(X(a), 88, f"door closing {a:.1f}–{b:.1f} s", fontName="DV", fontSize=7.5, fillColor=INK))
    d.add(Rect(X(24.1), 45, X(24.4) - X(24.1), 14, fillColor=GREEN, strokeColor=None))
    d.add(String(X(24.1) - 4, 48, "24.1 s gunshot (clip 1) → match", fontName="DV", fontSize=7.5, fillColor=GREEN, textAnchor="end"))
    d.add(Rect(X(27.1), 45, X(27.4) - X(27.1), 14, fillColor=ORANGE, strokeColor=None))
    d.add(String(X(27.4) + 3, 48, "27.1 s (clip 2)", fontName="DV", fontSize=7.5, fillColor=ORANGE))
    d.add(String(X(27.4) + 3, 38, "→ no match", fontName="DV", fontSize=7.5, fillColor=ORANGE))
    return d


# ---------- page decoration ----------
def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 8)
    canvas.setFillColor(MUTED)
    if doc.page > 1:
        canvas.drawString(2 * cm, 1.2 * cm, "Video Moment Search — Viva Guide")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ================= CONTENT (v2, 18 Dec 2026) =================
# Cover
story.append(Spacer(1, 4.2 * cm))
story.append(Paragraph("Video Moment Search", TITLE))
story.append(Spacer(1, 6))
story.append(Paragraph("Viva guide — everything you need to know, in simple words", SUBTITLE))
story.append(Spacer(1, 18))
story.append(Line_(W))
story.append(Spacer(1, 10))
p("Deep Learning semester project · December 2026 · updated 18 Dec with the final results", BODY)
p("Farhan Mahmood (231673) · Mustapha Hassan (231691) · Qasim Tariq (231613)", BODY)
p("Code: github.com/SpartanCodeDev/video-moment-search", SMALL)
story.append(Spacer(1, 26))
h2("What is inside")
table([["Part", "Topic", "Part", "Topic"],
       ["1", "The project in one minute", "10", "Calibration (choosing settings)"],
       ["2", "Key words", "11", "Results + training experiment"],
       ["3", "How the system works", "12", "What the results mean"],
       ["4", "Free-text search (type anything)", "13", "Limitations"],
       ["5", "The timing rules", "14", "Future work"],
       ["6", "The two AI models", "15", "The demo"],
       ["7", "The baseline", "16", "Viva questions and answers"],
       ["8", "The data we built", "17", "Cheat sheet"],
       ["9", "Problems we found and fixed", "", ""]],
      [0.08, 0.42, 0.08, 0.42])
box("Short on time? Read Parts 1, 3, 4, 12 and 16. The cheat sheet (Part 17) has every number you need.", "note")
story.append(PageBreak())

# 1
h1("1. The project in one minute")
p("<b>What it does.</b> You give the app a video (any format, up to 60 seconds) and type what you are looking for. "
  "Example: in a short documentary you type <i>“jet engine”</i> and the player jumps to the moment the fighter jet takes off. "
  "You can also ask the project's timing question: <i>“Find the gunshot sound while the door closes.”</i> "
  "The app then returns only gunshots that happen <b>at the same time</b> as a door closing.")
p("<b>Why it is not easy.</b> One AI model can hear but cannot see. Another can see but cannot hear. "
  "We put both on the same timeline, every quarter of a second.")
p("<b>Our research question</b> (from the scope document): does checking that the sound and the action "
  "<b>overlap in time</b> reduce false matches, compared with a simple method that just averages the two scores?")
box("Answer in one breath: yes. On the test clips our overlap rule made 4% false matches against 11% for the baseline, and 0 of 8 "
    "on “wrong time” questions against 2 of 8. The price: it found 8 of 10 real matches, the baseline 10 of 10. "
    "Typing any sound (free text) found the right moment in 18 of 18 test cases.")

# 2
h1("2. Key words")
table([["Word", "Simple meaning"],
       ["Clip", "The video we search in (up to 60 s)."],
       ["Query", "What you type, e.g. “jet engine” or “Find the dog bark while the door closes”."],
       ["Free-text search", "Typing <b>any</b> words. Nothing has to be in a fixed list."],
       ["Calibrated class", "A thing we tuned thresholds for: gunshot, dog bark, door closing. The timing question uses these."],
       ["Window", "A short piece of the video: 1 s of sound or 2 s of picture, taken every 0.25 s."],
       ["Event", "A stretch of time where something is detected, with a start and an end, e.g. gunshot 24.10–24.40 s."],
       ["Score", "A number saying how well a moment matches a description. Higher = better match."],
       ["Threshold", "The cut-off. A moment with a score at or above it counts as “detected”."],
       ["Overlap", "Two events share some time. Only touching (one ends exactly when the other starts) is <b>not</b> overlap."],
       ["Prompt", "The text we compare with, e.g. “the sound of a gunshot”."],
       ["Embedding", "The list of numbers a model makes from audio, video or text. Similar things get similar numbers."],
       ["Cosine similarity", "How close two embeddings are, from −1 (opposite) to 1 (same)."],
       ["Vocabulary", "47 everyday sound descriptions (dog barking, siren, music …) the typed words must beat."],
       ["Zero-shot", "Using a pretrained model as it is, without training it on our data. We only give it text."],
       ["Validation / test set", "Practice clips for choosing settings / separate clips used once at the end to measure."],
       ["Baseline", "The simple method we compare against (average of the two scores)."],
       ["Ground truth (GT)", "The correct answer we know for each clip."],
       ["tIoU", "Shared time ÷ total covered time. 1 = perfect, 0 = no overlap. A result counts as correct if tIoU ≥ 0.5."],
       ["Positive retrieval", "Of the questions that <b>should</b> find something, the share where we found a correct result."],
       ["False-match rate", "Of the questions that should find <b>nothing</b>, the share where we still returned something. Lower is better."],
       ["Precision / Recall / F1", "Precision = how many returned results were correct. Recall = how many correct answers we found. F1 balances both."]],
      [0.24, 0.76], bold_first_col=True)

# 3
h1("3. How the system works")
story.append(pipeline_diagram())
story.append(Spacer(1, 8))
steps([
    "<b>Upload and convert.</b> A FastAPI web server receives the video. FFmpeg converts any format to one standard MP4 "
    "(H.264 picture, AAC sound, even size, rotation fixed, cut to 60 s, a silent track added if there is no sound).",
    "<b>Analyse once.</b> FFmpeg decodes sound and frames on <b>one shared clock</b>. Every 0.25 s, <b>CLAP</b> turns 1 s of sound into an "
    "embedding and <b>X-CLIP</b> turns 8 frames from 2 s of picture into an embedding. Scores for the calibrated classes are computed too. "
    "Everything is saved under a video ID, so the next search is fast.",
    "<b>Search, way 1 — free text.</b> Your words become a text embedding and are compared with every window (Part 4).",
    "<b>Search, way 2 — the timing question.</b> “gunshot / dog bark while the door closes” uses the calibrated thresholds: sound events "
    "and door events are found separately, and a sound is returned only if it <b>overlaps</b> a door event (Part 5).",
    "<b>Show.</b> The page lists the moments (best first), jumps to the first one, and draws a timeline with the scores, "
    "thresholds and events under the video. Click anywhere on it to jump there.",
])
box("Two pretrained models look at every quarter-second — one listens, one watches. You can type any sound and jump to it, "
    "and for the timing question we return a sound only if it overlaps the action in time.", "say")

# 4
h1("4. Free-text search (type anything)")
p("This is what a real user wants: “in this documentary, where is the fighter-jet engine?” Nothing has to be in a fixed list.")
steps([
    "Your words are cleaned (“find me the sound of a jet engine” → “jet engine”) and turned into a text embedding: "
    "CLAP's for sounds (“the sound of jet engine”, “jet engine”), X-CLIP's for pictures.",
    "Each stored window is compared with your words <b>and</b> with a vocabulary of 47 everyday sounds (23 picture descriptions). "
    "Vocabulary words that mean the same as yours (very similar text) are left out — they <b>are</b> your query.",
    "A window matches only if your words describe it <b>better than every vocabulary word</b> (top-1) and its probability against them "
    "(softmax) is at least 0.3. Silent windows never match a sound.",
    "Neighbouring matching windows join into one moment (gaps under 1 s are closed, so a 20-s jet take-off is one moment). "
    "Moments are ranked by confidence: <b>strong</b> (≥ 0.75) or <b>likely</b>. If nothing matches: “No match found.”",
    "Modes: <b>sound</b>, <b>picture</b>, or both joined by “while / when / during” (then the sound moment must overlap the picture moment).",
])
h2("Why the vocabulary matters")
p("With only a few “background” descriptions (silence, music, talking …), <b>any</b> loud sound beat them. "
  "Typing “a gunshot” then also found dog barks. With 47 competitors, a dog bark is described better by “a dog barking”, so it no longer counts as a gunshot.")
h2("How we chose the rule (say this honestly)")
p("The validation clips could not tell the candidate rules apart (all found 10 of 10 with no false alarms). So we chose the rule on the "
  "<b>demo documentary</b>, a development video. A first rule also required the moment to “stand out” from the rest of the video "
  "(z-score ≥ 2). It failed: the jet take-off fills a third of the video, so it did not stand out. <b>The test clips were not used to choose.</b>")
table([["Check (18 Dec, real models)", "Right moment at rank 1", "No confident result when absent"],
       ["Test clips (held out): “a gunshot”, “a dog barking” on 19 clips", "<b>18 of 18</b>", "<b>18 of 20</b>"],
       ["Demo documentary (development): 5 sound + 4 picture searches, 3 absent sounds", "9 of 9", "3 of 3"]],
      [0.5, 0.22, 0.28], bold_first_col=True)
p("The 2 test false alarms: “a gunshot” marked <i>likely</i> for 0.25 s just after a real dog bark.", SMALL)

# 5
h1("5. The timing rules")
table([["Setting", "Value", "Why"],
       ["Grid step", "0.25 s", "Fine enough for short sounds; a 30-s clip has 121 moments."],
       ["Audio window", "1.0 s, centred on each moment", "CLAP needs some context to recognise a sound."],
       ["Video window", "2.0 s, 8 frames (one every 0.25 s)", "X-CLIP was trained on 8 frames; 2 s shows the motion."],
       ["One moment on the timeline", "± 0.125 s around its centre", "Neighbouring moments join into events."]],
      [0.26, 0.32, 0.42], bold_first_col=True)
h2("The overlap rule")
p("Two events overlap only if <b>the later start is before the earlier end</b>.")
story.append(overlap_diagram())
p("<b>Example:</b> door 23.80–25.40 s and gunshot 24.10–24.40 s. The later start is 24.10, the earlier end is 24.40, "
  "and 24.10 &lt; 24.40, so they overlap by 0.30 s → match.")
h2("How the timing question is understood")
bullets([
    "Form: <b>&lt;sound&gt; while / when / during &lt;action&gt;</b>. All three words mean the events must overlap.",
    "Small words are removed first: “find”, “show me”, “the”, “a”, and “sound” after the sound name.",
    "If both parts are calibrated (gunshot or dog bark + door closes), the calibrated path is used. Anything else goes to free-text search.",
    "“Door opens” is answered with a clear message: only the closing was calibrated.",
])

# 6
h1("6. The two AI models")
table([["", "CLAP", "X-CLIP"],
       ["Full name", "laion/larger_clap_general", "microsoft/xclip-base-patch32"],
       ["What it compares", "Audio ↔ text", "Video (8 frames) ↔ text"],
       ["How it was trained", "Many audio clips with text captions", "Video clips with text (the video version of CLIP)"],
       ["Input", "1 s of audio at 48 kHz, padded with silence", "8 frames, 224 × 224 pixels"],
       ["Score we use", "Cosine similarity, after trimming silence", "Cosine similarity (chosen over softmax in calibration)"]],
      [0.22, 0.39, 0.39], bold_first_col=True)
bullets([
    "<b>Both models are zero-shot.</b> We did not train them. We only wrote text descriptions and compared embeddings.",
    "<b>Why zero-shot:</b> no labelled training data, little time, and these models already know common sounds and actions — "
    "which is exactly what makes free-text search possible.",
    "<b>Prompts for the calibrated classes:</b> gunshot → “the sound of a gunshot”, “a gun being fired”; dog bark → “the sound of a dog barking”, "
    "“a dog barks”; door → “a door closing”.",
])

# 7
h1("7. The baseline (what we compare against)")
p("The baseline does not build separate events. At every moment it takes the <b>average</b> of the two scores: "
  "<b>average = (sound score + action score) ÷ 2</b>. If the average is at or above 0.75, that time is returned.")
table([["", "Our method (overlap rule)", "Baseline (average)"],
       ["Needs a sound event?", "Yes, on its own", "No"],
       ["Needs an action event?", "Yes, on its own", "No"],
       ["Weak action + very strong sound", "Rejected", "Can still pass: the strong sound lifts the average"],
       ["Expected effect", "Fewer false matches, can miss some", "Finds more, but more false matches"]],
      [0.3, 0.35, 0.35], bold_first_col=True)

# 8
h1("8. The data we built")
bullets([
    "<b>Door video:</b> “R211 Door Closing” from Wikimedia Commons (Schvaxet, CC BY-SA 4.0). 9.1 s, a subway door opens and closes. It has no sound.",
    "<b>30-second edit:</b> the clip is placed so the door panels close at <b>7.800–9.400 s</b> and <b>23.800–25.400 s</b> (1.6 s each), "
    "checked frame by frame (frames 152–200).",
    "<b>Sounds:</b> gunshots from “Gunshots_8.ogg” (public domain) and dog barks from two files by Amada44, cut to single shots and barks.",
    "<b>Clips:</b> one sound is mixed into the silent door video at a chosen time, so we know the exact right answer "
    "(a <b>controlled timing sweep</b>). Validation uses recording A of each sound, test uses recording B.",
    "<b>Ground truth:</b> sound start and end measured on the final file (the part within 30 dB of the loudest point); door times from the frames.",
    "<b>Demo documentary</b> (54 s, for the live demo): four real Commons scenes — church bells, the subway doors, a rooster, an F-16 take-off. "
    "Picture and sound of each scene come from the same recording.",
])
story.append(clip_timeline())
p("The paired test from the scope document: the same clip with the gunshot at 24.1 s (during the closing → match) "
  "and at 27.1 s (after the closing → “No match found.”).", SMALL)
table([["Split", "Clips", "Sounds used", "Questions", "Used for"],
       ["Validation", "10", "gunshot A, dog bark A", "30", "Choosing thresholds and settings"],
       ["Test", "19", "gunshot B, dog bark B, + 1 clip with no sound", "56", "Final measurement, run once"]],
      [0.16, 0.1, 0.32, 0.14, 0.28], bold_first_col=True)
table([["Question type", "Meaning", "Correct answer"],
       ["Positive", "The sound happens during a door closing", "Return it"],
       ["Wrong time", "The sound happens, but not during a closing", "No match"],
       ["Absent sound", "We ask for a sound that is not in the clip", "No match"],
       ["Absent action", "We ask for an action that is not in the video", "No match"]],
      [0.22, 0.53, 0.25], bold_first_col=True)

# 9
h1("9. Problems we found and how we fixed them")
p("Every fix is applied to <b>both</b> methods, so the comparison stays fair.")
table([["Problem we saw", "Why it happened", "Fix"],
       ["CLAP gave <b>silence</b> a higher “gunshot” score than the real gunshot.",
        "Pure digital silence is an unusual input.",
        "<b>Silence trimming</b> before CLAP and a <b>silence gate</b> (ignore windows below −50 dBFS)."],
       ["X-CLIP gave a <b>frozen frame</b> the highest “door closing” score.",
        "The model does not really check that something moves.",
        "<b>Motion gate</b> 4.0: no action where the picture barely changes. Door AUC 0.61 → 0.89."],
       ["Gunshot <b>times were cut too short</b>.",
        "A gunshot is a crack plus a long echo; a 20 dB rule cut the echo.",
        "<b>Boundary refinement</b> with the same 30 dB rule as the ground truth."],
       ["The door annotation started <b>1 s too early</b>.",
        "Frame 123 marked the red warning lights, not the moving panels.",
        "Checked frame by frame: panels move at <b>frame 152</b>. Clips rebuilt, calibration and test re-run."],
       ["Own videos could not be uploaded.", "Only one strict MP4 format was accepted.",
        "Every upload is <b>converted</b> first (any format, rotation, odd sizes, no sound)."],
       ["Typing “a gunshot” also found dog barks.", "Only a few “background” words to beat.",
        "A <b>47-word vocabulary</b> + top-1 rule (Part 4)."]],
      [0.32, 0.3, 0.38])

# 10
h1("10. Calibration — choosing the settings")
p("<b>Calibration</b> means choosing thresholds and settings using <b>only the validation clips</b>. Then everything is <b>frozen</b> "
  "and the test clips are run once.")
table([["Setting", "Chosen value", "Evidence on validation"],
       ["Door prompt", "“a door closing”", "Other prompts were no better"],
       ["CLAP padding", "pad with silence", "AUC gunshot 0.996 vs 0.977 (repeat)"],
       ["X-CLIP scoring", "cosine", "AUC 0.885 vs 0.846 (softmax)"],
       ["Motion gate", "4.0", "Door AUC 0.614 (off) → 0.885"],
       ["Thresholds (0–1 scale)", "gunshot 0.70 · dog bark 0.85 · door 0.85 · baseline 0.75", "Best positive retrieval − false-match rate"],
       ["Sound boundary refinement", "on, 30 dB rule", "Needed for tIoU ≥ 0.5"]],
      [0.26, 0.38, 0.36], bold_first_col=True)
p("Validation result: both methods found 6 of 6 positives; false-match rate 0.042 for both; F1 0.94 (overlap) vs 0.89 (baseline).")

# 11
h1("11. Results (test clips, frozen settings, run 18 Dec)")
h2("The paired test from the scope document")
table([["Clip", "Question", "Overlap rule", "Baseline", "Correct?"],
       ["Gunshot at 24.1 s", "gunshot when the door closes", "24.10–24.40 s", "24.10–24.40 s", "Both yes"],
       ["Gunshot at 27.1 s", "gunshot while the doors close", "No match found.", "No match found.", "Both yes"],
       ["Dog bark at 24.1 s", "dog bark while the door shuts", "24.10–24.41 s", "24.10–24.41 s", "Both yes"],
       ["Dog bark at 27.1 s", "dog bark when the door closes", "No match found.", "No match found.", "Both yes"]],
      [0.2, 0.27, 0.19, 0.19, 0.15], bold_first_col=True)
h2("All 56 test questions (refinement on)")
table([["Measure", "Overlap rule", "Baseline"],
       ["Positive retrieval (real matches found)", "0.80 (8 of 10)", "<b>1.00</b> (10 of 10)"],
       ["False-match rate, all 46 “should be empty” questions", "<b>0.043</b> (2 of 46)", "0.109 (5 of 46)"],
       ["  — wrong time (sound after the closing)", "<b>0.00</b> (0 of 8)", "0.25 (2 of 8)"],
       ["  — absent sound", "<b>0.10</b>", "0.15"],
       ["  — absent action", "0.00", "0.00"],
       ["Precision / Recall / F1", "<b>0.80</b> / 0.67 / 0.73", "0.67 / <b>1.00</b> / <b>0.80</b>"]],
      [0.5, 0.25, 0.25], bold_first_col=True)
p("Without boundary refinement both methods collapse (positive retrieval 0.0 and 0.1): 1-s windows are too coarse for 0.3-s sounds.", SMALL)
h2("How well each thing is recognised (test, tIoU ≥ 0.5)")
table([["Class", "Precision", "Recall", "Comment"],
       ["Dog bark", "1.00", "1.00", "Every bark found with exact times, no extras"],
       ["Gunshot", "0.71", "1.00", "Every gunshot found, a few extra detections"],
       ["Door closing", "0 of 95", "0 of 38", "Motion is found, but never lined up with the true closing"]],
      [0.2, 0.15, 0.15, 0.5], bold_first_col=True)
p("<b>Free text</b> (Part 4): 18 of 18 found at rank 1 on the test clips, 18 of 20 clean when the sound is absent.")
p("<b>Speed:</b> about <b>14.7 s</b> to analyse a 30-s clip on a free Colab T4 GPU (decode 1.5 s, CLAP 7.0 s, X-CLIP 6.2 s). "
  "Searching again reuses the saved embeddings.")

h2("Deep learning experiment: training CLAP on ESC-50 (notebook 06)")
p("<b>ESC-50</b> is a public benchmark: 2,000 five-second clips, 50 everyday sound classes, 5 folds. We trained on folds 1–3 "
  "(1,200 clips), picked the best epoch on fold 4, and tested once on fold 5 (400 clips).")
table([["Version", "What is trained", "Test accuracy"],
       ["A. Zero-shot (the app today)", "Nothing", "87.0%"],
       ["B. Linear probe", "CLAP frozen; a linear classifier on its 512-number embeddings", "94.7%"],
       ["C. Fine-tuning", "CLAP's last audio stage + projection (26 M of 194 M parameters), backpropagation, 12 epochs, SpecAugment", "<b>95.2%</b>"]],
      [0.26, 0.56, 0.18], bold_first_col=True)
bullets(["Training on labelled clips adds about 8 points. Fine-tuning beats the probe by only 2 of 400 clips: say this honestly.",
         "Biggest gains: hen 0% → 100%, chirping birds 25% → 88%. Remaining mix-ups: laughing ↔ coughing, helicopter ↔ airplane.",
         "The fine-tuned classifier starts from the zero-shot text vectors, so training starts at zero-shot accuracy and improves.",
         "Runs in about 6 minutes on a free Colab T4. Curves and plots are in results/finetune/."])
box("“We first used CLAP zero-shot. Then we trained it: a linear probe on frozen features reached 94.7%, and fine-tuning "
    "its last audio stage reached 95.2%, up from 87.0% zero-shot on the ESC-50 test fold.”", "say")

h2("Deep learning experiment 2: training X-CLIP on Charades (notebook 07)")
p("<b>Charades</b> (AllenAI): 9,848 everyday indoor videos with timed action labels. We kept 12 classes, opening vs closing for "
  "door, window, refrigerator, closet/cabinet, laptop and book, and cut a 2-s clip (8 frames) from each action: 1,375 train, "
  "244 validation, 660 test clips (official test videos). Chance: 8.3% for 12 classes, 50% for opening vs closing.")
table([["Version", "12 classes", "Open vs close", "Our door video"],
       ["A. Zero-shot (the app today)", "21.4%", "45.8%", "6 of 14"],
       ["B. Linear probe", "27.3%", "53.2%", "7 of 14"],
       ["C. Fine-tuned (top layers, 23.6 M parameters, 6 epochs)", "<b>32.0%</b>", "<b>55.5%</b>", "<b>12 of 14</b>"]],
      [0.46, 0.16, 0.18, 0.2], bold_first_col=True)
bullets(["Training helps most on <b>our own door video</b>: zero-shot was worse than a coin toss (6 of 14), fine-tuned got 12 of 14.",
         "But it is hard: opening vs closing on Charades is only 55.5%, a little above chance.",
         "It <b>overfits</b>: training accuracy 89%, validation about 38%. 1,375 clips are too few for 23.6 M trainable weights.",
         "During the closing, the fine-tuned model is only just above 0.5, so the 12 of 14 rests on a thin margin.",
         "Clips are never played backwards as augmentation: that would turn “opening” into “closing”."])
box("“We also fine-tuned X-CLIP on Charades to learn opening vs closing. Accuracy went from 21% to 32%, and on our own door "
    "video the direction was right in 12 of 14 windows instead of 6. It overfits, so more data and regularisation are the next step.”", "say")

# 12
h1("12. What the results mean (the honest answer)")
steps([
    "<b>The paired test passes for both methods</b>, so on its own it cannot show which is better.",
    "<b>The overlap rule is stricter, and that pays off:</b> 4% vs 11% false matches, and no “wrong time” mistakes (0 of 8 vs 2 of 8). "
    "This answers the research question: checking overlap in time does reduce false matches.",
    "<b>The price is recall:</b> 8 of 10 real matches vs 10 of 10. A sound at the very end of a closing (8.9 s) found no door event to overlap.",
    "<b>The weak part is the door detector, not the overlap idea.</b> X-CLIP sees “something moves at the door” but cannot tell opening from closing "
    "(mean scores 0.141 closing, 0.142 opening, 0.138 still).",
    "<b>Sounds are the strong part:</b> dog bark F1 1.00, gunshot 0.83, and free-text search 18 of 18 — which is why the app is useful on real videos.",
])
box("The overlap rule cuts false matches, as the scope predicted. It can only be as good as the action detector, and our door detector is the "
    "limit — so the next step is a better action model.")

# 13
h1("13. Limitations")
bullets([
    "Only <b>one door video</b>, used in both validation and test clips.",
    "Sounds are clean effects mixed onto <b>silence</b>; real recordings with background noise are harder.",
    "Ground-truth sound times and refinement use the same loudness rule, so timing <b>with</b> refinement is optimistic (we also report it off).",
    "The free-text rule was chosen on the demo video because the validation clips were too easy to separate rules.",
    "Free text depends on the vocabulary: CLAP heard the rooster as “a siren” in 23 of 40 windows (it still ranked “a rooster crowing” first).",
    "Videos longer than 60 s are cut; the system only checks timing, not which event caused the other.",
])

# 14
h1("14. Future work")
table([["Weakness", "Planned fix"],
       ["Door closing not lined up / opening vs closing", "A fine-tuned action model or a door-state classifier; “doors opening” and “nothing moves” prompts."],
       ["Event edges", "<b>Hysteresis:</b> start an event at a high threshold, keep it going while the score stays above a lower one."],
       ["Sound timing needs the loudness trick", "Try <b>AST</b> (AudioSet classes such as “Gunshot, gunfire”, “Bark”) with shorter windows."],
       ["Easy validation clips", "Boundary clips (sounds near the end of a closing) and noisy copies of every clip."],
       ["Long videos", "Process in chunks and index hours of video; search across many videos."]],
      [0.38, 0.62], bold_first_col=True)

# 15
h1("15. The demo")
h2("Before the viva (about 30 minutes early)")
steps([
    "Open notebook <b>05_demo</b> in Colab, choose <b>Runtime → T4 GPU</b>, then <b>Run all</b> (about 6 minutes the first time).",
    "Wait until the last cell says <b>demo_documentary.mp4 → ready</b> (and the two doc clips).",
    "Open the page with the <b>Option A</b> link (or Option B inside the notebook, or the Option C trycloudflare link).",
    "Keep the Colab tab open and the laptop plugged in.",
])
h2("During the demo (about 5 minutes)")
table([["Do this", "Say this"],
       ["Pick <b>demo_documentary.mp4</b> under “or try a sample”, click <b>Load</b>, then click the <b>jet engine</b> example.",
        "“We typed a sound. The app jumps straight to the jet take-off — no fixed list of sounds.”"],
       ["Type <b>church bells</b>, then <b>a rooster crowing</b>.", "“Each one jumps to its scene. The timeline shows where the score is high.”"],
       ["Type <b>a dog barking</b>.", "“There is no dog in this video, so it says No match found instead of guessing.”"],
       ["Click <b>Picture</b> (next to Auto and Sound), type <b>an airplane</b>.", "“Now it searches what it sees, with the video model.”"],
       ["Pick <b>test_gun_B_doc_overlap</b>, type <b>Find the gunshot sound while the door closes</b>.",
        "“This is the project question. The gunshot at 24.1 s happens while the door closes, so it is returned.”"],
       ["Pick <b>test_gun_B_doc_wrongtime</b>, same question.", "“Here the shot comes after the door has closed: No match found.”"],
       ["(Optional) upload a short video from your phone.", "“Any format works; it is converted first.”"]],
      [0.45, 0.55])
box("For the timing question use only <b>gunshot</b> or <b>dog bark</b> with <b>door closes</b>. For free text, short clear sounds work best.", "warn")
h2("How to read the page (if asked about the interface)")
table([["Part of the page", "What it shows"],
       ["Left: video + timeline", "The clip, and under it the score over time: line = model score, dashed = threshold, bars = detected, red line = where the player is. Click the timeline to jump."],
       ["Right: search box", "Type any sound, or switch to Picture. The examples fill in a search with one click."],
       ["Right: Moments", "Each result as a card: time range, sound or picture, a confidence bar, and strong / likely. The red card is the moment playing."],
       ["Answer key (samples only)", "What is really in the clip and when. Each time is a link that jumps there, so you can check a result."],
       ["Colours", "Teal always means sound, amber means picture, red means the current moment, on the page and on the timeline."],
       ["Bottom strip", "How it works in three steps: listens (CLAP), watches (X-CLIP), jumps."]],
      [0.3, 0.7], bold_first_col=True)
box("If asked: the interface is plain HTML, CSS and JavaScript talking to our FastAPI server; the fonts are bundled, so it needs no internet beyond Colab.", "say")

# 16
h1("16. Viva questions and answers")
qa("1. What problem does your project solve?",
   "Finding the exact moment in a video when a sound happens — typed in your own words — and jumping to it; and, for the scope question, "
   "returning a sound only when it happens while an action happens, e.g. a gunshot while a door closes.")
qa("2. Why do you need two models?",
   "CLAP understands sound but cannot see; X-CLIP understands video but cannot hear. We need both, on one timeline.")
qa("3. What does zero-shot mean, and why did you use it?",
   "The models are used as they are; we only give text. We had no labelled data, and zero-shot is what lets a user type any sound.")
qa("3b. Did you train or fine-tune any model?",
   "Yes, in notebook 06. On ESC-50 (50 sound classes), a linear probe on frozen CLAP features reached 94.7% and fine-tuning CLAP's last "
   "audio stage reached 95.2% test accuracy, up from 87.0% zero-shot. The app still uses zero-shot CLAP so that any typed sound works.")
qa("3d. Why is X-CLIP's result so much lower than CLAP's?",
   "Opening vs closing is a harder problem: the same objects and motion appear in both, only the direction differs, and Charades "
   "videos are cluttered home recordings. We also had only 1,375 training clips, so the model overfits (89% train vs 38% validation).")
qa("3e. What does the X-CLIP training mean for your project?",
   "It targets our weakest part. On our own subway-door video, zero-shot X-CLIP got the direction right in 6 of 14 windows, "
   "the fine-tuned one in 12 of 14. With more data this would fix the door detector that limits the overlap rule.")
qa("3c. Why is fine-tuning only slightly better than the linear probe?",
   "CLAP's features are already very good, so a trained classifier on top gets most of the gain. With 1,200 training clips, "
   "unfreezing more layers adds little; 2 clips out of 400 is within run-to-run noise.")
qa("4. How does free-text search decide that a moment matches?",
   "The typed words must describe the window better than all 47 everyday sound descriptions in our vocabulary (top-1), with probability at "
   "least 0.3 against them. Silent windows never match.")
qa("5. Why not just take the highest-scoring moment?",
   "Then every search would return something, even for a dog in a video with no dog. The vocabulary gives the score something to lose against.")
qa("6. You chose the free-text rule on the demo video. Isn't that tuning on the answers?",
   "We chose it on the demo video, which is a development video, because the validation clips could not tell rules apart. "
   "The 19 test clips were not used; on them it found 18 of 18 and stayed clean in 18 of 20.")
qa("7. What exactly does “while” mean?",
   "The sound event and the action event must share some time: the later start must be before the earlier end. Touching does not count.")
qa("8. How is your method different from the baseline?",
   "The baseline averages the two scores at each moment, so one strong score can carry a weak one. Our rule needs both events detected separately and overlapping.")
qa("9. Did your method beat the baseline?",
   "On false matches, yes: 4.3% vs 10.9%, and 0 of 8 vs 2 of 8 on wrong-time questions. The baseline found more real matches (10 vs 8 of 10) and has the higher F1 (0.80 vs 0.73).")
qa("10. Why does your method miss some real matches?",
   "Because the door detector is weak. A bark at 8.9 s, at the very end of the first closing, found no door event to overlap with.")
qa("11. Why is door closing 0 of 38?",
   "X-CLIP reacts to motion at the door but cannot tell closing from opening, so its events never line up with the true 1.6-s closing at tIoU ≥ 0.5.")
qa("12. What is calibration, and why only on validation clips?",
   "Choosing thresholds and settings. Only validation clips, then everything was frozen, so the test result is not tuned on the answers.")
qa("13. What is tIoU and why 0.5?",
   "Shared time ÷ total covered time between our result and the true interval. 0.5 means more than half must agree; it is a common standard.")
qa("14. Why build your own clips?",
   "We place the sound ourselves, so we know the exact correct answer and can move it in time to test the timing rule. The downside: one scene, clean sounds.")
qa("15. What went wrong along the way?",
   "The first door annotation started at the warning lights, 1 s too early. We checked frames, moved it to frame 152, rebuilt the clips and re-ran everything.")
qa("16. Why do results drop to zero without boundary refinement?",
   "Events from 1-s windows are about 1 s long; a 0.3-s gunshot then has tIoU below 0.5. Refinement tightens start and end using loudness.")
qa("17. Isn't refinement cheating?",
   "It uses the same loudness rule as our ground truth, so timing is optimistic on clean clips. We say this openly, report results without it, and apply it to both methods.")
qa("18. What is the motion gate?",
   "We measure how much the picture changes across the 8 frames. If it barely changes, no action is allowed there. It raised door AUC from 0.61 to 0.89.")
qa("19. How fast is it?",
   "About 15 s to analyse a 30-s clip on a free T4 GPU. After that, searches reuse the saved embeddings.")
qa("20. Does it work on other videos?",
   "Free text worked on the demo documentary (four real scenes) and you can upload any video up to 60 s. We have not measured it on a large real dataset yet.")
qa("20b. Why did you design the interface this way?",
   "The task is finding a moment, so the video and its timeline get the most space and results are times you can click. "
   "Colours carry meaning (teal sound, amber picture, red current moment), and the answer key lets anyone check a result.")
qa("21. How does the web app run?",
   "A FastAPI server inside Google Colab with the GPU. The page is plain HTML and JavaScript, opened through Colab's link or a trycloudflare link.")
qa("22. What would you improve first?",
   "The action detector (a fine-tuned or dedicated door-state model), then hysteresis for event edges, and a larger real test set.")

# 17
h1("17. Cheat sheet — numbers to remember")
table([["Thing", "Number"],
       ["Max video length", "60 s (longer is cut); any format, converted"],
       ["Grid step · audio window · video window", "0.25 s · 1 s · 2 s with 8 frames"],
       ["Models", "CLAP (larger_clap_general) · X-CLIP (base-patch32) — zero-shot"],
       ["Door closings in our clips", "7.800–9.400 s and 23.800–25.400 s (frames 152–200)"],
       ["Paired test", "gunshot at 24.1 s → match · at 27.1 s → no match (both methods)"],
       ["Clips · questions", "29 clips (10 validation, 19 test) · 30 + 56 questions"],
       ["Thresholds", "gunshot 0.70 · dog bark 0.85 · door 0.85 · baseline 0.75 · motion gate 4.0"],
       ["Positive retrieval (overlap vs baseline)", "0.80 vs 1.00"],
       ["False-match rate (overlap vs baseline)", "0.043 vs 0.109 · wrong time 0 vs 0.25"],
       ["Precision / Recall / F1", "0.80 / 0.67 / 0.73 vs 0.67 / 1.00 / 0.80"],
       ["Recognition (F1)", "dog bark 1.00 · gunshot 0.83 · door 0.00"],
       ["Free text (test)", "18 of 18 found · 18 of 20 clean · vocabulary 47 sounds, p ≥ 0.3, top-1"],
       ["Demo documentary", "54 s: bells 0–15 · subway doors 15–24.1 · rooster 24.1–34.1 · jet 34.1–53.6"],
       ["Speed", "14.7 s per 30-s clip on a T4"],
       ["Training CLAP (ESC-50 test)", "zero-shot 87.0% · linear probe 94.7% · fine-tuned 95.2% (26 M parameters, 12 epochs)"],
       ["Training X-CLIP (Charades, 12 classes)", "21.4% → 27.3% → 32.0% · our door video 6 → 7 → 12 of 14 windows · overfits"]],
      [0.4, 0.6], bold_first_col=True)
box("One-line summary: two pretrained models look at every quarter-second; you can type any sound and jump to it, and for the timing "
    "question a sound counts only if it overlaps the action — which cut false matches from 11% to 4%.")

# ---------- build ----------
OUT = "/home/claude/viva/Video_Moment_Search_Viva_Guide.pdf"
doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="Video Moment Search — Viva Guide", author="Video Moment Search team")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=on_page)])
doc.build(story)
print("wrote", OUT)
