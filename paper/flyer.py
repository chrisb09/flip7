"""Build the German A4 handout: python3 flyer.py (ReportLab, qrcode, Space Grotesk, Lato)."""
from math import cos, sin, pi
from pathlib import Path
from subprocess import check_output

import qrcode
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parent
URL = "https://paper.christian-f-brinkmann.de/flip7/"
AUTHORS = "Christian F. Brinkmann, Thomas Norrenbrock und Tobias H. Brinkmann"
W, H = A4
L, R = 37, W - 37
INK, BLUE, TEAL, MANGO = "#142445", "#244DC5", "#007667", "#FFCD4A"
CORAL, MINT, SKY, PALE = "#FF785E", "#A9EAD7", "#EAF0FF", "#F2F6FB"
GREY, LINE, WHITE = "#465777", "#CBD5E6", "#FFFFFF"
for alias, face in [("Title", "Space Grotesk:style=Bold"), ("Body", "Lato:style=Regular"),
                    ("Bold", "Lato:style=Bold"), ("Heavy", "Lato:style=Heavy")]:
    path = check_output(["fc-match", "-f", "%{file}", face], text=True)
    if face.split(":")[0].replace(" ", "") not in Path(path).stem:
        raise RuntimeError(f"Install {face} before building the flyer.")
    pdfmetrics.registerFont(TTFont(alias, path))


def text(x, y, s, size=12, font="Body", color=INK, align="left"):
    width = pdfmetrics.stringWidth(s, font, size)
    start = x - {"left": 0, "center": width / 2, "right": width}[align]
    assert 20 <= start and start + width < W - 20, s
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(start, H - y, s)


def lines(x, y, rows, size=12, leading=16, font="Body", color=INK, align="left"):
    for i, row in enumerate(rows):
        text(x, y + leading * i, row, size, font, color, align)


def box(x, y, w, h, r, color):
    c.setFillColor(HexColor(color))
    c.roundRect(x, H - y - h, w, h, r, stroke=0, fill=1)


def line(x, y, x2, y2, color=LINE, weight=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(weight)
    c.line(x, H - y, x2, H - y2)


def star(x, y, radius, color, points=4, angle=0):
    p = c.beginPath()
    for i in range(2 * points):
        a = i * pi / points + angle
        r = radius if i % 2 == 0 else radius * .31
        (p.moveTo if i == 0 else p.lineTo)(x + r * cos(a), H - y + r * sin(a))
    p.close()
    c.setFillColor(HexColor(color))
    c.drawPath(p, fill=1, stroke=0)


def card(x, y, width, angle, value, bg, fg, mini=False):
    """Original vector cards, with a white keyline between overlapping faces."""
    c.saveState()
    c.translate(x, H - y)
    c.rotate(angle)
    c.scale(width / 100, width / 100)
    c.setLineWidth(3.2 if not mini else 1.8)
    c.setStrokeColor(HexColor(WHITE))
    c.setFillColor(HexColor(bg))
    c.roundRect(-50, -68, 100, 136, 12, stroke=1, fill=1)
    c.setFillColor(HexColor(fg))
    c.setStrokeColor(HexColor(fg))
    if not mini:
        c.setLineWidth(1)
        c.roundRect(-43, -61, 86, 122, 7, stroke=1, fill=0)
        for _ in range(2):
            c.setFont("Title", 14)
            c.drawString(-38, 44, value or "+")
            c.setLineWidth(1.7)
            for dx, dy in [(0, 7), (6, 5), (8, 0)]:
                c.line(28 + dx * .45, 46 + dy * .45, 28 + dx, 46 + dy)
            c.rotate(180)
    if value:
        size = (75 if len(value) == 1 else 58) if not mini else (82 if len(value) == 1 else 64)
        c.setFont("Title", size)
        c.drawCentredString(0 if mini or value == "+6" else -5, -size * .355, value)
    else:
        shield = c.beginPath()
        shield.moveTo(-29, 22)
        shield.lineTo(0, 34)
        shield.lineTo(29, 22)
        shield.curveTo(29, -6, 27, -22, 0, -36)
        shield.curveTo(-27, -22, -29, -6, -29, 22)
        shield.close()
        c.drawPath(shield, stroke=0, fill=1)
        c.setStrokeColor(HexColor(bg))
        c.setLineWidth(7)
        c.line(-13, 1, -3, -9)
        c.line(-3, -9, 14, 10)
    c.restoreState()


def header(page, name):
    card(L + 8, 34, 13, 16, "", MANGO, INK, True)
    card(L + 16, 33, 14, -8, "7", BLUE, WHITE, True)
    text(L + 33, 39, "Flip 7", 16, "Title")
    line(L + 87, 28, L + 87, 41)
    text(L + 100, 38, name, 11, "Bold", GREY)
    text(R, 38, f"{page} / 2", 11, "Title", BLUE, "right")
    line(L, 54, R, 54)


def rule_chart():
    # Include everyone at the start of the game; verify the groups against the paper.
    groups = {}
    data = (ROOT / "expanded/results/matrix_rows.tex").read_text()
    for row in data.splitlines():
        n, _, limit = map(int, row.split("&")[:3])
        assert limit == min(29, 24 + n // 2)
        groups.setdefault(limit, []).append(n)
    assert list(groups) == [25, 26, 27, 28, 29]
    dx = (R - L) / len(groups)
    last = None
    for i, (limit, group) in enumerate(groups.items()):
        x, y = L + (i + .5) * dx, 495 - i * 14
        c.setDash(2, 4)
        line(x, y + 23, x, 524, "#9FAFD5", 1.2)
        c.setDash()
        if last:
            px, py = last
            line(px + 22, py, x - dx / 2, py, BLUE, 2.5)
            line(x - dx / 2, py, x - dx / 2, y, BLUE, 2.5)
            line(x - dx / 2, y, x - 22, y, BLUE, 2.5)
        last = x, y
        box(x - 24, y - 20, 48, 40, 10, BLUE)
        text(x, y + 8, str(limit), 23, "Title", WHITE, "center")
        people = str(group[0]) if len(group) == 1 else f"{group[0]}–{group[-1]}"
        text(x, 546, people, 16, "Title", INK, "center")
    line(L, 526, R, 526)
    text(L, 439, "Stopp ab", 12, "Heavy", BLUE)
    text(L, 454, "dieser Zahlensumme", 11, "Body", GREY)
    text(W / 2, 564, "Personen am Tisch", 11, "Bold", GREY, "center")


def front():
    header(1, "Am Spieltisch")
    text(L, 107, "Noch eine", 44, "Title")
    text(L, 158, "Karte?", 55, "Title", BLUE)
    lines(L, 185, ["Ihr spielt zu viert. Du kannst jetzt",
                   "31 Punkte sichern. Ziehst du eine Zahl",
                   "doppelt, sind alle 31 weg. Was tust du?"], 12.5, 17)
    for args in [(315, 153, 85, 18, "7", BLUE, WHITE),
                 (377, 139, 85, 6, "8", MINT, INK),
                 (439, 139, 85, -7, "10", MANGO, INK),
                 (501, 154, 85, -19, "+6", CORAL, INK)]:
        card(*args)
    star(296, 83, 10, MANGO)
    star(279, 87, 4, CORAL)
    star(539, 85, 9, TEAL)
    star(354, 218, 6, BLUE)

    box(L, 242, R - L, 87, 12, SKY)
    text(L + 16, 270, "Weiterziehen!", 20, "Title", BLUE)
    text(R - 17, 270, "7 + 8 + 10 = 25", 19, "Title", BLUE, "right")
    lines(L + 16, 293, ["Zu viert steigst du ab 26 aus. Deine Zahlenkarten ergeben erst 25. Karten wie +6",
                         "oder ×2 zählen mit, wenn du abrechnest. Für den Stopp lässt du sie außen vor."], 12, 16)
    text(L, 369, "Wann steigst du aus?", 26, "Title")
    lines(L, 392, ["Zähle alle mit, die zu Beginn der Partie dabei sind, auch dich selbst. Sobald deine",
                   "Zahlensumme den blauen Wert erreicht oder übersteigt, steigst du aus."], 12, 16)
    rule_chart()
    text(W / 2, 594, "Merkhilfe: 24 plus 1 für jedes volle Paar am Tisch. Bei 29 ist Schluss.",
         12.4, "Heavy", BLUE, "center")
    box(L, 615, R - L, 105, 13, INK)
    card(90, 667, 54, 12, "", MANGO, INK)
    star(125, 635, 6, MINT)
    star(54, 693, 4, WHITE)
    text(147, 643, "Zweite Chance? Zieh weiter!", 19, "Title", MANGO)
    lines(147, 665, ["Solange du die Karte hast, ziehst du auch über dem Stoppwert.",
                     "Eine doppelte Zahl kostet dich nur den Schutz. Musst du danach",
                     "noch weitere Karten ziehen, kannst du trotzdem leer ausgehen."], 11.7, 16, "Body", WHITE)
    text(L, 755, "99,6 %", 28, "Title", BLUE)
    lines(L + 116, 744, ["des optimalen Punkteschnitts erreichst du im Solomodell mit Stopp",
                         "bei 25 und der Schutzregel: 22,15 statt 22,25 Punkte pro Runde.",
                         "In diesem Modell haben Freeze und Flip Three keine Wirkung."], 11, 14, "Body", GREY)
    line(L, 788, R, 788)
    text(L, 808, "Flip 7   /   Die Faustregel für 3 bis 18 Personen", 10, "Bold", GREY)
    text(R, 808, "Auf der Rückseite: Welche Regel liegt vorn?", 10, "Heavy", BLUE, "right")
    c.showPage()


def bars():
    rows = (ROOT / "expanded/results/families_rows.tex").read_text().splitlines()
    assert len(rows) == 4
    for x, label in [(L, "Was zählt?"), (162, "Stopp ab"), (234, "Mit Schutz weiter?"), (352, "Gewonnene Partien")]:
        text(x, 174, label, 10.4, "Bold", GREY)
    line(L, 183, R, 183)
    for k, idx in enumerate([0, 2, 1, 3]):
        family, limit, rate, _ = [s.strip() for s in rows[idx].split("&")]
        protected = "+SC" in family
        y = 201 + k * 26
        color = BLUE if protected else "#8F9FBE"
        text(L, y + 3, "Nur Zahlen" if "Number-only" in family else "Alle Punkte", 12, "Bold")
        text(183, y + 3, limit, 12, "Bold", INK, "center")
        text(234, y + 3, "Ja" if protected else "Nein", 12, "Bold", BLUE if protected else GREY)
        box(352, y - 8, float(rate) * 7.7, 12, 3, color)
        text(R, y + 3, f"{float(rate):.2f} %".replace(".", ","), 12, "Heavy", INK, "right")


def qr(x, y, side):
    code = qrcode.QRCode(border=4, error_correction=qrcode.constants.ERROR_CORRECT_M)
    code.add_data(URL)
    grid = code.get_matrix()
    unit = side / len(grid)
    p = c.beginPath()
    for j, row in enumerate(grid):
        for i, dark in enumerate(row):
            if dark:
                p.rect(x + i * unit, H - y - (j + 1) * unit, unit + .03, unit + .03)
    c.setFillColor(HexColor(INK))
    c.drawPath(p, stroke=0, fill=1, fillMode=1)
    c.linkURL(URL, (x, H - y - side, x + side, H - y), relative=0)


def back():
    header(2, "Hinter den Zahlen")
    text(L, 100, "Welche Regel liegt vorn?", 37, "Title")
    star(519, 88, 14, MANGO)
    star(541, 79, 6, CORAL)
    lines(L, 124, ["Wir haben über 993 Millionen Partien simuliert. Im Vergleich dieser vier Strategien",
                   "gewann am häufigsten, wer nur Zahlen zählte und mit einer zweiten Chance weiterzog."], 12, 16)
    bars()
    lines(L, 306, ["Test mit gemischten Strategien. Für jede der vier Varianten wurde vorher ein eigener Stoppwert",
                   "gewählt. Alle Tischgrößen von 3 bis 18 zählen gleich viel. Die Quoten hängen von den Gegnern ab."],
          10.3, 13, "Body", GREY)
    box(L, 334, R - L, 75, 10, SKY)
    text(L + 15, 355, "Lohnt sich die Anpassung an die Tischgröße?", 14.4, "Title", BLUE)
    lines(L + 15, 373, ["In einem zweiten Test zählten alle nur Zahlen und zogen mit Schutz weiter. Wer den",
                         "Stoppwert anpasste, gewann rund 14 von 10.000 Partien mehr als mit festem Stopp",
                         "bei 27. Der Preis dafür: In 100 Runden platzte die eigene Hand etwa zweimal öfter."], 11.4, 14)
    text(L, 439, "Zweimal 24. Gleiche Aussichten?", 23, "Title")
    lines(L, 461, ["Nimm jeweils drei Karten aus einem vollen Stapel. In beiden Fällen würdest du bei 21 der",
                   "91 übrigen Karten platzen. Wie verändert sich dein Punktestand nach einem weiteren Zug?"], 11.6, 16)
    for x, values, score, color in [(L, (1, 11, 12), "−0,73", "#AB3728"), (310, (7, 8, 9), "+0,07", TEAL)]:
        for i, n in enumerate(values):
            card(x + 21 + 44 * i, 525, 36, 0, str(n), [BLUE, MINT, MANGO][i], WHITE if i == 0 else INK, True)
        text(x + 148, 525, score, 23, "Title", color)
        text(x + 148, 541, "Punkte im Mittel", 10.6, "Bold", GREY)
    line(W / 2, 499, W / 2, 551)
    lines(L, 573, ["Im Spiel gibt es elf 11er und zwölf 12er. Links kostet dich jede weitere 11 oder 12 die",
                   "Runde, rechts bringt sie viele Punkte. Freeze und Flip Three zählen hier als neutrale Züge."],
          11.4, 15)
    box(L, 611, R - L, 105, 12, INK)
    text(L + 16, 640, "201 : 202", 23, "Title", MANGO)
    text(L + 142, 639, "Wann solltest du die Regel brechen?", 16.7, "Title", WHITE)
    lines(L + 16, 663, ["Nur du bist noch dran. Du hast 151 Punkte und weitere 50 vor dir. Jemand hat schon 202",
                         "Punkte gesichert. Wenn du jetzt stoppst, verlierst du. Nur Weiterziehen lässt dir eine Chance."],
          11.1, 15, "Body", WHITE)
    text(L + 16, 700, "Offene Frage: Lohnt sich bei 120 : 190 mehr Risiko als bei 0 : 70 – trotz gleicher Lücke?", 11.3, "Heavy", MINT)
    qr(R - 77, 729, 82)
    text(L, 750, "Zur Studie mit Daten und Code", 14.5, "Title", BLUE)
    text(L, 769, AUTHORS, 10.4, "Bold")
    text(L, 786, "When to Stop in Flip 7: Exact Solo Theory and Multiplayer Simulation", 10.3, "Body", GREY)
    text(L, 804, URL.removeprefix("https://"), 10.7, "Bold", BLUE)
    c.linkURL(URL, (L, H - 808, R - 96, H - 734), relative=0)
    c.showPage()


if __name__ == "__main__":
    c = Canvas(str(ROOT / "flip7-flyer-de.pdf"), pagesize=A4, lang="de-DE", initialFontName="Body")
    c.setTitle("Flip 7 – Noch eine Karte? Eine Faustregel für den Spieltisch")
    c.setSubject("Stoppwerte, zweite Chance und Gewinnquoten bei Flip 7")
    c.setAuthor(AUTHORS)
    c.setLineCap(1)
    front()
    c.setLineCap(1)
    back()
    c.save()
