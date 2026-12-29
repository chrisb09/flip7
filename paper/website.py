"""Build a static, offline edition of flip7.tex in site/."""
from html import escape
from pathlib import Path
import re
import shutil
from string import Template
import subprocess

from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
SITE = ROOT / "site"


def convert(tex):
    # Adapt IEEEtran's print-only constructs before Pandoc parses the tables.
    tex = re.sub(r"\\csname @@input\\endcsname (\S+)", lambda m: (ROOT / m[1]).read_text(), tex)
    tex = tex.replace(r"\rm N", r"\mathrm{N}").replace("{table*}", "{table}").replace("{figure*}", "{figure}")
    tex = tex.replace(r"\begin{abstract}", r"\section{Abstract}").replace(r"\end{abstract}", "")
    tex = re.sub(r"\\appendix\[(.+?)\]", r"\\section{Appendix}\n\\subsection{\1}", tex)
    tex = re.sub(r"\\includegraphics\[.*?\]\{(.*?)\.pdf\}", r"\\includegraphics{\1.svg}", tex)
    tex = re.sub(r"\\cmidrule.*\n", "", tex)
    refs = (ROOT / "references.tex").read_text()
    keys = re.findall(r"\\bibitem\{(.*?)\}", refs)
    refs = re.sub(r"\\begin\{thebibliography\}\{\d+\}", r"\\section{References}\n\\begin{enumerate}", refs)
    refs = re.sub(r"\\bibitem\{.*?\}", r"\\item", refs).replace("{thebibliography}", "{enumerate}")
    tex = tex.replace(r"\input{references}", refs)
    html = subprocess.check_output(
        ["pandoc", "-f", "latex", "-t", "html5", "--mathml", "--section-divs",
         "--shift-heading-level-by=1", "--wrap=none", "--fail-if-warnings"],
        cwd=ROOT, input=tex, text=True)
    # Keep punctuation attached to inline formulas on narrow screens.
    doc = BeautifulSoup(re.sub(r"</math>(?=[,.;:])", "</math>\u2060", html), "html.parser")
    for ref in doc.select('a[href="#sec:lookup"]'):
        ref.string = doc.find(id="sec:lookup").h3.get_text()
    for i, item in enumerate(doc.select("#references li"), 1):
        item["id"] = f"ref-{i}"
    for cite in doc.select(".citation"):
        i = keys.index(cite["data-cites"]) + 1
        cite.name = "a"
        cite["href"] = f"#ref-{i}"
        cite.string = f"[{i}]"
    return doc


def illustrate(doc):
    for i, figure in enumerate(doc.select("figure"), 1):
        img = figure.img
        pdf = ROOT / Path(img["src"]).with_suffix(".pdf")
        svg = SITE / Path(img["src"]).name
        img["src"] = svg.name
        subprocess.run(["pdftocairo", "-svg", pdf, svg], check=True)
        # Reserve space so lazy loading doesn't move a linked section.
        with svg.open() as stream:
            size = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', stream.read(1024))
        img["width"], img["height"] = [round(float(n)) for n in size.groups()]
        img["alt"] = f"Figure {i}: {figure.figcaption.get_text()}"
        img["loading"] = "lazy"
        img.wrap(doc.new_tag("a", href=svg.name, title="Open full-size figure"))
        figure.figcaption.insert(0, f"Figure {i}. ")


def tables(doc):
    for i, table in enumerate(doc.select("table"), 1):
        container = table.parent
        caption = table.caption.extract()
        caption.name = "p"
        caption["class"] = "caption"
        caption["id"] = f"table-{i}"
        caption.insert(0, f"Table {i}. ")
        container.insert(0, caption)
        table["aria-labelledby"] = caption["id"]
        table.wrap(doc.new_tag("div", attrs={
            "class": "scroll", "tabindex": "0", "role": "region", "aria-labelledby": caption["id"]
        }))


def main():
    SITE.mkdir(exist_ok=True)
    subprocess.run(["latexmk", "-pdf", "-silent", "-interaction=nonstopmode", "-halt-on-error",
                    "flip7.tex"], cwd=ROOT, check=True)
    tex = (ROOT / "flip7.tex").read_text()
    title = re.search(r"pdftitle=\{(.+?)\}", tex)[1]
    authors = re.findall(r"\\IEEEauthorblockN\{(.*?)\}(?:\s*\\IEEEauthorblockA\{(.*?)\})?", tex, re.S)
    byline = []
    for name, info in authors:
        if not info:
            byline.append(f'<div>{escape(name.replace("~", " "))}</div>')
            continue
        institution, city, *contact = map(str.strip, info.split(r"\\"))
        name = escape(name.replace("~", " "))
        affiliation = f'<span>{escape(institution)}</span><span>{escape(city)}</span>'
        if contact:
            email, = contact
            assert "@" in email
            byline.append(f'<a href="mailto:{escape(email)}" title="{escape(email)}">'
                          f'{name}<svg aria-hidden="true"><use href="#mail"/></svg>{affiliation}</a>')
        else:
            byline.append(f'<div>{name}{affiliation}</div>')
    doc = convert(tex)
    illustrate(doc)
    tables(doc)
    sections = doc.select("section.level2")
    links = "".join(f'<a href="#{s["id"]}">{escape(s.h2.get_text())}</a>' for s in sections)
    assert len(byline) == 3 and len(sections) == 11
    assert doc.select_one("section#acknowledgment p")
    assert len(doc.select('math[display="block"]')) == tex.count(r"\begin{equation}")
    assert len(doc.select("figure img")) == 7 and len(doc.select("#references li")) == 8
    assert [len(t.select("tbody tr")) for t in doc.select("table")] == [5, 13, 7, 4, 12, 12, 16]
    for link in doc.select('a[href^="#"]'):
        assert doc.find(id=link["href"][1:]), link
    heading, subtitle = title.split(": ", 1)
    page = Template((WEB / "index.html").read_text()).substitute(
        title=escape(title), heading=escape(heading), subtitle=escape(subtitle),
        citation_authors="\n  ".join(f'<meta name="citation_author" content="{escape(name.replace("~", " "))}">'
                                     for name, _ in authors),
        authors="".join(byline), contents=links, article=str(doc),
        repository=escape(doc.find("a", string="project repository")["href"]))
    for asset in ["base.css", "navigation.css", "style.css", "theme.js", "monogram.svg", "favicon.svg", "hand.svg"]:
        shutil.copyfile(WEB / asset, SITE / asset)
    shutil.copyfile(ROOT / "flip7.pdf", SITE / "flip7.pdf")
    (SITE / "index.html").write_text(page)
    print(SITE / "index.html")


if __name__ == "__main__":
    main()
