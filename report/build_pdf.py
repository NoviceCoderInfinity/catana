"""Render report/REPORT.md to report/report.html and report/report.pdf (A4, single column, 11 pt).

    python report/build_pdf.py

Handles the Markdown subset the report uses: headings, paragraphs, bullet and numbered lists,
pipe tables, **bold**, *italic* and `code`. Prints the PDF with headless Brave/Chrome.
"""
import html
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BROWSERS = ["/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
CSS = """
@page { size: A4; margin: 16mm 17mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 11pt; line-height: 1.32; color: #111; }
h1 { font-size: 16pt; margin: 0 0 2pt; }
h2 { font-size: 12.5pt; margin: 9pt 0 3pt; }
p { margin: 3pt 0; text-align: justify; }
ul, ol { margin: 2pt 0 2pt 0; padding-left: 15pt; }
li { margin: 1.5pt 0; text-align: justify; }
table { border-collapse: collapse; margin: 4pt 0; font-size: 11pt; }
th, td { border-bottom: 0.5pt solid #999; padding: 1.5pt 6pt; text-align: left; }
th { border-bottom: 0.8pt solid #333; }
code { font-family: Menlo, monospace; font-size: 10pt; }
.sub { color: #444; margin-bottom: 6pt; }
"""


def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![*\w])\*([^*]+)\*(?![*\w])", r"<i>\1</i>", s)
    return s


def convert(md):
    out, lines, i = [], md.split("\n"), 0
    para = []

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para.clear()
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            flush(); i += 1; continue
        if ln.startswith("# "):
            flush(); out.append(f"<h1>{inline(ln[2:])}</h1>"); i += 1; continue
        if ln.startswith("## "):
            flush(); out.append(f"<h2>{inline(ln[3:])}</h2>"); i += 1; continue
        if ln.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr>")
            for r in rows[2:]:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
            out.append("</table>")
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.) (.*)", ln)
        if m:
            flush()
            tag = "ol" if m.group(2)[0].isdigit() else "ul"
            items = []
            while i < len(lines):
                m = re.match(r"^(\s*)([-*]|\d+\.) (.*)", lines[i])
                if m:
                    items.append(m.group(3)); i += 1
                elif lines[i].startswith("  ") and lines[i].strip() and items:
                    items[-1] += " " + lines[i].strip(); i += 1
                else:
                    break
            out.append(f"<{tag}>" + "".join(f"<li>{inline(t)}</li>" for t in items) + f"</{tag}>")
            continue
        para.append(ln.strip()); i += 1
    flush()
    return "\n".join(out)


def main():
    md = open(os.path.join(HERE, "REPORT.md")).read()
    body = convert(md)
    body = body.replace("<p>Team catana.", '<p class="sub">Team catana.', 1)
    doc = f"<!doctype html><html><head><meta charset='utf-8'><title>Report</title><style>{CSS}</style></head><body>{body}</body></html>"
    html_path = os.path.join(HERE, "report.html")
    pdf_path = os.path.join(HERE, "report.pdf")
    open(html_path, "w").write(doc)
    browser = next((b for b in BROWSERS if os.path.exists(b)), None)
    if browser is None:
        sys.exit("no Chromium browser found; open report.html and print to PDF")
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", "file://" + html_path],
                   check=True, capture_output=True, timeout=120)
    pages = len(re.findall(rb"/Type\s*/Page[^s]", open(pdf_path, "rb").read()))
    print(f"wrote {pdf_path}: {pages} pages")


if __name__ == "__main__":
    main()
