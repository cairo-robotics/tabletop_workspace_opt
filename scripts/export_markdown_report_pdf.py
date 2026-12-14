#!/usr/bin/env python3
"""Export the supplemental Markdown report to a self-contained print PDF."""

import argparse
import base64
import html
import mimetypes
import re
import subprocess
from pathlib import Path


CSS = r"""
@page { size: Letter; margin: 0.68in 0.72in 0.70in; }
* { box-sizing: border-box; }
body {
  margin: 0 auto; max-width: 8.1in; color: #17212b; background: white;
  font-family: "DejaVu Sans", "Noto Sans CJK JP", Arial, sans-serif;
  font-size: 10.2pt; line-height: 1.47;
}
h1, h2, h3 { color: #15324b; break-after: avoid-page; page-break-after: avoid; }
h2 + ul { break-inside: avoid; page-break-inside: avoid; }
h1 { font-size: 22pt; line-height: 1.15; margin: 0 0 18pt; border-bottom: 3px solid #2f7199; padding-bottom: 9pt; }
h2 { font-size: 16pt; margin: 22pt 0 8pt; border-bottom: 1px solid #a8c1d1; padding-bottom: 4pt; }
h3 { font-size: 12.2pt; margin: 15pt 0 5pt; }
p { margin: 5pt 0 8pt; orphans: 3; widows: 3; break-inside: avoid; page-break-inside: avoid; }
ul, ol { margin: 5pt 0 9pt 20pt; padding-left: 8pt; }
li { margin: 2.5pt 0; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.8pt; background: #eef3f6; padding: 1px 3px; border-radius: 3px; }
.math-display {
  margin: 10pt auto; padding: 7pt 10pt; text-align: center; font-family: "DejaVu Serif", serif;
  font-size: 12pt; font-style: italic; background: #f5f8fa; border-left: 3px solid #6c9ab6;
  break-inside: avoid; page-break-inside: avoid;
}
.math-inline { font-family: "DejaVu Serif", serif; font-style: italic; white-space: nowrap; }
table { width: 100%; border-collapse: collapse; margin: 9pt 0 13pt; font-size: 8.7pt; break-inside: avoid; page-break-inside: avoid; }
thead { display: table-header-group; }
tr { break-inside: avoid; page-break-inside: avoid; }
th { background: #dceaf2; color: #17384d; font-weight: 700; }
th, td { border: 1px solid #9eb4c1; padding: 4.5pt 5pt; text-align: left; vertical-align: top; }
tbody tr:nth-child(even) { background: #f5f8fa; }
figure { margin: 12pt auto 15pt; text-align: center; break-inside: avoid; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 6.45in; object-fit: contain; }
figcaption { color: #52636f; font-size: 8.8pt; margin-top: 4pt; }
hr { border: 0; border-top: 1px solid #b9c9d2; margin: 18pt 0; }
.source-note { color: #60717c; font-size: 8pt; margin-top: 18pt; border-top: 1px solid #ccd7dd; padding-top: 5pt; }
"""


DISPLAY_MATH = {
    r"d_i = \frac{g_i-s}{\lVert g_i-s\rVert}.": "dᵢ = (gᵢ − s) / ‖gᵢ − s‖",
    r"m_i = \min_{j\ne i}\cos^{-1}(d_i^\top d_j),": "mᵢ = minⱼ≠ᵢ cos⁻¹(dᵢᵀdⱼ)",
    r"J_{obs}=\frac{1}{N}\sum_i m_i.": "Jₒᵦₛ = (1/N) Σᵢ mᵢ",
}


def image_data_uri(path):
    mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return "data:{};base64,{}".format(mime, payload)


def inline(text, base_dir):
    tokens = {}

    def protect(value):
        key = "@@TOKEN{}@@".format(len(tokens))
        tokens[key] = value
        return key

    def image(match):
        alt, target = match.group(1), match.group(2)
        path = (base_dir / target).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return protect('<figure><img src="{}" alt="{}"><figcaption>{}</figcaption></figure>'.format(
            image_data_uri(path), html.escape(alt), html.escape(alt)))

    text = re.sub(r"!\[([^]]*)\]\(([^)]+)\)", image, text)
    text = re.sub(r"`([^`]+)`", lambda m: protect("<code>{}</code>".format(html.escape(m.group(1)))), text)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: protect(
        '<span class="math-inline">{}</span>'.format(html.escape(
            m.group(1).replace(r"\rho", "ρ").replace("J_{obs}", "Jₒᵦₛ")))) , text)
    text = html.escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    for key, value in tokens.items():
        text = text.replace(key, value)
    return text


def table_block(lines, base_dir):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    header = rows[0]
    body = rows[2:]
    output = ["<table><thead><tr>"]
    output.extend("<th>{}</th>".format(inline(cell, base_dir)) for cell in header)
    output.append("</tr></thead><tbody>")
    for row in body:
        output.append("<tr>")
        output.extend("<td>{}</td>".format(inline(cell, base_dir)) for cell in row)
        output.append("</tr>")
    output.append("</tbody></table>")
    return "".join(output)


def markdown_to_html(markdown, base_dir):
    lines = markdown.splitlines()
    output = []
    paragraph = []
    list_type = None

    def flush_paragraph():
        if paragraph:
            text = " ".join(part.strip() for part in paragraph)
            rendered = inline(text, base_dir)
            output.append(rendered if rendered.startswith("<figure>") else "<p>{}</p>".format(rendered))
            paragraph.clear()

    def close_list():
        nonlocal list_type
        if list_type:
            output.append("</{}>".format(list_type))
            list_type = None

    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if stripped == "\\[":
            flush_paragraph(); close_list()
            content = []
            index += 1
            while index < len(lines) and lines[index].strip() != "\\]":
                content.append(lines[index].strip())
                index += 1
            raw = "".join(content)
            output.append('<div class="math-display">{}</div>'.format(
                html.escape(DISPLAY_MATH.get(raw, raw))))
        elif re.match(r"^#{1,3} ", stripped):
            flush_paragraph(); close_list()
            level = len(stripped) - len(stripped.lstrip("#"))
            output.append("<h{0}>{1}</h{0}>".format(level, inline(stripped[level + 1:], base_dir)))
        elif stripped == "---":
            flush_paragraph(); close_list(); output.append("<hr>")
        elif stripped.startswith("|") and index + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-+", lines[index + 1]):
            flush_paragraph(); close_list()
            table_lines = [line, lines[index + 1]]
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index]); index += 1
            output.append(table_block(table_lines, base_dir))
            index -= 1
        elif re.match(r"^[-*] ", stripped) or re.match(r"^\d+\. ", stripped):
            flush_paragraph()
            wanted = "ul" if stripped[0] in "-*" else "ol"
            if list_type != wanted:
                close_list(); output.append("<{}>".format(wanted)); list_type = wanted
            content = re.sub(r"^(?:[-*]|\d+\.)\s+", "", stripped)
            output.append("<li>{}</li>".format(inline(content, base_dir)))
        elif not stripped:
            flush_paragraph(); close_list()
        else:
            paragraph.append(stripped)
        index += 1
    flush_paragraph(); close_list()
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output_pdf")
    parser.add_argument("--keep-html", action="store_true")
    parser.add_argument("--chrome", default="/usr/bin/google-chrome")
    args = parser.parse_args()

    source = Path(args.input).resolve()
    output_pdf = Path(args.output_pdf).resolve()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    output_html = output_pdf.with_suffix(".print.html")
    body = markdown_to_html(source.read_text(encoding="utf-8"), source.parent)
    document = """<!doctype html><html><head><meta charset="utf-8"><title>{}</title>
<style>{}</style></head><body>{}<div class="source-note">Generated from {}</div></body></html>""".format(
        html.escape(source.stem), CSS, body, html.escape(source.name))
    output_html.write_text(document, encoding="utf-8")
    command = [
        args.chrome, "--headless", "--no-sandbox", "--disable-gpu",
        "--disable-dev-shm-usage", "--no-pdf-header-footer",
        "--print-to-pdf={}".format(output_pdf), output_html.as_uri(),
    ]
    subprocess.run(command, check=True)
    if not args.keep_html:
        output_html.unlink()
    print(output_pdf)


if __name__ == "__main__":
    main()
