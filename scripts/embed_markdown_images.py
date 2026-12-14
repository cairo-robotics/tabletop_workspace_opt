#!/usr/bin/env python3
"""Create a self-contained Markdown file by embedding local images as data URIs."""

import argparse
import base64
import mimetypes
import re
from pathlib import Path


IMAGE_PATTERN = re.compile(r"!\[([^]]*)\]\(([^)]+)\)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()

    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    markdown = source.read_text(encoding="utf-8")
    embedded = []

    def replace(match):
        alt, target = match.group(1), match.group(2)
        if target.startswith(("data:", "http://", "https://")):
            return match.group(0)
        image_path = (source.parent / target).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        mime = mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"
        payload = base64.b64encode(image_path.read_bytes()).decode("ascii")
        embedded.append(str(image_path))
        # HTML image tags are more reliably supported for long data URIs than
        # Markdown image syntax in Typora and common Markdown renderers.
        return '<img alt="{}" src="data:{};base64,{}" style="max-width:100%;height:auto;" />'.format(
            alt.replace('"', "&quot;"), mime, payload)

    result = IMAGE_PATTERN.sub(replace, markdown)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(result)
    print("{}\nembedded_images={}".format(output, len(embedded)))


if __name__ == "__main__":
    main()
