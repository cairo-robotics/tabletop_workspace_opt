#!/usr/bin/env python3
"""Package a Markdown report and its local images into a Typora-ready ZIP."""

import argparse
import re
import shutil
import zipfile
from pathlib import Path


IMAGE_PATTERN = re.compile(r"!\[([^]]*)\]\(([^)]+)\)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output_zip")
    parser.add_argument("--package-name", default="supplemental_environment_design_report")
    args = parser.parse_args()

    source = Path(args.input).resolve()
    output_zip = Path(args.output_zip).resolve()
    staging_root = output_zip.parent / ("." + args.package_name + "_staging")
    package_root = staging_root / args.package_name
    images_dir = package_root / "images"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    images_dir.mkdir(parents=True)

    markdown = source.read_text(encoding="utf-8")
    copied = []

    def replace(match):
        alt, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "data:")):
            return match.group(0)
        image_path = (source.parent / target).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        destination = images_dir / image_path.name
        suffix = 2
        while destination.exists() and destination.read_bytes() != image_path.read_bytes():
            destination = images_dir / (image_path.stem + "_{}".format(suffix) + image_path.suffix)
            suffix += 1
        shutil.copy2(str(image_path), str(destination))
        copied.append(destination)
        return "![{}](images/{})".format(alt, destination.name)

    packaged_markdown = IMAGE_PATTERN.sub(replace, markdown)
    report_path = package_root / "README.md"
    with open(report_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(packaged_markdown)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(output_zip), "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package_root.rglob("*")):
            if path.is_file():
                archive.write(str(path), str(path.relative_to(staging_root)))
    shutil.rmtree(staging_root)
    print("{}\nimages={}".format(output_zip, len(copied)))


if __name__ == "__main__":
    main()
