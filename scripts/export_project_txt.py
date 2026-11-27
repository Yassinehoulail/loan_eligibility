"""Export the project's readable files into one review-friendly text file."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "PROJECT_CONTENT.txt"
INCLUDED_NAMES = {".gitignore"}
INCLUDED_SUFFIXES = {".py", ".md", ".txt", ".html", ".css", ".ini", ".toml", ".json"}
EXCLUDED_PARTS = {".git", "__pycache__", ".pytest_cache", ".venv", "data"}


def should_include(path: Path) -> bool:
    if path == OUTPUT or any(part in EXCLUDED_PARTS for part in path.parts):
        return False
    return path.name in INCLUDED_NAMES or path.suffix.lower() in INCLUDED_SUFFIXES


def main() -> None:
    readable_files = sorted(
        (path for path in ROOT.rglob("*") if path.is_file() and should_include(path)),
        key=lambda path: path.relative_to(ROOT).as_posix().lower(),
    )
    skipped_files = sorted(
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file()
        and path != OUTPUT
        and not should_include(path)
        and not any(part in {".git", "__pycache__", ".pytest_cache", ".venv"} for part in path.parts)
    )

    sections = [
        "CLEARPATH LOANS - PROJECT CONTENT EXPORT",
        "Generated from the workspace source files.",
        "Readable source files are included below; binary/runtime files are listed at the end.",
        "",
    ]
    for path in readable_files:
        relative = path.relative_to(ROOT).as_posix()
        sections.extend(
            [
                "=" * 88,
                f"FILE: {relative}",
                "=" * 88,
                path.read_text(encoding="utf-8"),
                "",
            ]
        )

    sections.extend(["=" * 88, "FILES NOT EMBEDDED AS TEXT", "=" * 88])
    if skipped_files:
        sections.extend(skipped_files)
    else:
        sections.append("None")

    OUTPUT.write_text("\n".join(sections), encoding="utf-8")
    print(f"Created {OUTPUT}")
    print(f"Included readable files: {len(readable_files)}")
    print(f"Listed skipped files: {len(skipped_files)}")


if __name__ == "__main__":
    main()
