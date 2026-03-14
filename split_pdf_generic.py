#!/usr/bin/env python3
"""
Generic PDF splitter for PYQ-style exam PDFs.

What it does
------------
Splits one or more PDFs into course-wise PDFs based on deterministic detection of
course section starts. You supply the course definitions at runtime instead of
hardcoding them in the script.

Key rules
---------
1) A course starts on the page where its own section marker / subject block is detected.
2) If a boundary page contains the end of one course and the start of the next,
   that page is kept in BOTH PDFs.
3) If the terminal page of a captured range appears to end with an incomplete
   MCQ/MSQ block (for example, fewer than 4 options are visible), the script can
   extend by one page deterministically.

Requirements
------------
    pip install pymupdf

Examples
--------
1) Using an external JSON config file:
    python split_pdf_generic.py May_2024.pdf --config courses.json --out-dir output

2) Using inline course definitions:
    python split_pdf_generic.py May_2024.pdf \
      --course "MLF=mlf|machine learning foundations" \
      --course "MLT=mlt|machine learning techniques" \
      --course "JAVA=java|programming concepts using java" \
      --course "APPDEV2=appdev2|application development 2|modern application development 2" \
      --out-dir output

3) Process all PDFs in a folder (PowerShell):
    Get-ChildItem -Filter *.pdf | ForEach-Object {
      python .\split_pdf_generic.py $_.FullName --config .\courses.json --out-dir output
    }

Config JSON format
------------------
{
  "courses": [
    {"name": "MLF", "aliases": ["mlf", "machine learning foundations"]},
    {"name": "MLT", "aliases": ["mlt", "machine learning techniques"]},
    {"name": "JAVA", "aliases": ["java", "programming concepts using java"]},
    {"name": "APPDEV2", "aliases": ["appdev2", "application development 2"]}
  ]
}
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import fitz  # PyMuPDF

SECTION_START_MARKERS = [
    "this is question paper for the subject",
    "are you sure you have to write exam for this subject",
]

TITLE_LINE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9&+()\- ]{1,80}$")
QUESTION_TYPE_RE = re.compile(r"question type\s*:\s*([A-Za-z]+)", re.I)
QUESTION_NUMBER_RE = re.compile(r"question number\s*:\s*(\d+)", re.I)
OPTION_ID_RE = re.compile(r"\b\d{10,}\.\b")


@dataclass
class CourseDef:
    name: str
    aliases: List[str]


@dataclass
class CourseRange:
    course: str
    start_page_1: int
    end_page_1: int
    matched_on_page_1: int
    detection_mode: str


def normalize_text(text: str) -> str:
    text = text.lower().replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_line(line: str) -> str:
    line = normalize_text(line)
    line = re.sub(r"[^a-z0-9&+()\- ]+", "", line)
    return line.strip()


def get_page_text(doc: fitz.Document, page_index: int) -> str:
    return doc[page_index].get_text("text")


def has_any_alias(norm_text: str, aliases: Sequence[str]) -> bool:
    return any(normalize_text(alias) in norm_text for alias in aliases)


def has_question_paper_marker(text: str) -> bool:
    norm = normalize_text(text)
    return all(marker in norm for marker in SECTION_START_MARKERS)


def has_section_metadata_block(text: str) -> bool:
    norm = normalize_text(text)
    return (
        "section id" in norm
        and "section number" in norm
        and "mandatory or optional" in norm
    )


def page_has_section_start(text: str) -> bool:
    return has_question_paper_marker(text) or has_section_metadata_block(text)


def page_title_lines(text: str) -> List[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    probe_lines = lines[:25] + lines[-25:]
    out: List[str] = []
    for line in probe_lines:
        if TITLE_LINE_RE.match(line):
            out.append(line)
    return out


def title_line_matches_course(text: str, course_name: str, aliases: Sequence[str]) -> bool:
    acceptable = {normalize_line(course_name), normalize_line(course_name).replace(" ", "")}
    for alias in aliases:
        acceptable.add(normalize_line(alias))
        acceptable.add(normalize_line(alias).replace(" ", ""))

    for line in page_title_lines(text):
        line_norm = normalize_line(line)
        if not line_norm:
            continue
        if line_norm in acceptable or line_norm.replace(" ", "") in acceptable:
            return True
    return False


def estimate_option_count(text: str) -> int:
    return len(OPTION_ID_RE.findall(text))


def last_question_type(text: str) -> Optional[str]:
    matches = QUESTION_TYPE_RE.findall(text)
    return matches[-1].upper() if matches else None


def last_question_number(text: str) -> Optional[int]:
    matches = QUESTION_NUMBER_RE.findall(text)
    return int(matches[-1]) if matches else None


def page_starts_new_question(text: str, last_qno: Optional[int]) -> bool:
    if last_qno is None:
        return False
    nums = [int(x) for x in QUESTION_NUMBER_RE.findall(text)]
    return any(n > last_qno for n in nums)


def looks_incomplete_terminal_page(text: str, min_options: int) -> bool:
    qtype = last_question_type(text)
    if qtype is None:
        return False
    if qtype in {"SA", "NAT", "COMPREHENSION", "INTEGER", "INT"}:
        return False
    if qtype in {"MCQ", "MSQ"}:
        return estimate_option_count(text) < min_options
    return False


def detect_section_start_runs(doc: fitz.Document) -> List[Tuple[int, int]]:
    texts = [get_page_text(doc, i) for i in range(doc.page_count)]
    candidates = {
        i
        for i, text in enumerate(texts)
        if has_question_paper_marker(text) or has_section_metadata_block(text)
    }
    if not candidates:
        return []

    runs: List[Tuple[int, int]] = []
    ordered = sorted(candidates)
    start = ordered[0]
    prev = ordered[0]
    for idx in ordered[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            runs.append((start, prev))
            start = prev = idx
    runs.append((start, prev))
    return runs


def detect_course_start_pages(doc: fitz.Document, course: CourseDef) -> List[Tuple[int, str]]:
    texts = [get_page_text(doc, i) for i in range(doc.page_count)]
    runs = detect_section_start_runs(doc)
    hits: List[Tuple[int, str]] = []

    for start, end in runs:
        run_text = "\n".join(texts[start : end + 1])
        norm = normalize_text(run_text)
        title_hit = any(
            title_line_matches_course(texts[i], course.name, course.aliases)
            for i in range(start, end + 1)
        )
        if has_any_alias(norm, course.aliases) or has_any_alias(norm, [course.name]) or title_hit:
            mode = "run-match"
            if has_question_paper_marker(run_text):
                mode = "question-paper-run"
            elif title_hit:
                mode = "title-line-run"
            hits.append((start, mode))

    if hits:
        return hits

    weak_hits: List[Tuple[int, str]] = []
    for i, text in enumerate(texts):
        norm = normalize_text(text)
        if (
            has_any_alias(norm, course.aliases)
            or has_any_alias(norm, [course.name])
            or title_line_matches_course(text, course.name, course.aliases)
        ):
            weak_hits.append((i, "alias-only-fallback"))
    return weak_hits


def detect_all_section_start_pages(doc: fitz.Document) -> List[int]:
    return [start for start, _ in detect_section_start_runs(doc)]


def refine_end_page_inclusive(
    doc: fitz.Document,
    start_idx: int,
    end_idx: int,
    next_section_start_idx: Optional[int],
    min_options: int,
) -> int:
    end_text = get_page_text(doc, end_idx)

    if page_has_section_start(end_text) and end_idx != start_idx:
        return end_idx

    if looks_incomplete_terminal_page(end_text, min_options) and end_idx + 1 < doc.page_count:
        candidate = end_idx + 1
        if next_section_start_idx is None or candidate <= next_section_start_idx:
            last_qno = last_question_number(end_text)
            next_text = get_page_text(doc, candidate)
            if not page_has_section_start(next_text) or page_starts_new_question(next_text, last_qno):
                return candidate

    return end_idx


def find_end_page_inclusive(
    doc: fitz.Document,
    start_idx: int,
    all_section_starts: Sequence[int],
    last_page_idx: int,
    min_options: int,
) -> int:
    next_section_start_idx: Optional[int] = None
    for p in all_section_starts:
        if p > start_idx:
            next_section_start_idx = p
            provisional_end = p
            break
    else:
        provisional_end = last_page_idx

    return refine_end_page_inclusive(doc, start_idx, provisional_end, next_section_start_idx, min_options)


def build_course_ranges(
    doc: fitz.Document,
    courses: Sequence[CourseDef],
    min_options: int,
) -> Tuple[List[CourseRange], Dict[str, List[Tuple[int, str]]], List[int]]:
    all_section_starts = detect_all_section_start_pages(doc)
    detections: Dict[str, List[Tuple[int, str]]] = {}
    ranges: List[CourseRange] = []

    for course in courses:
        hits = detect_course_start_pages(doc, course)
        detections[course.name] = hits
        if not hits:
            continue

        start_idx, mode = hits[0]
        end_idx = find_end_page_inclusive(doc, start_idx, all_section_starts, doc.page_count - 1, min_options)
        ranges.append(
            CourseRange(
                course=course.name,
                start_page_1=start_idx + 1,
                end_page_1=end_idx + 1,
                matched_on_page_1=start_idx + 1,
                detection_mode=mode,
            )
        )

    order = {course.name: i for i, course in enumerate(courses)}
    ranges.sort(key=lambda r: order.get(r.course, 10**9))
    return ranges, detections, all_section_starts


def write_split_pdf(src_pdf: Path, out_pdf: Path, start_page_1: int, end_page_1: int) -> None:
    with fitz.open(src_pdf) as src:
        out = fitz.open()
        out.insert_pdf(src, from_page=start_page_1 - 1, to_page=end_page_1 - 1)
        out.save(out_pdf)
        out.close()


def process_pdf(src_pdf: Path, out_dir: Path, courses: Sequence[CourseDef], min_options: int) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_stem = src_pdf.stem
    pdf_out_dir = out_dir / pdf_stem
    pdf_out_dir.mkdir(parents=True, exist_ok=True)

    with fitz.open(src_pdf) as doc:
        ranges, detections, all_section_starts = build_course_ranges(doc, courses, min_options)
        page_count = doc.page_count

    written_files: Dict[str, str] = {}
    for cr in ranges:
        filename = f"{pdf_stem}_{cr.course}_{cr.start_page_1:03d}-{cr.end_page_1:03d}.pdf"
        out_pdf = pdf_out_dir / filename
        write_split_pdf(src_pdf, out_pdf, cr.start_page_1, cr.end_page_1)
        written_files[cr.course] = str(out_pdf)

    report = {
        "source_pdf": str(src_pdf),
        "page_count": page_count,
        "courses": [{"name": c.name, "aliases": c.aliases} for c in courses],
        "min_options_for_mcq_completion": min_options,
        "detected_section_start_pages_1_based": [p + 1 for p in all_section_starts],
        "detections": {
            course_name: [{"page": p + 1, "mode": mode} for p, mode in hits]
            for course_name, hits in detections.items()
        },
        "ranges": [
            {
                "course": cr.course,
                "start_page": cr.start_page_1,
                "end_page": cr.end_page_1,
                "matched_on_page": cr.matched_on_page_1,
                "detection_mode": cr.detection_mode,
                "output_pdf": written_files.get(cr.course),
            }
            for cr in ranges
        ],
    }

    report_path = pdf_out_dir / f"{pdf_stem}_split_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_course_arg(raw: str) -> CourseDef:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(
            f"Invalid --course value: {raw!r}. Expected format NAME=alias1|alias2|alias3"
        )
    name, alias_blob = raw.split("=", 1)
    name = name.strip()
    aliases = [a.strip() for a in alias_blob.split("|") if a.strip()]
    if not name:
        raise argparse.ArgumentTypeError("Course name cannot be empty.")
    if not aliases:
        aliases = [name]
    return CourseDef(name=name.upper(), aliases=aliases)


def load_courses_from_config(config_path: Path) -> List[CourseDef]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    raw_courses = data.get("courses")
    if not isinstance(raw_courses, list) or not raw_courses:
        raise SystemExit("Config JSON must contain a non-empty 'courses' list.")

    courses: List[CourseDef] = []
    for item in raw_courses:
        if not isinstance(item, dict):
            raise SystemExit("Each item in 'courses' must be an object.")
        name = str(item.get("name", "")).strip()
        aliases = item.get("aliases", [])
        if not name:
            raise SystemExit("Each course in config must have a non-empty 'name'.")
        if not isinstance(aliases, list):
            raise SystemExit(f"Aliases for course {name!r} must be a list.")
        alias_list = [str(a).strip() for a in aliases if str(a).strip()]
        if not alias_list:
            alias_list = [name]
        courses.append(CourseDef(name=name.upper(), aliases=alias_list))
    return courses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split PDFs into course-wise PDFs using generic runtime course definitions."
    )
    parser.add_argument("pdfs", nargs="+", type=Path, help="Input PDF file(s)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("split_output"),
        help="Directory where split PDFs and JSON reports will be written",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to JSON config file containing the course definitions",
    )
    parser.add_argument(
        "--course",
        action="append",
        default=[],
        help="Inline course definition: NAME=alias1|alias2|alias3 . Repeat for multiple courses.",
    )
    parser.add_argument(
        "--min-options",
        type=int,
        default=4,
        help="Minimum options expected for MCQ/MSQ completion check. Default: 4",
    )
    return parser.parse_args()


def resolve_courses(args: argparse.Namespace) -> List[CourseDef]:
    courses: List[CourseDef] = []
    if args.config:
        if not args.config.exists():
            raise SystemExit(f"Config file not found: {args.config}")
        courses.extend(load_courses_from_config(args.config))
    if args.course:
        courses.extend(parse_course_arg(raw) for raw in args.course)

    if not courses:
        raise SystemExit(
            "Provide course definitions using --config courses.json or one/more --course arguments."
        )

    deduped: List[CourseDef] = []
    seen = set()
    for course in courses:
        if course.name in seen:
            continue
        seen.add(course.name)
        deduped.append(course)
    return deduped


def main() -> None:
    args = parse_args()
    courses = resolve_courses(args)

    summary: List[Dict[str, object]] = []
    for pdf in args.pdfs:
        if not pdf.exists():
            print(f"[SKIP] File not found: {pdf}")
            continue
        report = process_pdf(pdf, args.out_dir, courses, args.min_options)
        summary.append(report)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
