"""Reproducibly download official editions, parse sequential statutory sections."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from datetime import date

import httpx
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
SOURCES = [
    dict(id="CPA", act_name="Consumer Protection Act, 2019", aliases="consumer refund ecommerce e-commerce defective goods consumer commission",
         url="https://consumeraffairs.gov.in/public/upload/files/CP%20Act%202019_1732700731.pdf",
         edition="Gazette as enacted, 2019; commencement staggered", effective_date=None, start=0, last=107, file="cpa.pdf"),
    dict(id="BNS", act_name="Bharatiya Nyaya Sanhita, 2023", aliases="cheating fraud cyber scam criminal offence",
         url="https://www.mha.gov.in/files/documents/250883_english_01042024.pdf",
         edition="Gazette as enacted, 2023; 106(2) excluded from initial commencement", effective_date="2024-07-01", start=0, last=358, file="bns.pdf"),
    dict(id="MRC", act_name="Maharashtra Rent Control Act, 1999", aliases="rent rental tenant landlord tenancy deposit premises possession",
         url="https://cdnbbsr.s3waas.gov.in/s36a4cbdaedcbda0fa8ddc7ea32073c475/uploads/2025/09/202509291118283885.pdf",
         edition="Government of Maharashtra reprint as on 7 March 2025", effective_date="2000-03-31", start=4, last=60, file="rent.pdf"),
]
HEADER = re.compile(r"^\s*(\d{1,3})\.\s*(?=\S)")
CHAPTER = re.compile(r"^\s*CHAPTER\s+([IVXLCDM]+)\b", re.I)


def parse(pdf, source):
    reader = PdfReader(pdf)
    result = []
    section = 0
    chapter = ""
    current = None
    for page_number, page in enumerate(reader.pages, 1):
        if page_number <= source["start"]:
            continue
        for line in page.extract_text().splitlines():
            line = line.strip()
            if not line:
                continue
            match = HEADER.match(line)
            chapter_match = CHAPTER.match(line)
            if chapter_match:
                chapter = chapter_match.group(1)
                continue
            if match and int(match.group(1)) == section + 1 and section < source["last"]:
                if current:
                    result.append(current)
                section += 1
                current = dict(id=f'{source["id"]}:{section}', act_id=source["id"],
                               act_name=source["act_name"], section_number=str(section),
                               chapter=chapter, effective_date=None if source["id"]=="BNS" and section==106 else source["effective_date"],
                               edition=source["edition"], url=source["url"],
                               aliases=source["aliases"], page_start=page_number, page_end=page_number,
                               text=line)
            elif current:
                if section == source["last"] and re.match(r"^SCHEDULE\b", line, re.I):
                    result.append(current)
                    current = None
                    break
                current["text"] += "\n" + line
                current["page_end"] = page_number
    if current:
        result.append(current)
    if section != source["last"]:
        raise ValueError(f'{source["id"]}: extracted {section}/{source["last"]} sections; inspect formatting')
    return result


def build(pdf_dir: Path, output: Path, download=False):
    sections = []
    provenance = []
    pdf_dir.mkdir(exist_ok=True, parents=True)
    for source in SOURCES:
        path = pdf_dir / source["file"]
        if download and not path.exists():
            response = httpx.get(source["url"], follow_redirects=True, timeout=60)
            response.raise_for_status()
            if not response.content.startswith(b"%PDF"):
                raise ValueError(f"Not PDF: {source['url']}")
            path.write_bytes(response.content)
        items = parse(path, source)
        sections.extend(items)
        provenance.append({"act": source["act_name"], "url": source["url"],
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "section_count": len(items), "indexed_on": date.today().isoformat(),
                           "edition": source["edition"]})
    output.write_text(json.dumps({"sources": provenance, "sections": sections}, ensure_ascii=False, indent=2))
    return provenance


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pdf-dir", type=Path, default=ROOT / "pdfs")
    p.add_argument("--output", type=Path, default=ROOT / "corpus.json")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    print(json.dumps(build(args.pdf_dir, args.output, args.download), indent=2))
