"""Download and license-verify open-access PHM / turbofan papers into data/knowledge/raw/.

Every document's license is scraped and verified directly from its arXiv abstract page
before downloading the PDF. Papers without a verifiable Creative Commons or arXiv
perpetual distribution license are rejected and recorded in docs/SOURCES.md.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import httpx

from etl.config import REPO_ROOT

RAW_KNOWLEDGE_DIR = REPO_ROOT / "data" / "knowledge" / "raw"
SOURCES_MD_PATH = REPO_ROOT / "docs" / "SOURCES.md"
TARGET_DOCS = 26

SEARCH_QUERIES: list[tuple[str, str]] = [
    ('all:"C-MAPSS" AND all:"remaining useful life"', "C-MAPSS RUL modeling & benchmark methods"),
    ('all:"turbofan" AND all:"degradation" AND all:"RUL"', "Turbofan degradation modeling & RUL"),
    (
        'all:"predictive maintenance" AND all:"aircraft engine"',
        "Aircraft engine predictive maintenance",
    ),
    (
        'all:"gas turbine" AND all:"prognostics" AND all:"maintenance"',
        "Gas-turbine prognostics & maintenance decisions",
    ),
    (
        'all:"sensor fault" AND all:"turbofan" OR '
        '(all:"compressor" AND all:"degradation" AND all:"prognostics")',
        "Compressor/sensor degradation & fault diagnostics",
    ),
    (
        'all:"condition-based maintenance" AND all:"remaining useful life"',
        "Condition-based maintenance decision-making",
    ),
]

LICENSE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"creativecommons\.org/licenses/by-sa/4\.0", re.I), "CC BY-SA 4.0"),
    (re.compile(r"creativecommons\.org/licenses/by-nc-sa/4\.0", re.I), "CC BY-NC-SA 4.0"),
    (re.compile(r"creativecommons\.org/licenses/by-nc/4\.0", re.I), "CC BY-NC 4.0"),
    (re.compile(r"creativecommons\.org/licenses/by/4\.0", re.I), "CC BY 4.0"),
    (re.compile(r"creativecommons\.org/publicdomain/zero/1\.0", re.I), "CC0 1.0"),
    (
        re.compile(r"arxiv\.org/licenses/nonexclusive-distrib/1\.0", re.I),
        "arXiv perpetual non-exclusive 1.0",
    ),
]


def _search_arxiv(client: httpx.Client) -> list[dict[str, str]]:
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    seen: dict[str, dict[str, str]] = {}

    for query, topic_reason in SEARCH_QUERIES:
        url = (
            "https://export.arxiv.org/api/query?search_query="
            + urllib.parse.quote(query)
            + "&start=0&max_results=14&sortBy=relevance"
        )
        resp = client.get(url)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)

        for entry in root.findall("atom:entry", ns):
            id_node = entry.find("atom:id", ns)
            title_node = entry.find("atom:title", ns)
            pub_node = entry.find("atom:published", ns)
            if id_node is None or title_node is None or pub_node is None:
                continue
            raw_id = (id_node.text or "").strip().split("/")[-1]
            base_id = raw_id.split("v")[0]
            if base_id in seen:
                continue
            title = " ".join((title_node.text or "").split())
            published = (pub_node.text or "")[:10]
            seen[base_id] = {
                "arxiv_id": base_id,
                "title": title,
                "published": published,
                "abs_url": f"https://arxiv.org/abs/{base_id}",
                "pdf_url": f"https://arxiv.org/pdf/{base_id}.pdf",
                "reason": topic_reason,
            }
        time.sleep(0.4)

    return list(seen.values())


def _verify_license(client: httpx.Client, abs_url: str) -> tuple[str | None, str | None]:
    """Fetch arXiv abstract HTML and verify explicit license link."""
    resp = client.get(abs_url)
    resp.raise_for_status()
    html = resp.text

    # Isolate the license link section when present
    section_match = re.search(
        r'class="abs-license"[^>]*>.*?<a[^>]+href="([^"]+)"',
        html,
        re.S | re.I,
    )
    target = section_match.group(1) if section_match else html
    for pattern, label in LICENSE_PATTERNS:
        if pattern.search(target):
            return label, target if section_match else None
    return None, section_match.group(1) if section_match else None


def _is_valid_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 10_000:
        return False
    with path.open("rb") as fh:
        return fh.read(5) == b"%PDF-"


def main() -> None:
    RAW_KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    accepted: list[dict[str, str]] = []
    rejected: list[dict[str, str]] = []

    headers = {"User-Agent": "AutoSenseAI-RAG-Curator/1.0 (educational predictive maintenance)"}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=45.0) as client:
        candidates = _search_arxiv(client)
        print(f"[info] discovered {len(candidates)} unique arXiv candidates")

        for item in candidates:
            if len(accepted) >= TARGET_DOCS:
                break
            arxiv_id = item["arxiv_id"]
            try:
                lic_label, _lic_url = _verify_license(client, item["abs_url"])
                if not lic_label:
                    rejected.append(
                        {
                            "title": item["title"],
                            "url": item["abs_url"],
                            "reason": "Could not verify CC or arXiv-permitted license on abs page",
                        }
                    )
                    print(f"  [reject] {arxiv_id}: unverified license")
                    continue

                pdf_path = RAW_KNOWLEDGE_DIR / f"arxiv_{arxiv_id}.pdf"
                if not _is_valid_pdf(pdf_path):
                    pdf_resp = client.get(item["pdf_url"])
                    pdf_resp.raise_for_status()
                    pdf_path.write_bytes(pdf_resp.content)
                    if not _is_valid_pdf(pdf_path):
                        pdf_path.unlink(missing_ok=True)
                        rejected.append(
                            {
                                "title": item["title"],
                                "url": item["pdf_url"],
                                "reason": "Downloaded file failed PDF magic-byte/size validation",
                            }
                        )
                        print(f"  [reject] {arxiv_id}: invalid PDF")
                        continue

                record = {
                    "doc_key": f"arxiv_{arxiv_id}",
                    "filename": pdf_path.name,
                    "title": item["title"],
                    "url": item["abs_url"],
                    "pdf_url": item["pdf_url"],
                    "license": lic_label,
                    "published": item["published"],
                    "date_retrieved": today,
                    "reason": item["reason"],
                }
                accepted.append(record)
                print(
                    f"  [ok {len(accepted):02d}/{TARGET_DOCS}] {arxiv_id} | {lic_label} | "
                    f"{pdf_path.stat().st_size // 1024} KB"
                )
                time.sleep(0.35)
            except Exception as exc:  # noqa: BLE001
                rejected.append(
                    {
                        "title": item["title"],
                        "url": item["abs_url"],
                        "reason": f"Fetch error: {type(exc).__name__}",
                    }
                )
                print(f"  [reject] {arxiv_id}: {exc}")

    # Save local gitignored manifest for ingestion script
    (RAW_KNOWLEDGE_DIR / "manifest.json").write_text(
        json.dumps({"retrieved_at": today, "accepted": accepted, "rejected": rejected}, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# AutoSense AI — Verified Knowledge Sources (Sprint 4 RAG)",
        "",
        f"Last retrieved: `{today}` · Total ingested-eligible documents: **{len(accepted)}** "
        f"· Rejected: **{len(rejected)}**.",
        "",
        "Every document below had its license verified directly from its arXiv abstract page "
        "before download. Raw PDFs are stored locally in `data/knowledge/raw/` (gitignored).",
        "",
        "## Accepted Sources",
        "",
        "| # | ID | Title | URL | License | Date Retrieved | Why Included |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, doc in enumerate(accepted, start=1):
        clean_title = doc["title"].replace("|", "/")
        lines.append(
            f"| {i} | `{doc['doc_key']}` | {clean_title} | {doc['url']} | "
            f"`{doc['license']}` | {doc['date_retrieved']} | {doc['reason']} |"
        )

    lines.extend(
        [
            "",
            "## Rejected / Skipped Sources",
            "",
            "| Title | URL | Reason |",
            "|---|---|---|",
        ]
    )
    if rejected:
        for rej in rejected:
            lines.append(f"| {rej['title'].replace('|', '/')} | {rej['url']} | {rej['reason']} |")
    else:
        lines.append("| *(none during this run)* | — | All checked candidates verified |")

    SOURCES_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] wrote {SOURCES_MD_PATH} ({len(accepted)} accepted, {len(rejected)} rejected)")


if __name__ == "__main__":
    main()
