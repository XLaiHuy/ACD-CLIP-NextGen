"""Fetch and verify primary arXiv metadata and HTML section/equation availability."""

from __future__ import annotations

import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

NEXTGEN_ROOT = Path(__file__).resolve().parent.parent

ARXIV_IDS = [
    "2508.07819",  # ACD-CLIP (Ma et al., ICASSP 2026)
    "2310.18961",  # AnomalyCLIP (Zhou et al., ICLR 2024)
    "2407.15795",  # AdaCLIP (Cao et al., ECCV 2024)
    "2503.06661",  # AA-CLIP (Ma et al., CVPR 2025)
    "2507.19949",  # AF-CLIP (Fang et al., ACM MM 2025)
    "2508.03447",  # CoPS (Chen et al., CVPR 2025)
    "2608.03681",  # KeepAD (Hou et al., 2026)
    "2309.16588",  # Vision Transformers Need Registers (Darcet et al., ICLR 2024)
    "2401.17868",  # Conv-LoRA (Zhong et al., ICLR 2024)
    "2101.03697",  # RepVGG (Ding et al., CVPR 2021)
    "2302.08106",  # RepAdapter (Luo et al., 2023)
    "2210.09461",  # ToMe (Bolya et al., ICLR 2023)
]


def fetch_arxiv_api(ids: list[str]) -> list[dict]:
    url = f"https://export.arxiv.org/api/query?id_list={','.join(ids)}&max_results={len(ids)}"
    req = urllib.request.Request(url, headers={"User-Agent": "NextGen-ACD-CLIP-Research-Verifier/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_bytes = resp.read()

    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(xml_bytes)
    records = []
    for entry in root.findall("atom:entry", ns):
        raw_id = entry.findtext("atom:id", default="", namespaces=ns)
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1]
        base_id = re.sub(r"v\d+$", "", arxiv_id)
        title = re.sub(r"\s+", " ", entry.findtext("atom:title", default="", namespaces=ns)).strip()
        summary = re.sub(r"\s+", " ", entry.findtext("atom:summary", default="", namespaces=ns)).strip()
        published = entry.findtext("atom:published", default="", namespaces=ns)
        updated = entry.findtext("atom:updated", default="", namespaces=ns)
        comment = entry.findtext("arxiv:comment", default="", namespaces=ns) or ""
        authors = [
            a.findtext("atom:name", default="", namespaces=ns).strip()
            for a in entry.findall("atom:author", ns)
        ]
        records.append({
            "arxiv_id": base_id,
            "versioned_id": arxiv_id,
            "url": f"https://arxiv.org/abs/{base_id}",
            "title": title,
            "authors": authors,
            "published": published,
            "updated": updated,
            "comment": re.sub(r"\s+", " ", comment).strip(),
            "abstract": summary,
        })
    return records


def check_html_sections(base_id: str) -> dict:
    url = f"https://arxiv.org/html/{base_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "NextGen-ACD-CLIP-Research-Verifier/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status != 200:
                return {"html_available": False, "status": resp.status, "headings": []}
            html = resp.read(600_000).decode("utf-8", errors="ignore")
            headings = re.findall(r"<h[1-4][^>]*>(.*?)</h[1-4]>", html, flags=re.DOTALL | re.IGNORECASE)
            clean_headings = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", h)).strip() for h in headings]
            clean_headings = [h for h in clean_headings if h][:25]
            return {
                "html_available": True,
                "status": resp.status,
                "url": url,
                "headings": clean_headings,
            }
    except Exception as exc:
        return {"html_available": False, "error": str(exc), "headings": []}


def main() -> int:
    records = fetch_arxiv_api(ARXIV_IDS)
    for rec in records:
        rec["html_check"] = check_html_sections(rec["arxiv_id"])

    out_path = NEXTGEN_ROOT / "outputs" / "literature" / "verified_arxiv_metadata.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Verified {len(records)} arXiv records -> {out_path}")
    for rec in records:
        print(f"- {rec['arxiv_id']}: {rec['title']} | authors={len(rec['authors'])} | html={rec['html_check']['html_available']} | comment={rec['comment'][:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
