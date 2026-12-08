# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3
"""Verify bibliography metadata and primary source reachability; writes only here."""

import argparse
import concurrent.futures
import hashlib
import json
import urllib.request
from datetime import date
from html import unescape
from pathlib import Path
import re
from urllib.parse import urlencode
import sys

sys.dont_write_bytecode = True
import verify_lem_sources as lem

OUT = Path(__file__).resolve().parent
DOIS = {
    "yeung2025openstarlab": "10.1007/s40747-025-01965-y",
    "yeung2024tactics": "10.20965/jrm.2024.p0603",
    "yeung2025neural": "10.1007/s10489-024-05996-9",
    "lecoz2026semimarkov": "10.1038/s41598-026-52938-1",
    "demir2025conference": "10.1007/978-3-032-06167-6_4",
    "demir2026dec": "10.1007/s42979-026-04903-y",
    "misuric2026topics": "10.1515/jqas-2025-0154",
    "buldu2019barcelona": "10.1038/s41598-019-49969-2",
    "fagiolo2007directed": "10.1103/PhysRevE.76.026107",
    "fernandez2019effectiveness": "10.1177/1747954119855361",
    "fernandez2016styles": "10.1080/02640414.2016.1169309",
    "spelta2026geometry": "10.1093/jrsssc/qlaf060",
    "lloyd1982least": "10.1109/TIT.1982.1056489",
    "rousseeuw1987silhouettes": "10.1016/0377-0427(87)90125-7",
    "hubert1985comparing": "10.1007/BF01908075",
    "pei2001prefixspan": "10.1109/ICDE.2001.914830",
    "decroos2018tactics": "10.1145/3219819.3219832",
    "decroos2019vaep": "10.1145/3292500.3330758",
    "bang2005doubly": "10.1111/j.1541-0420.2005.00377.x",
    "chernozhukov2018double": "10.1111/ectj.12097",
    "deb2024augmented": "10.1177/22150218241290988",
    "friedman2001greedy": "10.1214/aos/1013203451",
}
SOURCES = {
    "chen2026dualstream": "https://www.jstage.jst.go.jp/article/pjsai/JSAI2026/0/JSAI2026_4O1IS2a06/_article/-char/en",
    "li2026phase": "https://arxiv.org/abs/2606.09289v4",
    "xie2016dec": "https://proceedings.mlr.press/v48/xieb16.html",
    "amezouwui2025sequences": "https://arxiv.org/abs/2511.14297",
    "feydy2019sinkhorn": "https://proceedings.mlr.press/v89/feydy19a.html",
    "gorishniy2025tabm": "https://arxiv.org/abs/2410.24210",
    "agrawal1994fast": "https://www.vldb.org/conf/1994/P487.PDF",
    "sklearn_hgb": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html",
    "sklearn_kmeans": "https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html",
    "pedregosa2011scikit": "https://jmlr.org/papers/v12/pedregosa11a.html",
    "impect_open_data": "https://raw.githubusercontent.com/ImpectAPI/open-data/d412b35943340d50867a48deddf64fb7b65c6191/README.md",
    "impect_docs": "https://raw.githubusercontent.com/ImpectAPI/open-data/d412b35943340d50867a48deddf64fb7b65c6191/Documentation.pdf",
    "impect_kpis": "https://raw.githubusercontent.com/ImpectAPI/open-data/d412b35943340d50867a48deddf64fb7b65c6191/data/kpi_definitions.json",
}

DOIS.update(lem.DOIS)
SOURCES.update(lem.SOURCES)


def read_source(url):
    req = urllib.request.Request(url, headers={"User-Agent": "DM-course-source-verification/1.0"})
    with urllib.request.urlopen(req, timeout=40) as response:
        data = response.read()
        return data, {
            "url": url,
            "resolved_url": response.url,
            "status": response.status,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "content_type": response.headers.get("Content-Type", ""),
        }


def amezouwui_versions(arxiv_page):
    """Version and publication evidence for one bibliographic work, with three auxiliary lookups."""
    commit = "304c414604ea8c3e1b459fd7fd020d164b39ada3"
    repo = "koffi-amezouwui/football-event-sequence-clustering"
    title = "Model-Based Clustering of Football Event Sequences: A Marked Spatio-Temporal Point Process Mixture Approach"
    urls = [
        f"https://raw.githubusercontent.com/{repo}/{commit}/README.md",
        f"https://api.github.com/repos/{repo}/commits/{commit}",
        "https://api.crossref.org/journals/1467-9876/works?"
        + urlencode(
            {
                "query.title": title,
                "query.author": "Amezouwui",
                "rows": 20,
                "select": "DOI,title,type",
            }
        ),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        (readme, readme_http), (git_bytes, git_http), (registry_bytes, registry_http) = pool.map(
            read_source, urls
        )
    journal = re.search(r"^\*\*Journal:\*\*\s*\*([^*]+)\*", readme.decode(), re.M).group(1)
    revision = re.search(
        r"^\*\*Revision submitted:\*\*\s*(\w+ 20\d\d)", readme.decode(), re.M
    ).group(1)
    git = json.loads(git_bytes)
    assert (
        git["sha"] == commit
        and revision == "September 2026"
        and "Statistical Society Series C" in journal
    )
    section = re.search(
        r'<div class="submission-history">(.*?)</div>', arxiv_page.decode(), re.S
    ).group(1)
    history = re.findall(
        r"\[(v\d+)\]\s*([A-Z][a-z]+,\s*\d+\s+[A-Za-z]+\s+\d{4})",
        unescape(re.sub("<[^>]+>", " ", section)),
    )
    assert ("v1", "Tue, 18 Nov 2025") in history
    registry = json.loads(registry_bytes)["message"]

    def normalize(s):
        return re.sub(r"[^a-z0-9]+", "", s.casefold())

    matches = [
        item["DOI"]
        for item in registry["items"]
        if any(normalize(t) == normalize(title) for t in item.get("title", []))
    ]
    return {
        "implementation_basis": "arXiv:2511.14297v1, equations (1)–(4)",
        "arxiv_submission_history": [{"version": v, "date": d} for v, d in history],
        "author_revision": {
            "submission_month": revision,
            "journal_named_by_authors": journal,
            "additional_revision_analyses_named": "analysis_revision_additional.R"
            in readme.decode(),
            "source": readme_http,
        },
        "author_code": {
            "commit": commit,
            "committed_utc": git["commit"]["committer"]["date"],
            "source": git_http,
        },
        "journal_registry_search": {
            "scope": "Crossref records for JRSS Series C, author and title query; up to 20 candidates",
            "candidate_count": registry["total-results"],
            "exact_title_dois": matches,
            "publication_status": "exact_title_found_in_registry"
            if matches
            else "formal_publication_unconfirmed",
            "source": registry_http,
        },
    }


def fetch(item):
    key, url, kind = item
    try:
        b, provenance = read_source(url)
        value = {"key": key, **provenance, "kind": kind}
        if kind == "doi_metadata":
            m = json.loads(b)["message"]
            value["metadata"] = {
                k: m.get(k)
                for k in [
                    "DOI",
                    "title",
                    "author",
                    "container-title",
                    "published-print",
                    "published-online",
                    "issued",
                    "page",
                    "volume",
                    "issue",
                    "URL",
                ]
            }
        if key == "impect_kpis":
            value["checked_kpi"] = [
                {"id": x["id"], "name": x["name"], "label": x["details"]["label"]}
                for x in json.loads(b)
                if x.get("id") == 82
            ]
        if key == "amezouwui2025sequences":
            value["version_evidence"] = amezouwui_versions(b)
        value.update(lem.attach_evidence(key, b, read_source))
        return value
    except Exception as e:
        return {"key": key, "url": url, "status": "ERROR", "error": str(e), "kind": kind}


items = [(k, "https://api.crossref.org/works/" + v, "doi_metadata") for k, v in DOIS.items()] + [
    (k, v, "primary_source") for k, v in SOURCES.items()
]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--retry-errors",
    action="store_true",
    help="Retry unavailable or new records and retain successful lookups from this date",
)
args = parser.parse_args()
previous = OUT / "source_verification.json"
prior = json.loads(previous.read_text()) if args.retry_errors and previous.is_file() else {}
saved = {
    r["key"]: r
    for r in prior.get("records", [])
    if r["status"] == 200 and prior.get("checked_on") == date.today().isoformat()
}
if "version_evidence" not in saved.get("amezouwui2025sequences", {}):
    saved.pop("amezouwui2025sequences", None)
for key, evidence in lem.FIELDS.items():
    if evidence not in saved.get(key, {}):
        saved.pop(key, None)
missing = [item for item in items if item[0] not in saved or saved[item[0]]["url"] != item[1]]
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
    saved.update((r["key"], r) for r in ex.map(fetch, missing))
results = [saved[key] for key, _, _ in items]
output = {
    "checked_on": date.today().isoformat(),
    "metadata_source": "Crossref DOI registration metadata; primary provider/author/venue or official software sources",
    "records": results,
    "all_retrieved": all(isinstance(x["status"], int) and x["status"] == 200 for x in results),
}
(OUT / "source_verification.json").write_text(
    json.dumps(output, ensure_ascii=False, indent=2) + "\n"
)
for x in results:
    print(
        x["key"],
        x["status"],
        x.get("metadata", {}).get("title", []),
        x.get("metadata", {}).get("issued", {}),
    )
