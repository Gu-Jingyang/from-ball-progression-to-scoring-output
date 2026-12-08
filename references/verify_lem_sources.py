"""Verify the table, code snapshots and task scopes used for the LEM comparison."""

import json
import re
from html import unescape
from email.utils import parsedate_to_datetime

AUTHOR_COMMIT = "056455037ef93932344da6cefa23bfd96bf62c17"
BENCHMARK_COMMIT = "0eddc88daf6b88318e5bf364e18e52051ed6ddf2"
PUBLISHER = "https://link.springer.com/article/10.1007/s40747-025-01965-y"
DOIS = {
    "mendesneves2024foundation": "10.1007/s10994-024-06606-y",
    "mendesneves2025unified": "10.1007/978-3-032-06129-4_21",
    "romero2026next": "10.1007/978-3-032-15165-0_5",
    "hong2026scoutgpt": "10.1007/978-3-032-37679-4_9",
}
SOURCES = {
    "mendesneves2024language": "https://arxiv.org/abs/2402.06820v2",
    "mendesneves2024lemcode": f"https://github.com/nvsclub/LargeEventsModel/commit/{AUTHOR_COMMIT}.patch",
    "openstarlab2025lemcode": f"https://api.github.com/repos/open-starlab/Event/commits/{BENCHMARK_COMMIT}",
    "hong2026eventgpt": "https://arxiv.org/abs/2512.17266v3",
}
FIELDS = {
    "yeung2025openstarlab": "table_6_evidence",
    "mendesneves2024lemcode": "implementation_evidence",
    "openstarlab2025lemcode": "implementation_evidence",
    "romero2026next": "task_evidence",
    "hong2026scoutgpt": "task_evidence",
    "hong2026eventgpt": "task_evidence",
    "chen2026dualstream": "task_evidence",
    "mendesneves2024language": "version_evidence",
}


def plain(html):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).split())


def benchmark_evidence(read_source):
    table, table_http = read_source(PUBLISHER + "/tables/6")
    paper, paper_http = read_source(PUBLISHER)
    datasets = {}
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", table.decode(), re.S):
        cells = [plain(td) for td in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", tr, re.S)]
        if len(cells) == 1 and cells[0].endswith(" dataset"):
            current = cells[0].split()[0]
            datasets[current] = {}
        elif cells and re.match(r"(?:MAJ|Seq2Event|NMSTPP|LEM_|FMS)", cells[0]):
            datasets[current][cells[0].split()[0]] = [float(c.replace(" ", "")) for c in cells[1:6]]
    results = {}
    for dataset, expected in [("Wyscout", [0.67, 0.20, 2.69]), ("StatsBomb", [0.66, 0.25, 2.07])]:
        scores = datasets[dataset]
        assert len(scores) == 6 and scores["LEM_3"][:3] == expected
        accuracy, f1, time_mae, x_mae, y_mae = scores["LEM_3"]
        leaders = [
            model
            for model, values in scores.items()
            if values[0] == max(v[0] for v in scores.values())
        ]
        assert "LEM_3" in leaders and f1 > max(v[1] for k, v in scores.items() if k != "LEM_3")
        assert time_mae < min(v[2] for k, v in scores.items() if k != "LEM_3")
        results[dataset] = {
            "action_accuracy": accuracy,
            "action_f1": f1,
            "time_mae": time_mae,
            "x_mae": x_mae,
            "y_mae": y_mae,
            "printed_accuracy_leaders": leaders,
            "printed_accuracy_joint_first": len(leaders) > 1,
        }
    citations = {}
    for variant, num, key, title in [
        (
            "LEM_1",
            40,
            "mendesneves2024foundation",
            "Towards a foundation large events model for soccer",
        ),
        (
            "LEM_3",
            41,
            "mendesneves2024language",
            "Forecasting events in soccer matches through language",
        ),
    ]:
        ref = re.search(rf'id="ref-CR{num}"[^>]*>(.*?)</p>', paper.decode(), re.S).group(1)
        assert title.casefold() in plain(ref).casefold()
        assert re.search(rf"{variant}.*?\[\s*{num}\s*\]", plain(table.decode()))
        citations[variant] = {"reference_number": num, "project_key": key, "title": title}
    return {
        "dataset_rows": results,
        "cited_papers": citations,
        "table": table_http,
        "paper": paper_http,
        "scope": "Published two-decimal results. These competition data, next-event outcomes and vocabularies differ from the local three-event IMPECT task.",
    }


def code_evidence(key, data, read_source):
    if key == "mendesneves2024lemcode":
        header = data[:500].decode()
        expected_sha = AUTHOR_COMMIT
        assert header.startswith(f"From {expected_sha} ")
        timestamp = parsedate_to_datetime(
            re.search(r"^Date: (.+)$", header, re.M).group(1)
        ).isoformat()
        notebook, source = read_source(
            f"https://raw.githubusercontent.com/nvsclub/LargeEventsModel/{AUTHOR_COMMIT}/0331%20Simple%20LLM%20K3.ipynb"
        )
        assert "llm_v1_tokens_v2_k3" in notebook.decode()
        files = {"author_k3_notebook": source}
    else:
        git = json.loads(data)
        expected_sha = BENCHMARK_COMMIT
        assert git["sha"] == expected_sha
        timestamp = git["commit"]["committer"]["date"]
        root = f"https://raw.githubusercontent.com/open-starlab/Event/{BENCHMARK_COMMIT}/event/sports/soccer/"
        files = {}
        for path, snippets in [
            (
                "models/LEM.py",
                ("param.requires_grad = False", "self.action_model(x)", "torch.cat((x, x_action)"),
            ),
            ("models/LEM_action.py", ("class LEM_action", "nn.Sigmoid()")),
            (
                "utils/LEM_cost_function.py",
                (
                    "BCEL_action_loss = torch.nn.BCELoss()",
                    "BCEL_continuous_loss = torch.nn.BCELoss()",
                ),
            ),
        ]:
            code, source = read_source(root + path)
            assert all(snippet in code.decode() for snippet in snippets)
            files[path] = source
    return {"commit": expected_sha, "committed_on": timestamp, "files": files}


def attach_evidence(key, data, read_source):
    if key not in FIELDS:
        return {}
    if key == "yeung2025openstarlab":
        extra = benchmark_evidence(read_source)
    elif key in ("mendesneves2024lemcode", "openstarlab2025lemcode"):
        extra = code_evidence(key, data, read_source)
    elif key == "mendesneves2024language":
        text = plain(data.decode())
        assert "[v1] Fri, 9 Feb 2024" in text and "[v2] Fri, 26 Apr 2024" in text
        extra = {"v1": "2024-02-09", "cited_v2": "2024-04-26", "openstarlab_reference": 41}
    elif key == "romero2026next":
        page, source = read_source("https://biblio.ugent.be/publication/01K885GG3ZAY9PDF9ZSTYQC22A")
        text = plain(page.decode())
        assert all(
            term in text
            for term in (
                "Wyscout",
                "next action type",
                "does not substantially enhance predictive performance",
            )
        )
        assert json.loads(data)["message"]["published-online"]["date-parts"] == [[2026, 1, 28]]
        extra = {
            "workshop": "MLSA 2025",
            "proceedings_first_online": "2026-01-28",
            "provider": "Wyscout",
            "prediction_targets": ["next action type"],
            "comparison": "History length and optional match, team, player and role representations. Longer history yielded a modest improvement. Identity embeddings did not substantially enhance prediction in this experiment.",
            "author_repository": source,
        }
    elif key == "hong2026eventgpt":
        version = plain(data.decode())
        assert "[v1] Fri, 19 Dec 2025" in version and "[v3] Mon, 16 Mar 2026" in version
        paper, source = read_source("https://arxiv.org/html/2512.17266v3")
        text = plain(paper.decode())
        assert all(
            term in text
            for term in (
                "Premier League",
                "22 on-pitch players",
                "100 events",
                "82.91%",
                "80.42%",
                "74.07%",
            )
        )
        extra = {
            "v1": "2025-12-19",
            "version_checked": "v3, 2026-03-16",
            "cohort": "Multi-season English Premier League, SPADL action episodes, fixed 22 on-pitch players and up to 100 events.",
            "event_type_accuracy_percent": {
                "EventGPT": 82.91,
                "LEM Transformer": 80.42,
                "LEM": 74.07,
            },
            "full_text": source,
        }
    elif key == "hong2026scoutgpt":
        paper, source = read_source("https://arxiv.org/html/2603.15212v2")
        text = plain(paper.decode())
        assert all(
            term in text
            for term in ("K League 1 and 2", "player identity and match context", "29 action types")
        )
        assert json.loads(data)["message"]["published-online"]["date-parts"] == [[2026, 10, 17]]
        extra = {
            "proceedings_first_online": "2026-10-17",
            "volume_copyright": 2027,
            "cohort": "K League 1 and 2, 2021–2025. VERSA represents 29 action types. The model uses player identity and match context for event forecasting and player transfer simulations.",
            "full_text": source,
        }
    else:
        text = plain(data.decode())
        assert all(
            term in text
            for term in (
                "June 08, 2026 - June 12, 2026",
                "July 17, 2026",
                "Trajectory prediction",
                "Event prediction",
            )
        )
        extra = {
            "conference_dates": ["2026-06-08", "2026-06-12"],
            "online": "2026-07-17",
            "task": "Joint multi-agent trajectory and event prediction. Requires continuous trajectory inputs.",
        }
    return {FIELDS[key]: extra}
