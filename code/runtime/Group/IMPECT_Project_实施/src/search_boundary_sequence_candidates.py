import json
import glob
import collections
import pathlib

base = pathlib.Path("Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events")
out = pathlib.Path("Group/IMPECT_Project_实施/cases")
files = sorted(base.glob("*.json"))
selected = {}
counts = collections.Counter()
used = collections.defaultdict(set)
terminal = {"OUT", "GOAL", "OWN_GOAL", "FINAL_WHISTLE", "OFFSIDE"}
restart = {"KICK_OFF", "THROW_IN", "FREE_KICK", "GOAL_KICK", "CORNER"}
own = {"PASS", "DRIBBLE", "SHOT", "RECEPTION", "GK_CATCH"}


def t(e):
    return e["gameTime"]["gameTimeInSec"]


def zone(e, part="start"):
    return (e.get(part) or {}).get("pitchPosition")


def front(e, part="start"):
    return zone(e, part) in {"FINAL_THIRD", "OPPONENT_BOX"}


def add(cat, p, d, i, j=None):
    if len(selected.get(cat, [])) >= 2 or p.stem in used[cat]:
        return
    lo = max(0, i - 3)
    hi = min(len(d), (j if j is not None else i) + 5)
    selected.setdefault(cat, []).append(
        {
            "matchId": int(p.stem.split("_")[1]),
            "focusIndexes": [d[i]["index"], d[j]["index"] if j is not None else d[i]["index"]],
            "windowStartIndex": d[lo]["index"],
            "windowEndIndex": d[hi - 1]["index"],
            "events": d[lo:hi],
        }
    )
    used[cat].add(p.stem)


for p in files:
    d = json.load(open(p))
    seqs = collections.defaultdict(list)
    for e in d:
        seqs[(e["periodId"], e["sequenceIndex"])].append(e)
    for k, es in seqs.items():
        counts["provider_sequences"] += 1
        teams = {e["squadId"] for e in es if e["actionType"] in own}
        if len(teams) > 1:
            counts["provider_sequences_multiple_own_action_teams"] += 1
    for i, e in enumerate(d):
        a = e["actionType"]
        squad = e["squadId"]
        atk = e.get("currentAttackingSquadId")
        seq = e["sequenceIndex"]
        if a in own and atk is not None and squad != atk:
            counts["own_action_squad_diff_currentAttacker"] += 1
            add("opponent_own_action_same_provider_attacker", p, d, i)
        if a in {"BLOCK", "CLEARANCE", "GK_SAVE"}:
            after = d[i + 1 : min(len(d), i + 12)]
            nextterm = next(
                (
                    j
                    for j, z in enumerate(after)
                    if z["actionType"] in terminal | restart | {"NO_VIDEO"}
                ),
                len(after),
            )
            same = next(
                (
                    j
                    for j, z in enumerate(after[:nextterm])
                    if z["actionType"] in own | {"LOOSE_BALL_REGAIN", "INTERCEPTION"}
                    and z["squadId"] == atk
                ),
                None,
            )
            if same is not None and squad != atk:
                counts[a + "_original_team_recovers_before_terminal"] += 1
                add(a.lower() + "_same_team_recovery", p, d, i, i + 1 + same)
        if a in {"LOOSE_BALL_REGAIN", "INTERCEPTION", "GROUND_DUEL"} and front(e):
            nx = d[i + 1] if i + 1 < len(d) else None
            if (
                nx
                and nx["squadId"] == squad
                and nx["actionType"] in {"PASS", "DRIBBLE", "SHOT", "CLEARANCE"}
                and nx["periodId"] == e["periodId"]
            ):
                counts["front_regain_then_same_team_disposal"] += 1
                add("front_regain_new_attack", p, d, i, i + 1)
        if (
            a == "PASS"
            and front(e)
            and not front(e, "end")
            and (e.get("pass") or {}).get("receiver", {})
        ):
            r = e["pass"]["receiver"]
            if r.get("type") == "TEAMMATE" and e.get("result") == "SUCCESS":
                for j in range(i + 1, min(len(d), i + 20)):
                    z = d[j]
                    if z["periodId"] != e["periodId"] or z["actionType"] in terminal | restart | {
                        "NO_VIDEO"
                    }:
                        break
                    if z["actionType"] in own and z["squadId"] != squad:
                        break
                    if (
                        z["squadId"] == squad
                        and z["actionType"] in {"PASS", "DRIBBLE"}
                        and not front(z)
                        and front(z, "end")
                    ):
                        counts["backpass_then_reentry_observed"] += 1
                        add("backpass_reentry_same_attack", p, d, i, j)
                        break
        if a == "SHOT":
            for j in range(i + 1, min(len(d), i + 18)):
                z = d[j]
                if (
                    z["periodId"] != e["periodId"]
                    or z["actionType"] in terminal | restart | {"NO_VIDEO"}
                    or t(z) - t(e) > 15
                ):
                    break
                if z["actionType"] == "SHOT" and z["squadId"] == squad:
                    counts["shot_rebound_same_team_shot_within_15s"] += 1
                    add("shot_save_rebound", p, d, i, j)
                    break
        if a == "GK_SAVE":
            prev = d[i - 1] if i else None
            if prev and prev["actionType"] != "SHOT":
                counts["gk_save_not_immediately_after_shot"] += 1
                add("gk_save_after_nonshot", p, d, i - 1, i)
        if a == "NO_VIDEO":
            prev = d[i - 1] if i else None
            nxt = d[i + 1] if i + 1 < len(d) else None
            if prev and prev["actionType"] in terminal:
                counts["no_video_immediately_after_known_terminal"] += 1
                add("gap_after_known_terminal", p, d, i - 1, i)
            elif prev and nxt and prev["actionType"] in own and nxt["actionType"] in own:
                counts["no_video_between_own_actions"] += 1
                add("gap_between_live_actions", p, d, i)
        if a == "FOUL" and i + 1 < len(d):
            nx = d[i + 1]
            counts["foul_next_" + nx["actionType"]] += 1
            if nx["actionType"] not in restart | terminal | {"NO_VIDEO", "RED_CARD"}:
                add("foul_without_immediate_restart", p, d, i, i + 1)
for k in selected:
    for n, c in enumerate(selected[k], 1):
        c["caseId"] = f"{k}_{n}"
json.dump(
    {
        "created": "2026-11-24",
        "source": "306 full raw event files",
        "counters": counts,
        "cases": selected,
    },
    open(out / "boundary_sequence_cases_2026-11-24.json", "w"),
    ensure_ascii=False,
    indent=2,
)
print(
    json.dumps(
        {"counters": counts, "case_categories": {k: len(v) for k, v in selected.items()}},
        ensure_ascii=False,
        indent=2,
    )
)
