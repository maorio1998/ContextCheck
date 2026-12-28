"""Replay public v1/v2 replies and check v3 composition and grading offline."""

from collections import Counter
from pathlib import Path
import json
from cc import challenge, core, horizon, prism, suite


def main():
    runs = json.loads((Path(__file__).parent / "examples/muse.json").read_text(encoding="utf8"))
    for pos, run in enumerate(runs, 1):
        cases = suite.build(run["profile"], run["seed"])
        if run["version"] != suite.VERSION or len(cases) != len(run["items"]):
            raise ValueError("Incompatible suite or missing items")
        outcomes = []
        for case, result in zip(cases, run["items"]):
            if (
                case["id"] != result["case_id"]
                or case["max_tokens"] * run["multiplier"] != result["max_tokens"]
                or case["input_chars"] != result["input_chars"]
            ):
                raise ValueError("Case or budget mismatch")
            if result["finish_reason"] == "length":
                outcome = "truncated"
            elif result["finish_reason"] != "stop":
                outcome = "error"
            elif not result["text"].strip():
                outcome = "empty"
            else:
                outcome = "pass" if suite.grade(case, result["text"])["pass"] else "fail"
            if result["status"] != outcome:
                raise ValueError(f"Grading mismatch in {case['id']}")
            outcomes.append(outcome)
        print(
            f"#{pos}: {run['profile']:8} x{run['multiplier']}  {outcomes.count('pass')}/{len(cases)} passed; {outcomes.count('truncated')} truncated"
        )
        if run["profile"] == "full":
            for result in run["items"]:
                if result["case_id"] in ("lookup", "revision"):
                    print(
                        f"  {result['case_id']:10} {result['status']:10} {result['completion_tokens']} / {result['max_tokens']} tokens"
                    )


def check_advanced():
    data = json.loads((Path(__file__).parent / "examples/challenge.json").read_text(encoding="utf8"))
    if data["version"] != challenge.VERSION:
        raise ValueError("Challenge version changed")

    def check(case, row):
        if row["max_tokens"] != case["max_tokens"]:
            raise ValueError("Mismatched limit")
        if row["finish_reason"] == "length":
            status = "truncated"
        elif row["finish_reason"] == "stop":
            status = "pass" if suite.grade(case, row["text"])["pass"] else "fail"
        else:
            raise ValueError("Unknown finish reason")
        if row["status"] != status:
            raise ValueError("Unexpected result")
        return status

    questions = suite.build(data["profile"], data["seed"])
    if [q["id"] for q in questions] != [i["case_id"] for i in data["items"]]:
        raise ValueError("Mismatched cases")
    statuses = [check(q, i) for q, i in zip(questions, data["items"])]
    print("V2 challenge:", statuses.count("pass"), "passed,", statuses.count("truncated"), "truncated")
    trial = data["pilot"]
    cases = {c["id"]: c for c in suite.build(trial["profile"], trial["seed"])}
    for key, row in trial["muse"].items():
        result = check(cases[key], row)
        separate = suite.grade(cases[key], trial["isolated_no_tool_sessions"][key])
        if not separate["pass"]:
            raise ValueError("Unexpected pilot grade")
        print(key, "Muse", result, "| isolated, no matching budget: pass")


def check_complete():
    """Check the published forms against the original question banks, without a model."""
    seed = 42
    sources = (
        suite.build("full", seed)
        + suite.build("expert", seed)
        + prism.build(seed)
        + horizon.build(seed)
        + suite.build("stress", seed)
    )
    originals = {q["id"]: q for q in sources}
    if len(originals) != 81 or len(sources) != 81:
        raise ValueError("Missing or duplicate source questions")

    for profile, copies in (("complete", 1), ("repeat", 3)):
        questions = core.cases(profile, seed)
        budget = sum(q["max_tokens"] for q in questions)
        if core.version(profile) != "3.0.0" or budget != 498688 * copies:
            raise ValueError(f"Unexpected version or budget for {profile}")
        counts = Counter(q.get("template", q["id"]) for q in questions)
        if counts != {key: copies for key in originals}:
            raise ValueError(f"Unexpected coverage for {profile}")
        for q in questions:
            source = originals[q.get("template", q["id"])]
            if q["max_tokens"] != source["max_tokens"] or q["category"] != source["category"]:
                raise ValueError(f"Changed budget or category for {q['id']}")
            if copies == 1 and (q["messages"], q["expected"]) != (source["messages"], source["expected"]):
                raise ValueError(f"Changed prompt or expected answer for {q['id']}")
            if not suite.grade(q, suite.answer(q))["pass"]:
                raise ValueError(f"Failed to grade reference answer for {q['id']}")
        print(f"V3 {profile}: {len(questions)} reference answers verified, {budget:,} token budget")


if __name__ == "__main__":
    main()
    check_advanced()
    check_complete()
