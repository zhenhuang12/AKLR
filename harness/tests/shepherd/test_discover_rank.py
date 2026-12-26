"""What must never be handed out, what comes first, and that nothing an agent wrote can act on GitHub."""

import itertools
import json
import sys
from pathlib import Path

import pytest

RANK = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/discover/campaign/rank"
sys.path.insert(0, str(RANK))
import contract_facts  # noqa: E402
import overview  # noqa: E402
import rank  # noqa: E402

SITE = {"file": "sglang/srt/m.py", "line": 7, "function": "M.forward"}


def question(name, covers, share=0.01, ready="ready", review=True, **more):
    one = {
        "id": f"g1:{name}",
        "verdict": "route_missing",
        "covers": covers,
        "call_site": SITE,
        "args": [{"name": "x", "shape": [240, 5120], "dtype": "bfloat16"}],
        "takeover": {"contract": "gemm@1.0", "params": {"a": "x"}, "change": "attach a route"},
        "after_wiring": ready,
        "why": "it is a gemm",
        "cost": "one route",
        "risk": "none known",
        "not_served_because": {"says": "no route hangs here", "file": "sglang/srt/m.py", "line": 7},
        "plugin_rule": "ok",
        "plugin_rule_basis": "it calls no aiter",
    } | more.pop("one", {})
    out = {"id": name, "verdict": "route_missing", "covers": covers, "share": share, "after_wiring": ready}
    out |= {"dispatch": {"to": "suggest", "holds": [], "said": []}, "originals": [one]}
    return out | {"review": {"stands": review, "reason": "read the source", "by": "r1"}} | more


ARGS = [{"name": "x", "shape": [240, 5120], "dtype": "bfloat16"}]


def comparison(native=0.02, aklr=0.02, **more):
    """Both kernels' errors for the call of ``question``, the kernel of AKLR no less exact."""
    sides = {k: v if isinstance(v, dict) else {"out": v} for k, v in (("native", native), ("aklr", aklr))}
    said = {
        "contract": "gemm@1.0",
        "params": {"a": "x"},
        "args": ARGS,
        "inputs": "seed 0",
        "reference": "fp32",
    }
    return said | {"source": "errors.json", "errors": {"max_abs": sides, "mean_abs": sides}} | more


SHOWN = {f"g1:Q{n}": comparison() for n in range(60)}


@pytest.fixture
def world(tmp_path):
    # the lists are looked at apart from the accuracy: a kernel that exists was compared unless a test says otherwise
    contracts = {"gemm@1.0": {"outputs": ["out"], "optional": [], "written_in_place": [], "bounds": []}}
    pack = tmp_path / "pack"
    (pack / "items").mkdir(parents=True)
    frames = [
        {
            "rel": "aiter/ops/gemm.py",
            "file": "/x/aiter/ops/gemm.py",
            "line": 3,
            "function": "mm",
            "package": "aiter",
        },
        {"rel": SITE["file"], "file": "/x/m.py", "line": 7, "function": "M.forward", "package": "sglang"},
        {"rel": "torch/nn/module.py", "file": "/t", "line": 1, "function": "call", "package": "torch"},
        {"rel": "sglang/srt/run.py", "file": "/x/run.py", "line": 9, "function": "step", "package": "sglang"},
    ]
    # of a 1000 us step with a 4 us floor: 4 x 5 us gains 0.4 %, 1 x 40 us gains 3.6 %, 5 us alone 0.1 %, 4 us none
    times = {"h1": (20.0, 5.0), "h2": (40.0, 40.0), "h3": (4.0, 4.0), "h4": (4.9, 4.9), "h5": (6.0, 6.0)}
    for i in times:
        (pack / "items" / f"{i}.json").write_text(json.dumps({"id": i, "stacks": [{"frames": frames}]}))
    items = {i: {"us_per_step": a, "one_launch_us_median": b} for i, (a, b) in times.items()}
    (pack / "time.json").write_text(
        json.dumps({"step_us_median": 1000.0, "launch_floor_us": 4.0, "items": items})
    )

    def run(*questions, about=None, compared=SHOWN, extra=(), **more):
        merged = tmp_path / "merged.json"
        merged.write_text(json.dumps({"questions": list(questions), "conflicts": [], "near": []} | more))
        out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
        said = tmp_path / "about.json"
        said.write_text(json.dumps(about or {}))
        command = ["--pack", str(pack), "--merged", str(merged), "--out", str(out), "--about", str(said)]
        for name, held in (("contracts", contracts), ("compared", compared)):
            if held is not None:
                (tmp_path / f"{name}.json").write_text(json.dumps(held))
                command += [f"--{name}", str(tmp_path / f"{name}.json")]
        assert rank.main([*command, *extra]) == 0
        return json.loads((out / "ranked.json").read_text()), (out / "report.md").read_text()

    run.pack, run.contracts = pack, contracts
    return run


def ids(got, which):
    return [q["id"] for q in got[which]]


def test_the_bound_leaves_out_the_launch_floor(world):
    got, _ = world(question("Q1", ["h1"]), question("Q2", ["h2"], ready="needs_points"))
    assert got["reuse"][0]["gain_bound_of_step"] == pytest.approx(0.02 * (1 - 4 / 5))
    assert got["kernel"][0]["gain_bound_of_step"] == pytest.approx(0.04 * (1 - 4 / 40))


def test_what_cannot_gain_a_thousandth_of_the_step_is_low_and_items_of_one_question_add_up(world):
    got, _ = world(question("Q3", ["h3"]), question("Q4", ["h4"]), question("Q5", ["h5", "h4"]))
    assert ids(got, "low") == ["Q4", "Q3"] and ids(got, "reuse") == ["Q5"]


@pytest.mark.parametrize(
    "more, hold",
    [
        ({"review": None}, "not_confirmed"),
        ({"review": False}, "not_confirmed"),
        ({"dispatch": {"to": "hold", "holds": ["replaces_aiter"], "said": []}}, "replaces_aiter"),
        ({"dispatch": {"to": "hold", "holds": ["numeric_difference"], "said": []}}, "numeric_difference"),
        ({"dispatch": None}, "rule_unread"),
    ],
)
def test_nothing_disputed_or_unconfirmed_is_suggested(world, more, hold):
    got, text = world(question("Q2", ["h2"], **more))
    assert got["suggested"] == 0 and ids(got, "hold") == ["Q2"] and hold in got["hold"][0]["holds"]
    assert "has nothing to hand out" in text and "Why it is on hold" in text


def test_a_question_without_a_review_at_all_is_held(world):
    bare = question("Q2", ["h2"])
    del bare["review"]
    got, _ = world(bare)
    assert ids(got, "hold") == ["Q2"]


def test_a_hold_this_does_not_know_still_holds_and_is_named(world):
    """The checker may learn a reason before the ranking does."""
    held = {"to": "hold", "holds": ["params_incomplete", "new <reason>"], "said": []}
    got, text = world(question("Q2", ["h2"], dispatch=held))
    assert ids(got, "hold") == ["Q2"] and "what every argument of the contract is; new &lt;reason>" in text


def test_a_hold_outranks_a_low_gain(world):
    got, _ = world(question("Q3", ["h3"], review=False))
    assert ids(got, "hold") == ["Q3"] and not got["low"]


def test_the_most_valuable_comes_first(world):
    got, text = world(
        question("Q1", ["h1"]), question("Q9", ["h2"]), question("Q5", ["h5", "h4"], ready="needs_points")
    )
    assert ids(got, "reuse") == ["Q9", "Q1"] and [q["priority"] for q in got["reuse"]] == ["P1", "P2"]
    assert text.index("P1 · Q9") < text.index("P2 · Q1") < text.index("P3 · Q5")


def test_a_question_carries_all_it_is_judged_by(world):
    _, text = world(question("Q2", ["h2"]), about={"Load": "a/b/c"})
    for said in (
        "Upper bound of the gain",
        "It takes",
        "Call site",
        "Arguments",
        "How AKLR takes it",
        "Why it is not served now",
        "Cost",
        "Risk",
        "How to verify",
    ):
        assert f"**{said}" in text or said in text, said
    stack = text.split("```")[1].split("\n")[1:-1]
    assert stack == ["sglang/srt/run.py:9 step", "sglang/srt/m.py:7 M.forward", "aiter/ops/gemm.py:3 mm"]
    assert "Load: a/b/c" in text


def test_a_declined_route_shows_the_condition(world):
    one = {
        "verdict": "declined",
        "declines": {"file": "aklr/r.py", "line": 5, "source": "if n > 48:", "values": {"n": 240}},
    }
    _, text = world(question("Q2", ["h2"], one=one) | {"verdict": "declined"})
    assert "`aklr/r.py:5`: the condition `if n > 48:` does not let it through (n = 240)" in text


def test_no_text_of_an_agent_mentions_or_marks_up(world):
    bad = "ping @someone <script>x</script> ![i](http://x)\n# head"
    _, text = world(question("Q2", ["h2"], one={"why": bad, "cost": bad, "risk": bad}))
    assert "@someone" not in text and "<script" not in text and "![" not in text and "\n# head" not in text


def test_the_other_verdicts_are_only_counted(world):
    other = {"id": "Q7", "verdict": "taken_over", "covers": ["h2"], "share": 0.5, "originals": [{}]}
    lost = {"id": "Q8", "verdict": "undecided", "covers": ["h1"], "share": 0.1}
    lost["originals"] = [{"rejected_because": ["no such line"]}]
    got, text = world(other, lost)
    assert (
        got["suggested"] == 0 and "| already served by AKLR | 1 | 50.0% |" in text and "no such line" in text
    )


def test_a_long_report_loses_whole_stacks_not_halves(world):
    many = [question(f"Q{n}", ["h2"], one={"why": "w" * 900}) for n in range(60)]
    _, text = world(*many)
    assert (
        len(text) <= 65536
        and text.count("<details>") == text.count("</details>")
        and "report_full.md" in text
    )


@pytest.mark.parametrize("key", ["step_us_median", "launch_floor_us"])
def test_a_missing_time_stops_it(world, key):
    path = world.pack / "time.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {key: None}))
    with pytest.raises(SystemExit, match=key):
        world(question("Q2", ["h2"]))


def test_shares_are_of_the_baseline_step_where_the_pack_has_one(world):
    path = world.pack / "time.json"
    said = json.loads(path.read_text()) | {"step_from": "baseline", "step_us_baseline": 500.0}
    path.write_text(json.dumps(said))
    ranked = rank.Times(said)
    assert (ranked.step_us, ranked.step_from) == (500.0, "baseline")
    share = ranked.bound(["h2"])[0]
    assert share == pytest.approx(rank.Times(said | {"step_from": "window"}).bound(["h2"])[0] * 2)
    path.write_text(json.dumps(said | {"step_us_baseline": None}))
    with pytest.raises(SystemExit, match="step_us_baseline"):
        world(question("Q2", ["h2"]))


def test_an_item_without_a_time_stops_it(world):
    path = world.pack / "time.json"
    said = json.loads(path.read_text())
    del said["items"]["h2"]["us_per_step"]
    path.write_text(json.dumps(said))
    with pytest.raises(SystemExit, match="h2"):
        world(question("Q2", ["h2"]))


def test_the_list_is_written_once(world, tmp_path):
    world(question("Q2", ["h2"]))
    with pytest.raises(SystemExit, match="written once"):
        rank.main(
            [
                "--pack",
                str(world.pack),
                "--merged",
                str(tmp_path / "merged.json"),
                "--out",
                str(tmp_path / "out0"),
            ]
        )


def test_a_kernel_missing_behind_a_route_that_is_there_is_listed_as_work(world):
    got, text = world(question("Q2", ["h2"], ready=None) | {"verdict": "points_missing"})
    assert ids(got, "kernel") == ["Q2"] and got["suggested"] == 1 and "not given" not in text


@pytest.mark.parametrize("beside, noted", [(None, False), (0.0, False), (3.9, False), (20.0, True)])
def test_time_beside_the_main_stream_is_told(world, beside, noted):
    path = world.pack / "time.json"
    said = json.loads(path.read_text())
    said["items"]["h2"]["off_critical_path"] = beside
    path.write_text(json.dumps(said))
    got, text = world(question("Q2", ["h2"]))
    assert ("beside the main stream" in text) is noted and got["reuse"][0][
        "gain_bound_of_step"
    ] == pytest.approx(0.036)


BEFORE = {
    "id": "Q9",
    "verdict": "points_missing",
    "covers": ["h2"],
    "why": "first said",
    "review": {"stands": False},
}
BEFORE["review"]["reason"] = "first doubted"


def test_a_question_that_changed_and_is_still_disputed_keeps_both_rounds(world):
    asked = question("Q2", ["h2"], review=False, one={"why": "then said"}) | {"earlier": [BEFORE]}
    got, text = world(asked)
    assert ids(got, "hold") == ["Q2"] and {"changed", "not_confirmed"} <= set(got["hold"][0]["holds"])
    assert all(
        said in text for said in ("first said", "first doubted", "then said", "the two rounds disagree")
    )


@pytest.mark.parametrize("became", ["new_contract", "undecided", "waiting"])
def test_it_does_not_leave_the_list_by_becoming_no_question(world, became):
    one = {"id": "g1:A", "verdict": became, "covers": ["h2"], "why": "then said"}
    other = {"id": "Q2", "verdict": became, "covers": ["h2"], "share": 0.5, "originals": [one]}
    got, text = world(other | {"earlier": [BEFORE]})
    assert (
        ids(got, "hold") == ["Q2"] and got["suggested"] == 0 and "first said" in text and "then said" in text
    )
    assert f"| {rank.OTHERS[became]} |" not in text  # counted once
    assert not world(other)[0]["hold"]


def test_only_what_the_change_reaches_counts(world):
    whole = question("Q1", ["h2"])
    got, _ = world(whole | {"reached": {"h2": 0.5}})
    assert got["reuse"][0]["gain_bound_of_step"] == pytest.approx(0.018)
    got, text = world(question("Q5", ["h5", "h4"]) | {"reached": {"h5": 0.1, "h4": 0.1}})
    assert ids(got, "low") == ["Q5"] and "Out of reach" in text and "10% of h5" in text
    assert "Out of reach" not in world(whole | {"reached": {"h2": 1.0}})[1]


def test_the_two_sides_precision_is_shown(world):
    sides = {k: {"says": f"{k} sums in fp32", "file": f"{k}.py", "line": 7} for k in ("native", "aklr")}
    _, text = world(question("Q2", ["h2"], one={"numerics": sides | {"same": True}}))
    assert "**Number formats**: the same" in text and "`aklr.py:7`" in text and "native sums in fp32" in text


SAME = {"native": {"says": "sums in fp32"}, "aklr": {"says": "sums in fp32"}, "same": True}
DIFFERS = {"dispatch": {"to": "hold", "holds": ["numeric_difference"], "said": []}}


@pytest.mark.parametrize(
    "bounds", [[], ["out: SQNR >= 45 dB"]], ids=["bounds of zero", "bounds that allow an error"]
)
@pytest.mark.parametrize("numerics", [{}, {"numerics": SAME}], ids=["said nothing", "said to be the same"])
def test_a_kernel_that_exists_is_compared_with_the_native_one_before_it_is_handed_out(
    world, bounds, numerics
):
    """Neither the contract's bounds nor the word of an answer shows that it is as exact as the native kernel."""
    world.contracts["gemm@1.0"]["bounds"] = bounds
    asked = question("Q2", ["h2"], one=numerics)
    got, text = world(asked, compared=None)
    assert ids(got, "check") == ["Q2"] and (got["suggested"], got["to_compare"]) == (0, 1)
    assert "nobody measured both kernels' errors" in text and "has nothing to hand out" in text
    assert "| P1 | Q2 | compare first |" in text and "only then wire the route" in text
    got, text = world(asked)
    assert ids(got, "reuse") == ["Q2"] and (got["suggested"], got["to_compare"]) == (1, 0)
    assert "Not compared yet" not in text


SAME_ERROR = {"native": {"out": 0.02}, "aklr": {"out": 0.02}}
WORSE = {"native": {"out": 0.02}, "aklr": {"out": 0.0201}}


@pytest.mark.parametrize("metric", ["max_abs", "mean_abs", "mismatches"])
def test_a_kernel_that_is_less_exact_in_any_metric_is_held(world, metric):
    errors = {"max_abs": SAME_ERROR, "mean_abs": SAME_ERROR} | {metric: WORSE}
    got, text = world(question("Q2", ["h2"]), compared={"g1:Q2": comparison(errors=errors)})
    assert ids(got, "hold") == ["Q2"]
    assert got["hold"][0]["holds"]["less_exact"] == f"{metric} of out 0.0201 over 0.02"
    assert f"less exact than the native one ({metric} of out 0.0201 over 0.02)" in text


OTHER_ROWS = [ARGS[0] | {"shape": [48, 5120]}]


@pytest.mark.parametrize(
    "more, says",
    [
        ({"contract": "bmm@1.0"}, "another contract"),
        ({"args": OTHER_ROWS}, "other arguments"),
        ({"args": [ARGS[0] | {"dtype": "float32"}]}, "other arguments"),
        ({"params": {"a": "x", "largest": False}}, "other params"),
        ({"params": None}, "other params"),
        ({"errors": {"mean_abs": SAME_ERROR}}, "needs max_abs and one of"),
        ({"errors": {"max_abs": SAME_ERROR, "mismatches": SAME_ERROR}}, "needs max_abs and one of"),
        (
            {"errors": {"max_abs": SAME_ERROR, "rmse": SAME_ERROR, "sqnr_db": SAME_ERROR}},
            "sqnr_db is no metric",
        ),
        ({"errors": {"max_abs": SAME_ERROR, "rmse": 0}}, "rmse of each of out"),
        ({"inputs": " "}, "does not give its inputs"),
        ({"inputs": [""]}, "does not give its inputs"),
        ({"reference": None}, "does not give its reference"),
        ({"source": ""}, "does not give its source"),
        ({"aklr": {}}, "max_abs of each of out"),
        ({"native": {"out": None}}, "max_abs of each of out"),
        ({"aklr": {"out": float("nan")}}, "max_abs of each of out"),
        ({"aklr": {"out": -1}}, "max_abs of each of out"),
        ({"aklr": {"out": True}}, "max_abs of each of out"),
        ({"absent": ["out"]}, "leaves out out"),
    ],
)
def test_a_comparison_that_shows_nothing_of_this_call_leaves_it_to_compare(world, more, says):
    got, _ = world(question("Q2", ["h2"]), compared={"g1:Q2": comparison(**more)})
    assert ids(got, "check") == ["Q2"] and says in got["check"][0]["not_compared"]


def test_what_a_kernel_writes_in_place_is_compared_like_an_output(world):
    world.contracts["gemm@1.0"] |= {
        "outputs": ["out", "tail"],
        "optional": ["tail"],
        "written_in_place": ["cache"],
    }
    both = {"out": 0.0, "cache": 0.0}
    got, _ = world(question("Q2", ["h2"]), compared={"g1:Q2": comparison(native=both, aklr=both)})
    assert "each of cache, out, tail" in got["check"][0]["not_compared"]
    got, _ = world(
        question("Q2", ["h2"]), compared={"g1:Q2": comparison(native=both, aklr=both, absent=["tail"])}
    )
    assert ids(got, "reuse") == ["Q2"]
    got, _ = world(
        question("Q2", ["h2"]),
        compared={"g1:Q2": comparison(native=both, aklr=both | {"cache": 1.0}, absent=["tail"])},
    )
    assert ids(got, "hold") == ["Q2"]


def test_every_part_of_a_question_is_compared(world):
    asked = question("Q2", ["h2"])
    asked["originals"].append(asked["originals"][0] | {"id": "g2:A"})
    assert ids(world(asked)[0], "check") == ["Q2"]
    assert ids(world(asked, compared=SHOWN | {"g2:A": comparison()})[0], "reuse") == ["Q2"]


def test_a_kernel_that_exists_is_not_handed_out_beside_one_that_is_missing(world):
    """Merged into one question, which then needs points, the part that exists would have skipped its comparison."""
    asked = question("Q2", ["h2"], ready="needs_points")
    asked["originals"].append(asked["originals"][0] | {"id": "g2:A", "after_wiring": "ready"})
    got, text = world(asked, compared=None)
    assert ids(got, "check") == ["Q2"] and got["suggested"] == 0 and "Not compared yet" in text
    assert ids(world(asked, compared={"g2:A": comparison()})[0], "kernel") == ["Q2"]
    assert ids(world(asked, compared={"g2:A": comparison(aklr=1.0)})[0], "hold") == ["Q2"]
    assert ids(world(asked | DIFFERS, compared={"g2:A": comparison()})[0], "hold") == ["Q2"]


@pytest.mark.parametrize("name", ["items/h2.json", "time.json"])
def test_a_link_out_of_the_pack_is_not_read(world, tmp_path, name):
    outside = tmp_path / "outside.json"
    (world.pack / name).rename(outside)
    (world.pack / name).symlink_to(outside)
    with pytest.raises(SystemExit, match="is not inside the pack"):
        world(question("Q2", ["h2"]))


def test_a_contract_nobody_looked_up_leaves_its_kernel_to_compare(world):
    del world.contracts["gemm@1.0"]
    got, text = world(question("Q2", ["h2"]))
    assert "give --tree or --contracts" in got["check"][0]["not_compared"]
    assert "every output and every input written in place" in text


@pytest.mark.parametrize(
    "more", [{"one": {"numerics": SAME}}, DIFFERS], ids=["said to be the same", "said to differ"]
)
def test_a_new_kernel_carries_the_condition_whatever_the_answer_says(world, more):
    """One contract and one kind of call were held in one run and handed out in the next, by the word of the answer."""
    world.contracts["gemm@1.0"]["bounds"] = ["out: SQNR >= 45 dB"]
    got, text = world(question("Q2", ["h2"], ready="needs_points", **more), compared=None)
    assert ids(got, "kernel") == ["Q2"] and got["suggested"] == 1
    said = got["kernel"][0]["accuracy_condition"]
    assert "not above the native kernel's" in said and "SQNR >= 45 dB, are not enough" in said
    assert "**Accuracy condition**" in text


def test_a_difference_the_answer_names_holds_a_kernel_that_exists(world):
    """The compared inputs may not hold the extreme values it is about."""
    got, _ = world(question("Q2", ["h2"], **DIFFERS))
    assert list(got["hold"][0]["holds"]) == ["numeric_difference"]


def test_the_other_holds_come_before_the_comparison(world):
    got, _ = world(question("Q2", ["h2"], review=False), compared=None)
    assert ids(got, "hold") == ["Q2"] and list(got["hold"][0]["holds"]) == ["not_confirmed"]


def test_the_tree_a_pack_names_is_never_run(world, tmp_path):
    """A pack may come from anywhere, and importing a tree runs its Python."""
    ran = tmp_path / "ran"
    planted(tmp_path / "tree", f"open({str(ran)!r}, 'w').close()\n")
    (world.pack / "index.json").write_text(json.dumps({"inputs": {"tree": {"path": str(tmp_path / "tree")}}}))
    world(question("Q2", ["h2"]))
    command = ["--pack", str(world.pack), "--merged", str(tmp_path / "merged.json")]
    assert rank.main([*command, "--out", str(tmp_path / "bare")]) == 0
    assert not ran.exists()
    assert rank.main([*command, "--out", str(tmp_path / "told"), "--tree", str(tmp_path / "tree")]) == 0
    assert ran.exists()


@pytest.mark.parametrize("name", ["../h2", "a/b", "/etc/x", ".h2", ""])
def test_an_item_s_name_is_no_path(world, name):
    path = world.pack / "time.json"
    said = json.loads(path.read_text())
    said["items"][name] = said["items"]["h2"]
    path.write_text(json.dumps(said))
    with pytest.raises(SystemExit, match="is no item of a pack"):
        world(question("Q2", [name]))


def test_no_text_in_the_arguments_acts_on_github(world):
    bad = "@someone <b>"
    _, text = world(question("Q2", ["h2"], one={"args": [{"name": "x", "shape": [bad], "dtype": bad}]}))
    assert "@someone" not in text and "<b>" not in text


DOUBT = {"kind": "gain", "said": "little to gain @someone", "review": "only the size of it"}
DOUBT |= {"review_kind": "gain"}


def test_a_reservation_that_was_settled_goes_along_with_the_question(world):
    settled = {"to": "suggest", "holds": [], "said": [DOUBT["said"]], "settle_first": [DOUBT]}
    got, text = world(question("Q2", ["h2"], ready="needs_points", dispatch=settled))
    assert ids(got, "kernel") == ["Q2"] and got["kernel"][0]["settle_first"] == [DOUBT]
    assert (
        "**Settle first** (a reservation of the analysis, about the gain)" in text and "@someone" not in text
    )


def test_a_reservation_that_was_not_holds_the_question(world):
    kept = {"to": "hold", "holds": ["doubted"], "said": ["the input is always zero"], "kinds": ["unneeded"]}
    got, text = world(question("Q2", ["h2"], ready="needs_points", dispatch=kept))
    assert ids(got, "hold") == ["Q2"] and "the input is always zero" in text


def test_what_a_takeover_makes_unnecessary_counts_toward_its_bound(world):
    """h3 launches at the floor: alone there is nothing to gain. The same call also stands for h2's launches."""
    alone = question("Q3", ["h3"], ready="needs_points")
    assert ids(world(alone)[0], "low") == ["Q3"]
    got, text = world(alone | {"removes": {"h2": 1.0}})
    (one,) = got["kernel"]
    assert one["gain_bound_of_step"] == one["gain_bound_of_removed"] == pytest.approx(0.036)
    assert one["share_of_step"] == pytest.approx(0.004) and "do not add the bounds up" in text
    got, _ = world(alone | {"removes": {"h2": 0.5}})
    assert got["kernel"][0]["gain_bound_of_step"] == pytest.approx(0.018)


def test_a_launch_that_two_questions_count_is_in_the_sum_once(world):
    got, text = world(
        question("Q2", ["h2"], ready="needs_points"),
        question("Q3", ["h3"], ready="needs_points") | {"removes": {"h2": 1.0}},
    )
    assert got["suggested"] == 2 and "together at most 3.60% of the step" in text


def test_the_tables_say_what_to_settle_first_and_what_overlaps(world, tmp_path):
    """Whoever reads the table alone has to see it: the words are the program's own, never an agent's."""
    first = [DOUBT | {"kind": kind, "review_kind": kind} for kind in ("speed", "gain", "gain")]
    settled = {"to": "suggest", "holds": [], "said": [], "settle_first": first}
    got, text = world(
        question("Q2", ["h2"], ready="needs_points", dispatch=settled),
        question("Q3", ["h3"], ready="needs_points") | {"removes": {"h2": 1.0}},
        question("Q1", ["h1"], ready="needs_points"),
    )
    marks = {q["id"]: q["marks"] for q in got["kernel"]}
    assert marks == {
        "Q2": ["settle first: gain, speed", "overlaps Q3: do not add up"],
        "Q3": ["overlaps Q2: do not add up"],
        "Q1": [],
    }
    assert (
        "| 3.60% | settle first: gain, speed; overlaps Q3: do not add up |" in text
        and "| 0.40% | — |" in text
    )
    table = overview.overview({"decode": got})
    assert table.count("overlaps Q") == 2 and "settle first: gain, speed" in table


@pytest.mark.parametrize("author, reviewer", list(itertools.product(rank.SETTLE, repeat=2)))
def test_the_note_says_what_the_author_and_what_the_reviewer_read(world, author, reviewer):
    first = [DOUBT | {"kind": author, "review_kind": reviewer}]
    settled = {"to": "suggest", "holds": [], "said": [], "settle_first": first}
    got, text = world(question("Q2", ["h2"], ready="needs_points", dispatch=settled))
    (mark,) = got["kernel"][0]["marks"]
    assert set(mark.removeprefix("settle first: ").split(", ")) == {
        k.replace("_", " ") for k in (author, reviewer)
    }
    assert (f"to the review, about the {reviewer.replace('_', ' ')}" in text) == (author != reviewer)


def counting(name, covers, reached=None, removes=None, launches=None):
    out = question(name, covers, ready="needs_points", reached=reached or {})
    return out | {"removes": removes or {}, "launches": {"h2": launches} if launches else {}}


HALVES = {"0": 0.25, "1": 0.25}


@pytest.mark.parametrize(
    "theirs, least, most, mark",
    [
        ({"0": 0.25, "1": 0.25}, 0.018, 0.018, "overlaps"),
        ({"1": 0.25, "2": 0.25}, 0.027, 0.027, "overlaps"),
        ({"2": 0.25, "3": 0.25}, 0.036, 0.036, None),
        (None, 0.018, 0.036, "may overlap"),  # which half it is, nothing says
    ],
    ids=["the same", "one of them", "none", "not told"],
)
def test_the_sum_counts_the_launches_that_any_question_reaches(world, theirs, least, most, mark):
    """h2 takes 4% of the step, a tenth of it at the floor. Each of the two reaches half of its launches."""
    got, text = world(
        counting("Q2", ["h2"], reached={"h2": 0.5}, launches=HALVES),
        counting("Q3", ["h3"], removes={"h2": 0.5}, launches=theirs),
    )
    assert [q["gain_bound_of_step"] for q in got["kernel"]] == [pytest.approx(0.018)] * 2
    marks = {q["id"]: q["marks"] for q in got["kernel"]}
    assert marks == (
        {"Q2": [f"{mark} Q3: do not add up"], "Q3": [f"{mark} Q2: do not add up"]}
        if mark
        else {"Q2": [], "Q3": []}
    )
    assert f"together at most {most:.2%} of the step" in text
    assert (f"(from {least:.2%}, if all" in text) == (least != most)


@pytest.mark.parametrize(
    "counted, least, most",
    [
        ([(0.3, {"0": 0.3})], 0.3, 0.3),
        ([(1.0, None), (0.5, HALVES)], 1.0, 1.0),
        ([(0.5, None), (0.5, None), (0.5, None)], 0.5, 1.0),
        ([(0.25, HALVES), (0.25, HALVES)], 0.25, 0.5),  # the contract takes half of the calls of each stack
        ([(0.25, HALVES), (0.5, HALVES)], 0.5, 0.5),
        ([(0.3333, {"0": 1 / 3}), (0.3333, {"0": 1 / 3})], 1 / 3, 1 / 3),
        ([(0.5, HALVES), (0.5, {"1": 0.25, "2": 0.25}), (0.25, {"3": 0.25})], 1.0, 1.0),
        ([(0.5, HALVES), (0.25, None)], 0.5, 0.75),
    ],
)
def test_the_union_of_what_several_questions_count(counted, least, most):
    for held in (counted, counted[::-1]):
        assert rank.union_of(held) == (pytest.approx(least), pytest.approx(most))


def test_what_may_go_as_well_is_named_and_not_counted(world):
    got, text = world(question("Q3", ["h3"], ready="needs_points") | {"removes_open": {"h2": 0.5}})
    (one,) = got["low"]
    assert one["gain_bound_of_step"] == 0 and one["gain_bound_of_open"] == pytest.approx(0.018)
    assert "**To check, not counted**: it may make 50% of h2 unnecessary as well, at most 1.80%" in text


def test_what_the_review_corrects_is_in_the_report(world):
    seen = {"stands": True, "reason": "read it", "by": "r1", "suggests": "the bound is 2^-8, <b>not</b> 2^-9"}
    _, text = world(question("Q2", ["h2"], review=True) | {"review": seen})
    assert "**The review adds**: the bound is 2^-8, &lt;b>not" in text


# One table over the phases: they share one order only when both say what they are of a request.


def asked(name, priority, step, request):
    site = {"file": "m.py", "line": 1, "function": f"f{name}"}
    out = {"id": name, "priority": priority, "gain_bound_of_step": step, "gain_bound_of_request": request}
    return out | {"call_site": site, "contract": "gemm@1.0"}


def phase(reuse=(), kernel=(), check=()):
    said = {"reuse": list(reuse), "kernel": list(kernel), "check": list(check), "hold": [], "low": []}
    return said | {"suggested": len(reuse) + len(kernel), "about": {"Load": "a/b"}}


def order(text):
    return [
        line.split("|")[3].strip() for line in text.splitlines() if line.startswith("| ") and "`f" in line
    ]


def test_across_phases_the_request_decides():
    decode = phase([asked("D1", "P1", 0.01, 0.009), asked("D2", "P2", 0.002, 0.0018)])
    prefill = phase([asked("P1", "P1", 0.2, 0.02)], [asked("P2", "P2", 0.05, 0.005)])
    assert order(overview.overview({"decode": decode, "prefill": prefill})) == ["P1", "D1", "P2", "D2"]


def test_without_it_the_phases_stay_apart():
    decode = phase([asked("D1", "P1", 0.01, None)])
    prefill = phase([asked("P1", "P1", 0.2, 0.02)])
    text = overview.overview({"decode": decode, "prefill": prefill})
    assert order(text) == ["D1", "P1"] and "are not compared" in text


def test_nothing_to_hand_out_is_said():
    assert "Nothing to hand out" in overview.overview({"decode": phase()})


@pytest.mark.parametrize("given", [["decode"], ["decode=a", "decode=b"]])
def test_each_phase_is_named_once(tmp_path, given):
    with pytest.raises(SystemExit):
        overview.main(["--out", str(tmp_path / "o.md"), *given])


def test_it_reads_what_rank_wrote(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps(phase([asked("D1", "P1", 0.01, None)])))
    assert overview.main(["--out", str(tmp_path / "o.md"), f"decode={tmp_path}/r.json"]) == 0
    assert "`fD1`" in (tmp_path / "o.md").read_text() and "Load: a/b" in (tmp_path / "o.md").read_text()


def told(name, verdict, function="Block.forward"):
    return {"id": name, "verdict": verdict, "file": "m.py", "function": function}


@pytest.mark.parametrize(
    "decode, prefill, named",
    [
        (["route_missing"], ["new_contract"], True),
        (["new_contract"], ["points_missing"], True),
        (["new_contract"], ["new_contract"], False),
        (["route_missing"], ["declined"], False),
        (["route_missing"], ["copy_only"], False),
        (
            ["route_missing", "new_contract"],
            ["route_missing", "new_contract"],
            False,
        ),  # two calls of one function
    ],
)
def test_phases_that_say_different_things_of_one_place_are_named(decode, prefill, named):
    phases = {
        name: phase() | {"said_of": [told(f"Q{n}", v) for n, v in enumerate(verdicts)]}
        for name, verdicts in (("decode", decode), ("prefill", prefill))
    }
    assert ("The phases say different things of one place" in overview.overview(phases)) is named
    phases["prefill"]["said_of"] = [
        one | {"function": "Other.forward"} for one in phases["prefill"]["said_of"]
    ]
    assert "different things" not in overview.overview(phases)


# The example beside the programs, and what is read of a tree.

EXAMPLE = RANK / "example"


def test_the_example_gives_the_reports_that_are_kept_with_it(tmp_path):
    """The commands of the README, so what it shows is what the programs write."""
    for name in ("decode", "prefill"):
        command = ["--pack", str(EXAMPLE / name / "pack"), "--merged", str(EXAMPLE / name / "merged.json")]
        command += ["--contracts", str(EXAMPLE / "contracts.json"), "--about", str(EXAMPLE / "about.json")]
        if (EXAMPLE / name / "compared.json").is_file():
            command += ["--compared", str(EXAMPLE / name / "compared.json")]
        assert rank.main([*command, "--out", str(tmp_path / name)]) == 0
        assert (tmp_path / name / "report.md").read_text() == (EXAMPLE / f"expected/{name}.md").read_text()
    phases = [f"{name}={tmp_path / name / 'ranked.json'}" for name in ("decode", "prefill")]
    assert overview.main(["--out", str(tmp_path / "overview.md"), *phases]) == 0
    assert (tmp_path / "overview.md").read_text() == (EXAMPLE / "expected/overview.md").read_text()


TREE = """
from types import SimpleNamespace as N

near = N(kind="tolerance", absolute_tolerance=0, relative_tolerance=0.01)
exact = N(kind="tolerance", absolute_tolerance=0, relative_tolerance=0)
sqnr = N(kind="sqnr", min_sqnr_db=45)


class ContractRegistry:
    @classmethod
    def default(cls):
        return cls()

    def contracts(self):
        out = {"out": N(error_bounds=[(None, sqnr), (None, sqnr)]), "tail": N(present_when="has_tail")}
        cache = {"x": N(mutable=False), "cache": N(mutable=True, error_bounds=[(None, near)]), "eps": N()}
        yield N(contract_id="near@1.0", outputs=out, inputs=cache)
        yield N(contract_id="exact@1.0", outputs={"ids": N(error_bounds=[(None, exact)])}, inputs={})
"""


def planted(tree, first=""):
    package = tree / "aklr/core/contract"
    package.mkdir(parents=True)
    for directory in (tree / "aklr", tree / "aklr/core", package):
        (directory / "__init__.py").touch()
    (package / "registry.py").write_text(first + TREE)
    return tree


def loaded():
    return {name: module for name, module in sys.modules.items() if name.partition(".")[0] == "aklr"}


def test_the_contracts_are_read_in_a_process_of_their_own(tmp_path):
    before = loaded()
    assert rank.facts_of(planted(tmp_path / "tree")) == {
        "near@1.0": {
            "outputs": ["out", "tail"],
            "optional": ["tail"],
            "written_in_place": ["cache"],
            "bounds": ["out: SQNR >= 45 dB", "cache: error <= 0 + 0.01 * |reference|"],
        },
        "exact@1.0": {"outputs": ["ids"], "optional": [], "written_in_place": [], "bounds": []},
    }
    assert loaded() == before


def test_a_directory_that_is_no_tree_stops_it(tmp_path, capsys):
    with pytest.raises(SystemExit):
        contract_facts.main(["--tree", str(tmp_path)])
    assert "is no AKLR tree" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="cannot be read"):
        rank.facts_of(tmp_path)
