"""The cases that bind a call. They import AKLR of a real tree (AKLR_TREE, default the repository this file
is in), so they need torch; no card.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[7] / "harness/tests/shepherd"))

import check  # noqa: E402
from discover_check_world import (  # noqa: E402
    ARGS,
    AROUND,
    CALLER,
    CONTRACT,
    DECLINED,
    FLASH_MLA,
    FUSED,
    MISSING,
    MODEL,
    MODEL_FRAME,
    MOE_FINALIZE,
    NAMESAKE,
    NEAR,
    NEW,
    OPENING,
    POINTS,
    PROVIDER,
    SERVE,
    TAKEN,
    TOLD,
    World,
    binding,
    changed,
    finalize,
    finalize_answer,
    kept,
    matrices,
    neighbours,
    points,
    ran,
    ready,
    real_contract,
    refused,
    registering,
    restack,
    sparse_decode,
    viewed,
)
from test_discover_check_merge import (  # noqa: E402
    missing_twice,
    run,
    takeable,
)


def test_a_missing_route_that_holds(tmp_path):
    kept(binding(tmp_path).one(MISSING), "route_missing")


@pytest.mark.parametrize(
    "answer, reason",
    [
        (changed(MISSING, takeover__contract="no_such@1.0"), "the tree has no contract"),
        (
            changed(MISSING, takeover__params={"x": "weight", "weight": "weight", "nothing": 1}),
            "has no parameter nothing",
        ),
        (changed(MISSING, takeover__params={"x": "y", "weight": "weight"}), "is not a name in args"),
        (changed(MISSING, takeover__params={"x": "x"}), "does not take these arguments"),
        (changed(MISSING, takeover__params=None), "takeover gives no contract or no params"),
        (changed(MISSING, covers=["h01"], share=0.2), "that is AKLR's kernel"),
        (changed(MISSING, covers=["h04"], share=0.3), "already hangs on call_site or inside it"),
    ],
)
def test_a_missing_route_claim_with_a_wrong_part_is_turned_back(tmp_path, answer, reason):
    refused(binding(tmp_path).one(answer), reason)


def test_shapes_the_contract_does_not_take_are_turned_back(tmp_path):
    """The shapes are the sampled ones, so only AKLR's binding can tell: here the two widths differ."""
    w = binding(tmp_path)
    path = w.pack / "items/h02.json"
    said = json.loads(path.read_text())
    said["native_args"][0]["args"][1]["shape"] = [4096, 512]
    path.write_text(json.dumps(said))
    refused(
        w.one(changed(MISSING, args=[ARGS[0], ARGS[1] | {"shape": [4096, 512]}])),
        "does not take these arguments",
    )


def test_points_missing_needs_the_binding_too(tmp_path):
    w = binding(tmp_path)
    assert not any(
        "binding" in reason for reason in w.one(POINTS)["rejected_because"]
    )  # the route it names is not there
    refused(w.one(changed(POINTS, takeover__params={"x": "x"})), "does not take these arguments")
    refused(w.one(changed(POINTS, covers=["h02"], share=0.1)), "no AKLR hook frame")
    refused(w.one(changed(POINTS, covers=["h01"], share=0.2)), "that is AKLR's kernel")


def test_a_hook_around_the_call_site_is_only_noted(tmp_path):
    w = binding(tmp_path)
    restack(w, "h02", [MODEL_FRAME, CALLER, SERVE, AROUND])
    got = w.one(MISSING)
    kept(got, "route_missing")
    assert "sgl/model.py:reduce" in got["note"] and "note" not in binding(tmp_path / "again").one(MISSING)


def test_a_function_of_the_same_name_is_not_the_call_site(tmp_path):
    w = binding(tmp_path)
    restack(w, "h02", [MODEL_FRAME, NAMESAKE, SERVE])
    kept(w.one(MISSING), "route_missing")
    refused(
        w.one(changed(MISSING, call_site__line=11)),
        "line 11 of call_site is not inside function Model.forward",
    )


def test_two_functions_of_one_name_are_two_places(tmp_path):
    w = binding(tmp_path)
    restack(w, "h03", [NAMESAKE])
    said = json.loads((w.pack / "items/h02.json").read_text())
    other = json.loads((w.pack / "items/h03.json").read_text())
    (w.pack / "items/h03.json").write_text(json.dumps(other | {"native_args": said["native_args"]}))
    there = {"file": "sgl/model.py", "line": 11, "function": "Outer.forward"}
    second = changed(MISSING, id="A2", covers=["h03"], share=0.05, call_site=there)
    result = w.run(MISSING, second)
    assert [p["ids"] for p in result["takeable"]] == [["A1"], ["A2"]], result["items"]


@pytest.mark.parametrize(
    "at, left", [({"line": 3}, True), ({"line": 400}, False), ({"file": "sgl/no.py"}, False)]
)
def test_the_line_a_missing_route_is_shown_by_is_looked_up(tmp_path, at, left):
    said = MISSING | TOLD | {"not_served_because": TOLD["not_served_because"] | at}
    got = binding(tmp_path).one(said)
    kept(got, "route_missing")
    assert ("not_served_because" in (got["dispatch"].get("lacking") or [])) is not left


def test_one_place_is_one_takeable_item(tmp_path):
    w = binding(tmp_path)
    path = w.pack / "items/h03.json"
    said = json.loads(path.read_text())
    one = json.loads((w.pack / "items/h02.json").read_text())
    path.write_text(json.dumps(said | {"stacks": one["stacks"], "native_args": one["native_args"]}))
    second = changed(MISSING, id="A2", covers=["h03"], share=0.05)
    result = w.run(MISSING, second, changed(TAKEN, id="A3"))
    [place] = result["takeable"]
    assert place["covers"] == ["h02", "h03"] and place["share"] == 0.15 and place["ids"] == ["A1", "A2"]


@pytest.mark.parametrize(
    "answer",
    [DECLINED, MISSING, NEW, FUSED, TAKEN],
    ids=lambda a: a["verdict"],
)
def test_every_claimed_call_site_is_looked_for_on_the_stack(tmp_path, answer):
    w = binding(tmp_path) if answer["verdict"] == "route_missing" else registering(tmp_path)
    kept(w.one(answer), answer["verdict"])
    refused(w.one(changed(answer, call_site__line=2)), "not on the sampled call stacks of what it covers")
    if "args" in answer:
        refused(
            w.one(changed(answer, args=[ARGS[0] | {"shape": [1, 2]}, ARGS[1]])),
            "no sampled argument is a tensor",
        )


def test_a_dtype_aklr_does_not_know_is_turned_back(tmp_path):
    answer = changed(MISSING, args=[ARGS[0] | {"dtype": "tensor"}, ARGS[1]])
    refused(binding(tmp_path).one(answer), "unknown dtype")


def test_only_the_packs_own_tree_answers_for_a_binding(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    kept(
        binding(tmp_path / "a").one(MISSING), "route_missing"
    )  # the sampled tree's AKLR is imported from here on
    other = World(tmp_path / "b")
    (tmp_path / "b/tree/aklr/core/contract").mkdir(parents=True, exist_ok=True)
    (tmp_path / "b/tree/aklr/core/contract/registry.py").write_text("")
    refused(other.one(MISSING), "not that of the trusted tree")


def test_a_call_is_also_asked_with_the_marks_of_each_layout_variant(tmp_path, monkeypatch):
    w = binding(tmp_path)
    pack = w.opened()
    next(check.bound(pack, MISSING))
    contract = sys.modules["aklr_bind"].Contract
    made = contract.__init__

    def marking(self, of):
        made(self, of)
        self.marks = [{}, {"x.shuffled": True}]

    monkeypatch.setattr(contract, "__init__", marking)
    monkeypatch.setattr(contract, "marked_key", lambda self, call, marks: ("marked", *marks))
    assert ("marked", "x.shuffled") in [key for _, key in check.bound(pack, MISSING)]


def test_a_scalar_of_the_contract_is_given_as_a_value(tmp_path):
    params = {"x": "x", "weight": "weight", "out_dtype": {"at": 1}}
    refused(binding(tmp_path).one(changed(MISSING, takeover__params=params)), "must be written as")
    params["out_dtype"] = {"value": None}
    kept(binding(tmp_path / "given").one(changed(MISSING, takeover__params=params)), "route_missing")
    params["out_dtype"] = {"value": "bfloat16"}  # the value is what the contract is asked with
    refused(
        binding(tmp_path / "other").one(changed(MISSING, takeover__params=params)),
        "does not take these arguments",
    )


def test_the_status_of_every_other_key_is_asked_too(tmp_path, monkeypatch):
    pack = binding(tmp_path).opened()
    next(check.bound(pack, MISSING))
    others = [({"codec": "int6"}, "k1"), ({"codec": "bf16"}, "k2")]
    monkeypatch.setattr(check, "variants", lambda held, call, key, fixed: ({"codec": "int6"}, others))
    status = {"k2": "not_measured"}
    monkeypatch.setattr(
        sys.modules["aklr_bind"].Tree,
        "point",
        lambda self, held, key, carried, formats: {"status": status.get(key, "usable")},
    )
    spread = {"fixed": {}, "open": {}, "keys": [], "names": {}}
    check.statuses(pack, MISSING, spread)
    assert (("codec", "bf16"),) in [label for label, said in spread["statuses"] if said == "not_measured"]


def test_the_contract_is_asked_with_the_reshaped_shape(tmp_path):
    kept(viewed(tmp_path), "route_missing")


@pytest.mark.parametrize(
    "more, reason",
    [
        ({"view": (48, 7000)}, "differ in element count"),
        ({"view": (2, 24, 7168)}, "does not take these arguments"),
        ({"at": "return mm(x, weight)"}, "has no view / reshape / flatten"),
        ({"view": (0, 7168)}, "view needs"),
        ({"view": ()}, "view needs"),
        ({"at": "y = x.to(torch.float8).view(torch.float8, -1)"}, "changes the dtype"),
    ],
    ids=[
        "other count",
        "a shape the contract refuses",
        "no reshape there",
        "no size",
        "no dims",
        "a dtype view",
    ],
)
def test_a_reshape_that_does_not_hold_is_turned_back(tmp_path, more, reason):
    refused(viewed(tmp_path, **more), reason)


def test_the_binding_is_asked_with_the_viewed_dtype(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "as_viewed", lambda *a: ([48, 7168], "int32", "read from the line"))
    got = viewed(tmp_path)
    refused(got, "does not take these arguments")
    assert got["view_notes"] == ["read from the line"]


def test_ready_without_a_usable_point_becomes_needs_points_and_the_entry_stands(tmp_path, monkeypatch):
    points(monkeypatch, "no_workload", "slower")
    got = binding(tmp_path).one(ready())
    kept(got, "route_missing")
    assert got["after_wiring"] == "needs_points" and got["after_wiring_claimed"] == "ready"
    assert "no_workload" in got["after_wiring_note"]


@pytest.mark.parametrize("said", [None, "soon"])
def test_an_unstated_after_wiring_is_taken_as_needing_points(tmp_path, said):
    got = binding(tmp_path).one(MISSING if said is None else changed(MISSING, after_wiring=said))
    kept(got, "route_missing")
    assert (
        got["after_wiring"] == "needs_points"
        and "gave neither ready nor needs_points" in got["after_wiring_note"]
    )


def test_an_item_the_pack_found_no_usable_point_for_is_not_ready(tmp_path, monkeypatch):
    points(monkeypatch, "usable")
    w = binding(tmp_path)
    path = w.pack / "items/h02.json"
    asked = {"taken": [{"contract_id": CONTRACT, "points": [{"point": {"status": "no_workload"}}]}]}
    path.write_text(json.dumps(json.loads(path.read_text()) | {"contracts": [asked]}))
    got = w.one(ready())
    assert got["after_wiring"] == "needs_points" and "h02" in got["after_wiring_note"]


def test_the_status_of_a_point_is_read_from_the_tree_as_served(tmp_path):
    pack = binding(tmp_path).opened()
    held = check.statuses(pack, MISSING)
    assert held and all(isinstance(s, str) for s in held)


def test_a_transposed_view_is_not_turned_for_the_answer(tmp_path):
    pack, answer = matrices(tmp_path, trans_b=True)
    next(check.bound(pack, answer))  # the search over the sample's forms does find a way
    why = check.unbound(pack, answer)
    assert "does not take" in why, why
    assert "pass b the matrix before transpose [1024, 5120]" in why, why


def test_the_matrix_before_the_transpose_binds_with_the_flag(tmp_path):
    assert check.unbound(*matrices(tmp_path, b="weight", trans_b=True)) is None


def test_a_flag_against_the_shapes_is_named(tmp_path):
    why = check.unbound(*matrices(tmp_path, b="weight", trans_b=False))
    assert "set trans_b to True" in why, why
    assert "before transpose" not in why, "the weight is no transposed view, there is nothing behind it"


def test_a_flag_left_at_its_default_is_as_written(tmp_path):
    assert check.unbound(*matrices(tmp_path, b="weight")) is None  # gemm's trans_b defaults to True


# strides of a view


@pytest.mark.parametrize(
    "shape, stride, view",
    [
        ([8, 4, 6], [32, 6, 1], [8, 4, 1, 6]),  # pages apart, a dim of one put back
        ([8, 4, 6], [32, 6, 1], [8, 24]),  # within a page
        ([8, 4, 6], [32, 6, 1], [2, 4, 4, 6]),
        ([8, 4, 6], [32, 6, 1], [32, 6]),  # merges across the padding
        ([8, 4, 6], [24, 6, 1], [192]),
        ([5, 7], [1, 5], [35]),  # a transposed view
        ([5, 7], [1, 5], [5, 7, 1]),
        ([3, 1, 4], [40, 9, 2], [3, 2, 2]),
    ],
)
def test_the_strides_of_a_view_are_torch_s(shape, stride, view):
    torch = pytest.importorskip("torch")
    tensor = torch.empty_strided(shape, stride, device="meta")
    try:
        real = list(tensor.view(view).stride())
    except RuntimeError:
        real = None
    got = check.view_strides(shape, stride, view)
    assert (got is None) == (real is None), (got, real)
    assert got is None or all(d == 1 or a == b for d, a, b in zip(view, got, real)), (got, real)


def test_a_stride_stated_in_params_is_held_to_the_sample(tmp_path):
    pack, answer = matrices(tmp_path, b="weight.T", trans_b=True)
    turned = {"arg": "weight.T", "stride": [1, 5120]}
    answer["takeover"]["params"]["b"] = turned
    assert check.recorded_strides(pack, answer, [5120, 1024], "bfloat16") == [[1, 5120]]
    next(check.bound(pack, answer))
    answer["takeover"]["params"]["b"] = turned | {"stride": [1024, 1]}
    with pytest.raises(check.Unverified, match="does not match the sample|spans more than"):
        next(check.bound(pack, answer))


def test_a_list_of_tensors_in_the_sample_does_not_stop_the_check(tmp_path):
    pack, answer = matrices(tmp_path, b="weight", trans_b=True)
    path = pack.items["h02"]["native_args"]
    listed = {"shape": [[48, 5120]], "dtype": "TensorList", "stride": [[5120, 1]]}
    only = {"shape": [[7, 7]], "dtype": "TensorList", "stride": [[7, 1]]}
    path[0]["args"] += [listed, only]
    check.args_as_sampled(pack, answer)
    assert check.unbound(pack, answer) is None
    seven = {"name": "seven", "shape": [7, 7], "dtype": "bfloat16"}  # seen in a list alone, its dtype unknown
    with pytest.raises(check.Unverified, match="no sampled argument is a tensor"):
        check.args_as_sampled(pack, answer | {"args": [*answer["args"], seven]})


def test_a_key_outside_the_contracts_domain_is_not_a_taken_call(tmp_path):
    held, stand = real_contract(tmp_path, FLASH_MLA)
    call = sparse_decode(held, stand, 32)  # the sparse pool is read by 64 or 128 heads only
    with pytest.raises(ValueError, match="Domain.*n_heads=32"):
        held.key_of(call)
    assert held.marked_key(call, {}) is None


@pytest.mark.parametrize("heads", [64, 128])
def test_a_call_inside_the_domain_is_taken(tmp_path, heads):
    held, stand = real_contract(tmp_path, FLASH_MLA)
    point = held.codec.to_point(held.key_of(sparse_decode(held, stand, heads)))
    assert point.axes["n_heads"] == heads and held.contract.domain.contains(point)


@pytest.mark.parametrize("rows", [1, 777, 65536])
def test_every_value_of_an_any_size_axis_is_still_taken(tmp_path, rows):
    held, stand = real_contract(tmp_path, MOE_FINALIZE)
    assert held.contract.domain.axes["n_tokens"].any_size
    assert held.codec.to_point(held.key_of(finalize(held, stand, rows, 129))).axes["n_tokens"] == rows


def test_an_answer_whose_call_is_outside_the_domain_is_told_so(tmp_path):
    pack = binding(tmp_path).opened()
    next(
        check.bound(pack, finalize_answer(129))
    )  # 128 routed experts and the masked slot: 8 ranks share them
    with pytest.raises(check.Unverified, match="Domain.*global_experts=130"):
        next(check.bound(pack, finalize_answer(130)))


def test_the_evidence_does_not_list_a_contract_whose_domain_leaves_the_call_out(tmp_path):
    real_contract(tmp_path, MOE_FINALIZE)
    tree = sys.modules["aklr_bind"].Tree()

    def taken(experts):
        args = [{"dims": a["shape"], "dtype": a["dtype"]} for a in finalize_answer(experts)["args"]]
        said = tree.ask({"args": args}, lambda names: set())
        assert not [s for s in said["skipped"] if MOE_FINALIZE in s], said["skipped"]
        return {t["contract_id"]: [point["attrs"]["ep_size"] for point in t["points"]] for t in said["taken"]}

    assert taken(129)[MOE_FINALIZE] == ["8"]
    assert taken(130)[MOE_FINALIZE] == [
        "1"
    ]  # 129 routed experts: of the group sizes only one rank shares them
    assert MOE_FINALIZE not in taken(5)  # fewer experts than routes: no attr the caller passes changes that


@pytest.mark.parametrize(
    "under, rule",
    [
        ([ran((0, 0), (1, 1))], "ok"),  # it calls no aiter
        ([ran((2, 2), (0, 0))], "ok"),
        ([ran((1, 1), (1, 3))], "ok"),
        ([ran((1, 1), (0, 0))], "wraps_one"),
        ([ran((1, 2), (0, 0))], "unclear"),  # some calls only wrap one
        ([ran((0, 1), (0, 1))], "unclear"),
        ([ran((1, 1), (0, 1))], "unclear"),
        ([ran((2, 2), (0, 0), incomplete="a broken stack")], "unclear"),
        ([], "unclear"),
        (
            [ran((2, 2), (0, 0)) | {"function": "Model.reduce"}],
            "unclear",
        ),  # not the function a route would hang on
    ],
)
def test_the_rule_is_read_off_the_sampled_calls_where_the_source_cannot_tell(
    tmp_path, monkeypatch, under, rule
):
    monkeypatch.setattr(check, "compared", lambda pack, answer: answer)  # the made-up frames fit no real tree
    model = MODEL.replace("return mm(x, weight)", "return self.pick()(x, weight)")
    w = binding(tmp_path, model=model)
    path = w.pack / "items/h02.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"under": under}))
    got = w.one(MISSING | TOLD)
    kept(got, "route_missing")
    assert got["plugin_rule"] == rule, got["plugin_rule_basis"]
    assert got["dispatch"]["to"] == ("suggest" if rule == "ok" else "hold")


@pytest.mark.parametrize("on, holds", [(False, True), (True, False)])
def test_a_call_no_provider_was_asked_about_is_a_missing_route(tmp_path, on, holds):
    w = binding(tmp_path)
    route = PROVIDER | {"enabled": on}
    restack(w, "h02", [MODEL_FRAME, OPENING, CALLER], routes=[route])
    got = w.one(MISSING)
    kept(got, "route_missing") if holds else refused(got, "declined or handed back, not a missing route")


@pytest.mark.parametrize(
    "arg, frames, reason",
    [
        (NEAR | {"item": "h03"}, [MODEL_FRAME], None),
        (
            NEAR,
            [MODEL_FRAME],
            "no sampled argument is a tensor of shape [48, 4]",
        ),  # whose it is has to be said
        (NEAR | {"item": "h03", "shape": [48, 5]}, [MODEL_FRAME], "no tensor of shape [48, 5]"),
        (NEAR | {"item": "h03", "dtype": "bfloat16"}, [MODEL_FRAME], "among the sampled arguments of h03"),
        (NEAR | {"item": "h03"}, [CALLER], "not a neighbor at the same place"),
        (NEAR | {"item": "h99"}, [MODEL_FRAME], "item h99 named by"),
    ],
)
def test_a_neighbours_input_is_named_and_looked_up(tmp_path, arg, frames, reason):
    got = neighbours(tmp_path, frames).one(MISSING | {"args": [*ARGS, arg]})
    refused(got, reason) if reason else kept(got, "route_missing")


# A list of params that leaves out a tensor the contract needs says nothing against the ones it names.


def test_the_missing_tensors_are_those_the_contract_cannot_do_without(tmp_path):
    pack = binding(tmp_path).opened()
    partial = changed(MISSING, takeover__params={"x": "x"})
    assert check.unbound(pack, partial)
    assert check.not_written(pack, partial) == ["weight"]
    assert check.not_written(pack, MISSING) == []
    # optional tensors (the addend, the output norm) are not asked for
    optional = changed(MISSING, takeover__contract="kimi_k3_attn_res@1.0", takeover__params={"prefix": "x"})
    assert check.not_written(pack, optional) == ["bank", "score_norm_weight", "score_proj_weight"]


def test_one_contract_at_one_call_site_is_one_question(tmp_path):
    w, groups = missing_twice(tmp_path)
    [question] = takeable(run(tmp_path, w, **groups)[1])
    assert question["from"] == ["g1:A1", "g2:A1"] and question["share"] == 0.15
