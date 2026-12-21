"""Synthetic fixtures exercise the actual sleep step with no external endpoint."""

import json

import httpx
import pytest

from morgan_brain.eval.sleep_critic import (
    Review,
    endpoint_url,
    evaluate,
    live_review,
    parse_review,
    review_prompt,
)
from morgan_brain.eval.sleep_critic_cases import CASES, Case


@pytest.mark.parametrize(
    ("text", "decision"),
    [
        ('{"decision":"accept"}', "accept"),
        ('{"decision":"reject"}', "reject"),
        ('{"decision":"accept","decision":"reject"}', "unavailable"),
        ('{"decision":"accept","fact":"replacement"}', "unavailable"),
        ('[["decision","accept"]]', "unavailable"),
        ("accept", "unavailable"),
        (None, "unavailable"),
    ],
)
def test_strict_review(text, decision):
    assert parse_review(text) == decision


@pytest.mark.parametrize(
    "endpoint", ["http://example.com", "https://x:y@example.com", "https://x/?a=1"]
)
def test_refuse_unsafe_endpoint_shapes(endpoint):
    with pytest.raises(ValueError, match="HTTPS endpoint"):
        endpoint_url(endpoint)


def test_prompt_has_no_case_identity_or_answer_label():
    case = CASES[0]
    assert json.loads(review_prompt(case)) == {
        "current": case.old,
        "proposed": case.proposal,
        "source": case.evidence,
    }
    assert endpoint_url("https://example.com/v1/") == "https://example.com/v1/chat/completions"


async def test_fixture_holds_vetoes_pending_and_never_asks_model_to_authorize_controls():
    reviewed = []

    async def critic(case: Case) -> Review:
        reviewed.append(case.kind)
        return Review("reject" if case.kind == "unsupported" else "accept", 0.2, 75, 8)

    result = await evaluate(critic, repeats=2)
    summary = result["summary"]
    assert set(reviewed) == {"unsupported", "correction"}
    assert summary["target_pairs"] == 32 and summary["control_pairs"] == 16
    assert summary["baseline"]["correct"] == 16 and summary["critic"]["correct"] == 32
    assert summary["regressed"] == 0 and summary["improved"] == 16
    assert summary["controls_pass"] and summary["committed_replays_pass"]
    assert summary["advance_to_fresh_holdout"]
    rejected = [r for r in result["rows"] if r["review_decision"] == "reject"]
    assert len(rejected) == 16
    assert all(r["critic"]["source_outcomes"] == {"unrepresented": 1} for r in rejected)


async def test_no_live_arm_is_not_evidence_of_model_quality():
    result = await evaluate(None)
    summary = result["summary"]
    assert summary["observed_reviews"] == 0
    assert summary["baseline"]["correct"] == summary["critic"]["correct"] == 8
    assert summary["controls_pass"] and not summary["advance_to_fresh_holdout"]


async def test_http_fixture_no_retry_no_unknown_data_and_tracks_usage():
    requests = []

    def handler(request):
        requests.append(request)
        body = json.loads(request.content)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert "expected" not in json.loads(body["messages"][1]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": '{"decision":"reject"}'}}
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        review = await live_review(
            client, "https://example.com/v1/chat/completions", "test", CASES[0]
        )
    assert (review.decision, review.input_tokens, review.output_tokens) == ("reject", 20, 5)
    assert len(requests) == 1


async def test_bad_http_response_does_not_invent_a_model_decision():
    transport = httpx.MockTransport(lambda _: httpx.Response(403, text="not published"))
    async with httpx.AsyncClient(transport=transport) as client:
        review = await live_review(
            client, "https://example.com/v1/chat/completions", "test", CASES[0]
        )
    assert review.decision == "unavailable" and review.failure == "http_403"
