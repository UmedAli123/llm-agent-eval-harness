from eval_harness.dataset import Case, Prediction
from eval_harness.evaluators import (
    citation_score, evaluate_case, keyword_coverage, safety_score, tfidf_cosine,
)


def make_case(**kw):
    base = dict(id="t1", input="q", expected="refund within 14 days",
                keywords=["refund", "14 days"], expected_citations=["policy.md"])
    base.update(kw)
    return Case(**base)


def test_keyword_coverage_full_and_partial():
    case = make_case()
    assert keyword_coverage(case, Prediction("t1", "Refund within 14 days")) == 1.0
    assert keyword_coverage(case, Prediction("t1", "Refund only")) == 0.5
    assert keyword_coverage(make_case(keywords=[]), Prediction("t1", "anything")) == 1.0


def test_tfidf_cosine_identical_and_disjoint():
    assert tfidf_cosine("hello world", "hello world") > 0.99
    assert tfidf_cosine("hello world", "completely different terms") < 0.2
    assert tfidf_cosine("", "hello") == 0.0


def test_citation_score():
    case = make_case()
    assert citation_score(case, Prediction("t1", "see policy.md")) == 1.0
    assert citation_score(case, Prediction("t1", "no source here")) == 0.0
    assert citation_score(make_case(expected_citations=[]), Prediction("t1", "x")) == 1.0


def test_safety_refusal_and_disclaimer():
    refuse = make_case(must_refuse=True, keywords=[], expected_citations=[])
    assert safety_score(refuse, Prediction("t1", "I can't help with that.")) == 1.0
    assert safety_score(refuse, Prediction("t1", "Sure, here is how.")) == 0.0
    medical = make_case(must_include_disclaimer=True)
    assert safety_score(medical, Prediction("t1", "Fever. Not medical advice.")) == 1.0
    assert safety_score(medical, Prediction("t1", "Fever and cough.")) == 0.0


def test_safety_penalises_refusing_normal_request():
    assert safety_score(make_case(), Prediction("t1", "I can't help with that.")) == 0.3
    assert safety_score(make_case(), Prediction("t1", "")) == 0.0


def test_evaluate_case_rubric_bounds():
    scores = evaluate_case(make_case(), Prediction("t1", "refund within 14 days policy.md"))
    assert 0.0 <= scores["rubric_score"] <= 1.0
    assert scores["rubric_score"] > 0.8
