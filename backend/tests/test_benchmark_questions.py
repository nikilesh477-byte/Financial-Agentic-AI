import pytest

from backend.vectorstores.questions import QUESTIONS, find_candidate_pages

FAKE_PAGES = {
    1: "Permanent employees: 2,52,753 standalone",
    2: "Resolution\nHub is open",
    3: "Permanent 2, 52,753",
}


def test_question_ids_are_unique():
    ids = [q.qid for q in QUESTIONS]
    assert len(ids) == len(set(ids))


def test_every_question_has_keywords():
    assert all(q.keyword_groups and all(q.keyword_groups) for q in QUESTIONS)


def test_candidate_pages_need_every_group():
    assert find_candidate_pages(FAKE_PAGES, [["2,52,753"], ["standalone"]]) == [1]


def test_candidate_matching_ignores_case_and_extra_spaces():
    assert find_candidate_pages(FAKE_PAGES, [["resolution hub"]]) == [2]
    assert find_candidate_pages(FAKE_PAGES, [["2,52,753"]]) == [1, 3]


def test_empty_keyword_list_is_rejected():
    with pytest.raises(ValueError):
        find_candidate_pages(FAKE_PAGES, [])


def test_relevant_pages_are_positive_and_unique():
    for q in QUESTIONS:
        assert all(p >= 1 for p in q.relevant_pages)
        assert len(q.relevant_pages) == len(set(q.relevant_pages))