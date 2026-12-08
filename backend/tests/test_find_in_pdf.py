from backend.rag.find_in_pdf import search_pages

PAGES = {
    1: "We announced a total dividend of ₹ 48 per share.",
    2: "Dividend per share (in ₹) 48",
    3: "Revenue grew 9.6 percent.",
}


def test_finds_the_phrase_only_where_it_appears():
    assert [page for page, _ in search_pages(PAGES, "48 per share")] == [1]


def test_matching_ignores_case_and_line_breaks():
    pages = {5: "Total\ndividend   OF\n₹ 48"}
    assert [page for page, _ in search_pages(pages, "total dividend of")] == [5]


def test_phrase_not_found_returns_empty_list():
    assert search_pages(PAGES, "stock split") == []