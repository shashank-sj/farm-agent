from farm_agent.agri_qa import DATASET_ID
from farm_agent.retrieval.index import Chunk
from farm_agent.tools.rag_tool import format_hits, source_for_chunk
from farm_agent.tools.sources import Source, cited_numbers, cited_sources, render_sources


def test_cited_numbers_in_order_of_first_appearance():
    assert cited_numbers("Use urea [2] then DAP [1, 3]; again urea [2] and [4,5].") == [2, 1, 3, 4, 5]
    assert cited_numbers("no citations here") == []


def test_only_cited_sources_that_a_tool_returned_are_listed():
    sources = [Source(1, "guide.txt"), Source(2, "guide.txt"), Source(3, "pests.pdf", detail="p. 4")]
    answer = "Split the dose [3] and water first [1]. See also [7]."
    assert [s.n for s in cited_sources(answer, sources)] == [3, 1]
    assert render_sources(answer, sources) == "**Sources**\n- [3] pests.pdf — p. 4\n- [1] guide.txt"
    assert render_sources("No citations.", sources) == ""


def test_passages_from_the_same_place_share_a_line():
    sources = [Source(1, "guide.txt"), Source(2, "other.txt"), Source(3, "guide.txt")]
    assert render_sources("a [3] b [2] c [1]", sources) == "**Sources**\n- [1] [3] guide.txt\n- [2] other.txt"


def test_web_titles_and_urls_cannot_break_the_markdown():
    sources = [Source(1, "Onion price [live]\n today", "https://enam.gov.in/a b(c)"),
               Source(2, "Click me", "javascript:alert(1)")]
    out = render_sources("[1] [2]", sources)
    assert "- [1] [Onion price (live) today](https://enam.gov.in/a%20b%28c%29)" in out
    assert "- [2] Click me" in out and "javascript" not in out


def test_knowledge_base_chunks_are_labelled_for_people():
    qa = Chunk(0, "Q: What is crop rotation?\nA: Growing different crops in turn.", DATASET_ID, {"kind": "qa"})
    doc = Chunk(1, "Apply urea in splits.", "wheat_guide.pdf", {"kind": "document", "page": 4})
    plain = Chunk(2, "Sow in November.", "wheat_cultivation_guide.txt", {"kind": "document"})

    s = source_for_chunk(3, qa)
    assert (s.n, s.title, s.detail) == (3, "KisanVaani agriculture Q&A", "“What is crop rotation?”")
    assert s.url == f"https://huggingface.co/datasets/{DATASET_ID}"
    assert source_for_chunk(4, doc) == Source(4, "wheat_guide.pdf", None, "p. 4")
    assert source_for_chunk(5, plain) == Source(5, "wheat_cultivation_guide.txt")


def test_passages_are_numbered_from_the_given_start():
    class Hit:
        def __init__(self, chunk):
            self.chunk = chunk

    hits = [Hit(Chunk(0, "first", "a.txt")), Hit(Chunk(1, "second", "b.txt"))]
    text = format_hits(hits, start=5)
    assert "[5] (source: a.txt)\nfirst" in text and "[6] (source: b.txt)\nsecond" in text


def test_sources_heading_follows_the_reply_language():
    sources = [Source(1, "guide.txt")]
    assert render_sources("[1]", sources, heading="स्रोत") == "**स्रोत**\n- [1] guide.txt"
