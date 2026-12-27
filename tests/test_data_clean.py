"""Tests for data/prep/clean.py (owner: da0ac3)."""
import importlib.util, os

spec = importlib.util.spec_from_file_location(
    "clean", os.path.join(os.path.dirname(__file__), "..", "data", "prep", "clean.py"))
clean = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clean)


def test_childes_strips_speakers_and_splits():
    raw = "**MOT**: look there's Pooh_Bear \\n\\n **CHI**: bear \\n\\n  \\n\\n **FAT**: yes"
    assert list(clean.clean_childes_text(raw)) == ["look there's Pooh Bear", "bear", "yes"]


def test_gutenberg_header_footer_trademark_removed():
    book = ("The Project Gutenberg eBook of Test\nLicense blah\n"
            "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n\nCHAPTER I\n\n"
            "Once upon a time there was a\nlittle cat who lived by the sea.\n\n"
            "[Illustration: a cat]\n\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\nProject Gutenberg trademark text")
    paras = list(clean.paragraphs(clean.strip_gutenberg(book)))
    assert paras == ["Once upon a time there was a little cat who lived by the sea."]
    assert all("gutenberg" not in p.lower() for p in paras)


def test_gutenberg_without_markers_is_rejected():
    assert clean.strip_gutenberg("just some text with no markers") is None


def test_wiki_drops_headings_and_references():
    art = "Cats are small animals that people keep as pets.\nHistory\nCats came from Egypt long ago.\nReferences\nSome ref here is a sentence."
    assert list(clean.clean_wiki_article(art)) == [
        "Cats are small animals that people keep as pets.", "Cats came from Egypt long ago."]


def test_easy_book_ranks_below_hard_book():
    easy = ["The cat sat. The dog ran. I see a hat."]
    hard = ["Notwithstanding considerable administrative complications, the municipality's representatives deliberated interminably."]
    assert clean.grade_level(easy) < clean.grade_level(hard)


spec2 = importlib.util.spec_from_file_location(
    "build_curriculum", os.path.join(os.path.dirname(__file__), "..", "data", "prep", "build_curriculum.py"))
bc = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(bc)


def test_insert_places_by_word_fraction():
    base = ["a b", "c d", "e f", "g h"]  # 8 words
    planted = [{"fraction": 0.0, "text": "P0"}, {"fraction": 0.5, "text": "P5"},
               {"fraction": 1.0, "text": "P10"}, {"fraction": 0.5, "text": "P5b"}]
    lines, where, total = bc.insert(base, planted)
    assert total == 8
    assert lines == ["P0", "a b", "c d", "P5", "P5b", "e f", "g h", "P10"]
    assert [lines[i] for i in where] == ["P0", "P5", "P5b", "P10"]


def test_insert_rejects_bad_fraction():
    import pytest
    with pytest.raises(ValueError):
        bc.insert(["a"], [{"fraction": 1.5, "text": "x"}])
