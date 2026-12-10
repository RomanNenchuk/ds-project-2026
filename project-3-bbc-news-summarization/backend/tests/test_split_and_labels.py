import pytest

from app.core.data import SPLITS, assert_no_leakage, split_doc_ids
from app.core.labeling import label_sentences
from app.core.text import extract_title, split_sentences


def test_split_is_disjoint_complete_and_deterministic(corpus):
    ids = [d.doc_id for d in corpus.docs]
    cats = [d.category for d in corpus.docs]
    a = split_doc_ids(ids, cats, 0.15, 0.15, 42)
    b = split_doc_ids(ids, cats, 0.15, 0.15, 42)
    assert a == b
    assert sum(len(v) for v in a.values()) == len(ids)
    sets = [set(a[s]) for s in SPLITS]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert set().union(*sets) == set(ids)


def test_split_is_stratified_by_category(corpus):
    for c in corpus.categories:
        in_cat = [d for d in corpus.docs if d.category == c]
        for s in SPLITS:
            assert any(d.split == s for d in in_cat)


def test_sentences_never_cross_splits(corpus):
    owner = {}
    for d in corpus.docs:
        assert owner.setdefault(d.doc_id, d.split) == d.split
    assert_no_leakage(corpus.docs)


def test_leakage_detector_catches_duplicate(corpus):
    import copy
    bad = copy.deepcopy(corpus.docs[:2])
    bad[1].doc_id, bad[1].split = bad[0].doc_id, "test" if bad[0].split != "test" else "train"
    with pytest.raises(AssertionError):
        assert_no_leakage(bad)


def test_labels_align_paraphrased_sentences_one_to_one():
    src = ["The firm said profits rose by 12 per cent to 40 million in the third quarter.",
           "Many observers believe the situation could change.",
           "Talks continue in Frankfurt after the weekend."]
    ref = ["Firm said profits rose by 12 per cent to 40 million.", "Talks continue in Frankfurt."]
    assert label_sentences(src, ref, 0.5) == [1, 0, 1]
    # one reference sentence can only claim one source sentence
    assert sum(label_sentences([src[0], src[0]], [ref[0]], 0.5)) == 1


def test_sentence_splitter_handles_abbreviations_and_title():
    s = split_sentences("Mr. Smith met Dr. Jones in the U.S. on Monday. They agreed. \"Fine,\" he said.\n\nNew para here.")
    assert s[0].startswith("Mr. Smith") and "Monday." in s[0] and len(s) == 4
    assert extract_title("Big headline here\n\nBody text follows. More.")[0] == "Big headline here"
