

def test_repair_glued_summary_sentences():
    from app.core.data import repair_glued
    from app.core.text import split_sentences
    out = split_sentences(repair_glued('Sales rose.The firm said U.S. demand grew.Shares fell 3.5%.'))
    assert len(out) == 3 and out[1].startswith("The firm")


def test_infer_categories_only_for_full_bbc_size():
    from app.core.data import _infer_categories
    cats = _infer_categories(2225)
    assert cats[0] == "business" and cats[-1] == "tech" and len(cats) == 2225
    assert _infer_categories(100) is None
