import numpy as np

from app.core.features import ALL_FEATURES, FEATURE_GROUPS, FeaturePipeline, resolve_feature_names, textrank


def _docs(corpus, split):
    return corpus.split_docs(split)


def test_feature_table_shape_and_no_nans(corpus):
    train = _docs(corpus, "train")[:60]
    pipe = FeaturePipeline().fit(train)
    t = pipe.transform(train[:5])
    assert list(t.X.columns) == ALL_FEATURES
    assert len(t.X) == sum(len(d.sentences) for d in train[:5])
    assert not t.X.isna().any().any()
    assert np.allclose(np.linalg.norm(t.emb, axis=1)[np.linalg.norm(t.emb, axis=1) > 0], 1, atol=1e-4)


def test_position_and_lexical_features(corpus):
    train = _docs(corpus, "train")[:60]
    pipe = FeaturePipeline().fit(train)
    d = train[0]
    t = pipe.transform([d])
    n = len(d.sentences)
    assert t.X["pos_abs"].tolist() == list(range(n))
    assert t.X["pos_rel"].iloc[0] == 0 and t.X["pos_rel"].iloc[-1] == 1
    assert t.X["is_first"].tolist() == [1] + [0] * (n - 1)
    has_digit = [int(any(c.isdigit() for c in s)) for s in d.sentences]
    assert t.X["has_number"].astype(int).tolist() == has_digit


def test_textrank_is_normalised_and_prefers_central_node():
    sim = np.array([[1, .9, .8, 0], [.9, 1, .7, 0], [.8, .7, 1, .1], [0, 0, .1, 1]], float)
    tr = textrank(sim)
    assert abs(tr.mean() - 1) < 1e-6 and tr.argmax() == 2 and tr.argmin() == 3


def test_vectorizer_is_fit_on_train_only(corpus):
    train, test = _docs(corpus, "train")[:40], _docs(corpus, "test")[:10]
    marker = "zzqxunseenword"
    test[0].sentences[0] += f" {marker} {marker}"
    train[0].sentences[0] += " "  # no-op, keeps both lists referenced
    pipe = FeaturePipeline().fit(train)
    assert marker not in pipe.tfidf.vocabulary_
    pipe.transform(test)  # transforming must not extend the vocabulary
    assert marker not in pipe.tfidf.vocabulary_
    test[0].sentences[0] = test[0].sentences[0].replace(f" {marker} {marker}", "")


def test_scaler_statistics_come_from_train(corpus):
    train, test = _docs(corpus, "train")[:50], _docs(corpus, "test")[:10]
    pipe = FeaturePipeline().fit(train)
    mean_before = pipe.scaler.mean_.copy()
    pipe.scale(pipe.transform(test).X)
    assert np.array_equal(mean_before, pipe.scaler.mean_)


def test_feature_group_selection():
    names = resolve_feature_names(["graph", "position"])
    assert names == [f for f in ALL_FEATURES if f in FEATURE_GROUPS["position"]["features"] + FEATURE_GROUPS["graph"]["features"]]
