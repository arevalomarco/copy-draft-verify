from lookup import Lookup


def match(ctx, gmin=1):
    return Lookup(ctx, len(ctx)).match(len(ctx), gmin)


def test_copies_what_followed_the_last_tokens():
    assert match([1, 2, 3, 9, 1, 2, 3]) == (3, 3)


def test_prefers_the_most_recent_occurrence():
    assert match([5, 1, 7, 5, 1, 8, 5, 1]) == (5, 2)


def test_prefers_a_longer_match_over_a_more_recent_one():
    assert match([7, 3, 4, 10, 8, 3, 4, 11, 7, 3, 4]) == (3, 3)


def test_never_matches_itself():
    assert match([1, 2, 3]) == (None, 0)


def test_respects_the_minimum_match_length():
    ctx = [1, 2, 9, 2]
    assert match(ctx, gmin=2) == (None, 0)
    assert match(ctx, gmin=1) == (2, 1)


def test_sees_tokens_added_after_construction():
    ctx = [4, 5, 6]
    lk = Lookup(ctx, len(ctx))
    ctx += [4, 5]
    lk.advance(len(ctx))
    assert lk.match(len(ctx), 1) == (2, 2)
