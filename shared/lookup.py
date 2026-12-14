"""Prompt lookup (copy drafts): the n-gram index both decoders and the replay in model/ use to propose copied tokens."""

GMAX = 8  # longest n-gram the lookup tries to match


class Lookup:
    """Prompt-lookup index: for each g, the most recent position that follows a given g-gram."""

    def __init__(self, ctx, start):
        self.ctx = ctx
        self.d = [dict() for _ in range(GMAX + 1)]
        self.upto = 0
        self.advance(start)

    def advance(self, pos):
        # register grams ending at e (exclusive) for e <= pos - 1, so a lookup at pos never returns pos itself
        for e in range(max(self.upto, 1), pos):
            for g in range(1, min(GMAX, e) + 1):
                self.d[g][tuple(self.ctx[e - g:e])] = e
        self.upto = max(self.upto, pos)

    def match(self, pos, gmin):
        """(position to copy from, matched length) for the longest suffix match of at least gmin tokens."""
        for g in range(min(GMAX, pos), gmin - 1, -1):
            j = self.d[g].get(tuple(self.ctx[pos - g:pos]))
            if j is not None:
                return j, g
        return None, 0
