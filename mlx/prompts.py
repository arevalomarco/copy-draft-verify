"""Prompts the laptop runs. Math are AIME problems or AIME-style; code are LiveCodeBench-style."""

MATH = [
    ("m1", "Find the number of ordered pairs of positive integers (a, b) such that a + b = 1000 and neither a nor b has a zero digit."),
    ("m2", "Find the remainder when 9 x 99 x 999 x ... x (the number made of 999 nines) is divided by 1000."),
    ("m3", "Let N be the number of ways to write 2010 in the form 2010 = a3*10^3 + a2*10^2 + a1*10 + a0, where the ai are integers and 0 <= ai <= 99. Find N."),
    ("m4", "Find the sum of all positive integers n such that when 1^3 + 2^3 + 3^3 + ... + n^3 is divided by n + 5, the remainder is 17."),
    ("m5", "A triangle has side lengths 13, 14 and 15. Find the radius of its inscribed circle, the radius of its circumscribed circle, and the distance between the incenter and the circumcenter."),
    ("m6", "How many positive integers less than 10,000 have at most two different digits?"),
    ("m7", "A sequence is defined by a1 = 1, a2 = 3 and a(n+2) = 4*a(n+1) - a(n) for n >= 1. Find the remainder when a(12) is divided by 1000, and show that every term of the sequence is odd."),
    ("m8", "How many integers between 1 and 2025 inclusive are divisible by at least one of 3, 5 and 7, but are not divisible by 21?"),
]

_CODE_TAIL = " Write a complete Python solution as a single function, explain why it is correct, state its time complexity, and include three test cases with their expected outputs."
CODE = [
    ("c1", "Given a string s and an integer k, return the length of the longest substring of s that contains at most k distinct characters." + _CODE_TAIL),
    ("c2", "Given an array of n integers and a positive integer k, count the number of non-empty contiguous subarrays whose sum is divisible by k." + _CODE_TAIL),
    ("c3", "Given a grid of 0s and 1s where 1 marks a wall, count the number of distinct shortest paths from the top-left cell to the bottom-right cell moving in the four directions, modulo 1,000,000,007. Return 0 if the target is unreachable." + _CODE_TAIL),
    ("c4", "You are given a weighted directed graph with n nodes and a list of edges (u, v, w). You may halve the weight of at most one edge (rounding down). Return the minimum cost to travel from node 0 to node n-1, or -1 if it is impossible." + _CODE_TAIL),
    ("c5", "Given a list of closed integer intervals and a list of query points, return for each query how many intervals contain it. There can be up to 200,000 intervals and 200,000 queries." + _CODE_TAIL),
    ("c6", "Design a data structure that supports get(key) and put(key, value) for a least-recently-used cache with a fixed capacity, both in O(1) time. Implement it in Python without using OrderedDict." + _CODE_TAIL),
]
ALL = [("math", i, p) for i, p in MATH] + [("code", i, p) for i, p in CODE]


def problems(tok):
    """id -> (kind, prompt token ids) for every prompt the laptop runs: the development prompts above, the
    benchmark problems of data/problems.json and ../h100/data/aime30.json (rendered here), and the AIME 2025 and
    hard LiveCodeBench prompts of ../h100/distill/data/eval_prompts.jsonl (stored already rendered by the same
    chat template, with their instruction suffix)."""
    import json
    import os

    from traces import encode

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    out = {pid: (kind, encode(tok, text)) for kind, pid, text in ALL}
    for f in (os.path.join(root, "h100", "data", "aime30.json"), os.path.join(here, "data", "problems.json")):
        for p in json.load(open(f)):
            out[p["id"]] = (p["kind"], encode(tok, p["text"]))
    for line in open(os.path.join(root, "h100", "distill", "data", "eval_prompts.jsonl")):
        p = json.loads(line)
        out.setdefault(p["id"], (p["kind"], p["prompt_ids"]))
    return out
