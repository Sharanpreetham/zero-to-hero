"""Score the count-based bigram on the same held-out names as step 2.

Run prepare_data.py first. The split repeats step 2: seed 42, shuffled words, 80/10/10.
"""
import math
import random
from collections import Counter
from pathlib import Path


def pairs(words):
    for word in words:
        letters = "." + word + "."
        yield from zip(letters, letters[1:])


def cross_entropy(train, held_out, smoothing=1):
    """Mean negative log-likelihood of held_out under a smoothed bigram table fitted on train."""
    counts = Counter(pairs(train))
    totals = Counter()
    for (first, _), n in counts.items():
        totals[first] += n
    scores = [-math.log((counts[pair] + smoothing) / (totals[pair[0]] + 27 * smoothing)) for pair in pairs(held_out)]
    return sum(scores) / len(scores)


if __name__ == "__main__":
    words = Path(__file__).with_name("names.txt").read_text().splitlines()
    random.seed(42)
    random.shuffle(words)
    first, second = int(0.8 * len(words)), int(0.9 * len(words))
    train = words[:first]
    print(f"train {cross_entropy(train, train):.4f}")
    print(f"val   {cross_entropy(train, words[first:second]):.4f}")
