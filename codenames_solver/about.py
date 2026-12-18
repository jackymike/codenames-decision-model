"""Text for the `about` command: how the clue solver works.

Kept here, apart from the code, so it is easy to update when the model
changes.  Each section is (heading, paragraphs).  Keep it in step with the
docstrings in solver.py, rules.py, rerank.py and winprob.py.
"""

INTRO = ("A spymaster bot. You give it the board and your team; it searches a "
         "dictionary of everyday English words for the clue that wins your team "
         "the most words, on average, without leading your operatives into the "
         "assassin or the other team's words.")

def sections():
    """The sections, with numbers read from the solver's current defaults."""
    from .solver import Settings
    from .env import ollama_model
    s = Settings()
    nb = round(s.nb_weight * 100)
    return [
        ("1. Word vectors", [
            "Every word is a point in space, and words people link (NURSE, HOSPITAL) "
            "sit close together. Closeness is a blend of two embedding models: "
            "ConceptNet Numberbatch, which captures 'is associated with' links, and "
            "GloVe, which captures words that appear together in text "
            f"({nb}% Numberbatch, {100 - nb}% GloVe).",
        ]),
        ("2. Legal, familiar clues", [
            "Candidate clues come from a list of English words, including one-word "
            "proper nouns (PARIS, EINSTEIN) but not pieces of longer names (the "
            "ANGELES of Los Angeles). A clue is dropped "
            "if it is a board word, part of one, a form of one (FISHING when FISH is "
            "showing) or sounds exactly like one (KNIGHT with NIGHT).",
            "Clues must be words an ordinary player knows, measured by word "
            "frequency. Rarer words lose ranking score, so MISSILE beats KATYUSHA.",
        ]),
        ("3. Fast screen", [
            "Every candidate gets a quick score: how close it is to its n-th best "
            "team word, minus how close it is to the most dangerous other word, with "
            "extra caution for the assassin and the other team. The best "
            f"{s.shortlist} move on.",
        ]),
        ("4. Simulated operatives", [
            "For each finalist, a model operative plays the turn thousands of times. "
            "They pick words one at a time, favouring the words closest to the clue, "
            "with some noise. They may pass when nothing is close, and they stop at "
            "the first word that isn't theirs or after n correct guesses.",
            "Each run is scored: +1 per team word, -1 for an opponent word, 0 for a "
            "neutral, and a large penalty for the assassin (--risk). The clue's "
            "expected payoff is the average. Clues are ranked by expected payoff "
            "minus the familiarity penalty, and the table shows the chance of "
            "getting all n and the assassin risk.",
        ]),
        ("5. LLM review (on by default; guess --no-rerank skips it)", [
            "Vectors sometimes link words no person would. So the best "
            f"{s.rerank_top} clues go to a reviewer playing an operative who can't see the "
            "colors: Claude (needs ANTHROPIC_API_KEY in .env), a local Kev "
            "server (--backend kev), or a model you run with Ollama such as "
            f"{ollama_model()} (--backend ollama). It flags unfair clues and rates how strongly "
            "a person would link each board word to each clue. Those ratings are "
            "blended with the vectors and the operatives are simulated again.",
            "The LLM also suggests clues of its own (--no-propose skips this), with a reason "
            "for each target. They pass the same rules, go to the same reviewer and "
            "are simulated the same way, so a proposal close to the assassin still "
            "pays for it. This finds human-style clues the vectors never surface.",
        ]),
        ("6. Win percentage (win)", [
            "Plays the whole board out hundreds of times with the solver as "
            "spymaster for both teams, using the same operative model, and counts "
            "who wins. The operatives read the board through the same vectors, so "
            "the absolute odds are optimistic; the gap between the teams is the "
            "useful part.",
            "This is a Monte Carlo estimate: each game is one random sample, so the "
            "running estimate swings at first and settles as games add up. Its margin "
            "shrinks with the square root of the number of games. Positions that come "
            "up again in later games reuse the spymaster's earlier choice. Use win "
            "--watch to follow the first games turn by turn.",
        ]),
    ]

CREDIT = "github @ jackymike + claude code"


def plain_about(width=78):
    import textwrap
    out = [textwrap.fill(INTRO, width), ""]
    for head, paras in sections():
        out.append(head)
        for p in paras:
            out.append(textwrap.fill(p, width, initial_indent="  ", subsequent_indent="  "))
        out.append("")
    out.append(CREDIT)
    return "\n".join(out)
