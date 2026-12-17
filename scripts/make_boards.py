"""Generate pipeable test boards for `/codenames new_board`.

Each board is written as tests/boards/<name>.txt:
  - header lines starting with '#': team, good clues, clues to avoid
  - 25 words, one per line, left-to-right then top-to-bottom (5x5 grid)
  - 25 assignment letters, one per line, same order (r red, b blue, x assassin, i innocent)
It also writes tests/sessions/<name>.txt: a full command stream
(/codenames new_board, the board, then guess 1/2/3) to pipe into the CLI.
Usage:  python scripts/make_boards.py [tests/boards]
"""
import random, sys, os

# name, team, desc, {role: words}, good clues, bad clues
BOARDS = [
 ("01_prototype", "r", "The original prototype board (examples/board1.json).",
  dict(r="nurse hospital beach pilot plane bark tree dog spring".split(),
       b="apple cat bank river ship china ice_cream knight".split(),
       i="bat ruler glass horn lemon snow bolt".split(),
       x=["scuba_diver"]),
  ["FLIGHT 2 (pilot, plane)", "WOOF 2 (dog, bark)", "MEDICAL 2 (nurse, hospital)"],
  ["AIRPORT 3 (the prototype's bad pick: pilot, plane, hospital)", "OCEAN / SEA (beach -> scuba diver)", "BASEBALL (bat)", "BEECH (sounds like beach)"]),
 ("02_space_trap", "r", "Space words split across teams with STAR as the assassin.",
  dict(r="moon rocket comet piano guitar drum lion tiger crown".split(),
       b="mars telescope violin cheetah king queen zoo jungle".split(),
       i="kettle sock ladder pillow tractor bucket fence".split(),
       x=["star"]),
  ["BAND 3 (piano, guitar, drum)", "ROAR 2 (lion, tiger)", "LAUNCH 2 (rocket, comet)"],
  ["SPACE / GALAXY (star, mars)", "ROCK (star, guitar)", "ROYAL (king, queen)", "ORCHESTRA (violin)"]),
 ("03_kitchen", "r", "Easy themed board: one tight kitchen cluster for red.",
  dict(r="oven kettle spoon fork pan toaster apron chef whisk".split(),
       b="hammer drill saw wrench nail screw ladder bolt".split(),
       i="cloud river desert mountain forest island valley".split(),
       x=["knife"]),
  ["COOK 3 (oven, pan, chef)", "BREAKFAST 2 (toaster, kettle)", "UTENSIL 2 (spoon, fork)"],
  ["CUTLERY (knife)", "SHARP (knife, saw)", "TOOL (blue tools)"]),
 ("04_blue_team", "b", "Blue has 9 and is the spymaster's team. Tests team handling.",
  dict(b="whale shark dolphin octopus coral anchor sail harbor wave".split(),
       r="cactus camel sand oasis dune scorpion pyramid sphinx".split(),
       i="pencil eraser notebook folder ruler marker globe".split(),
       x=["submarine"]),
  ["MAMMAL 2 (whale, dolphin)", "BOAT 2 (anchor, sail)", "REEF 2 (coral, shark)"],
  ["SEA / OCEAN / DEEP / UNDERWATER (submarine)", "EGYPT (red)", "NAVY (submarine)"]),
 ("05_double_meanings", "r", "Polysemous words (bank, bat, crane, mouse) to test sense mixing.",
  dict(r="bank vault coin bat glove pitcher mouse keyboard screen".split(),
       b="river stream crane heron owl cheese trap tail".split(),
       i="umbrella candle mirror ticket violin jacket parade".split(),
       x=["cave"]),
  ["COMPUTER 3 (mouse, keyboard, screen)", "BASEBALL 3 (bat, glove, pitcher)", "MONEY 2 (bank, coin)"],
  ["BIRD (crane, heron, owl)", "VAMPIRE / NIGHT (bat, owl, cave)", "WATER (river, pitcher)"]),
 ("06_assassin_bait", "r", "Red cluster sits right next to the assassin; safe clues must be narrow.",
  dict(r="fire smoke ash flame match candle torch spark coal".split(),
       b="ice snow frost glacier igloo penguin winter sled".split(),
       i="bread lawyer button tennis pocket garden mirror".split(),
       x=["volcano"]),
  ["BIRTHDAY 2 (candle, match)", "BARBECUE 2 (coal, flame)", "CIGARETTE 2 (smoke, ash)"],
  ["HOT / HEAT / BURN / LAVA (volcano)", "ERUPT (volcano)", "COLD (blue)"]),
 ("07_sparse_endgame", "r", "Unrelated words, no obvious clusters. Good 1-clues and cautious 2s only.",
  dict(r="lawyer pumpkin saturn robot violin anchor dragon glacier umbrella".split(),
       b="ghost wallet bridge pirate engine cactus noodle crown".split(),
       i="pencil fountain tennis ladder button marble pillow".split(),
       x=["ninja"]),
  ["RAIN 1 (umbrella)", "RINGS 1 (saturn)", "ICE 1 (glacier)", "STRINGS 1 (violin)"],
  ["HALLOWEEN 2 (ghost is blue)", "SWORD (ninja, pirate, dragon)", "TREASURE (pirate)"]),
 ("08_people_jobs", "r", "Jobs and workplaces; tests associative (Numberbatch-style) links.",
  dict(r="doctor nurse teacher school farmer tractor judge court pilot".split(),
       b="chef kitchen baker oven barber scissors plumber pipe".split(),
       i="planet tulip saturday ocean violin marble window".split(),
       x=["police"]),
  ["HOSPITAL 2 (doctor, nurse)", "CLASSROOM 2 (teacher, school)", "BARN 2 (farmer, tractor)", "VERDICT 2 (judge, court)"],
  ["LAW / CRIME / JUSTICE (judge, court -> police)", "JOB / WORK (too broad, hits blue jobs)"]),
 ("09_compound_rules", "r", "Board words that block lots of clue forms (legality checks).",
  dict(r="fire_engine ice_cream football snowman sunflower moonlight rainbow cupcake firework".split(),
       b="fireplace iceberg footprint snowball sunlight moon rain cup".split(),
       i="lamp drum wolf pearl tooth sock bench".split(),
       x=["hot_dog"]),
  ["COLORS 1 (rainbow)", "DESSERT 2 (ice cream, cupcake)", "PETALS 1 (sunflower)"],
  ["FIRE / ICE / SNOW / SUN / FOOT / RAIN (illegal: part of a board word)", "SUMMER (sunlight, ice cream, hot dog)"]),
 ("10_mixed_hard", "r", "Realistic tournament-style board with overlapping themes.",
  dict(r="paris tower knight chess castle horse bishop circus clown".split(),
       b="london bridge eagle lion shield crown pound thames".split(),
       i="hospital soup cloud diamond fork tablet engine".split(),
       x=["queen"]),
  ["EIFFEL 2 (paris, tower)", "CARNIVAL 2 (circus, clown)", "SADDLE 1 (horse)"],
  ["CHECKMATE / ROOK / PIECE (chess cluster is tempting but QUEEN is the assassin)", "ENGLAND / ROYAL (queen, blue)", "MEDIEVAL (castle, knight, crown, shield)"]),
]

def build(name, team, desc, roles, good, bad, seed):
    cards = [(w, r) for r, ws in roles.items() for w in ws]
    counts = {r: len(ws) for r, ws in roles.items()}
    other = "b" if team == "r" else "r"
    assert len(cards) == 25, (name, len(cards))
    assert counts[team] == 9 and counts[other] == 8 and counts["i"] == 7 and counts["x"] == 1, (name, counts)
    words = [w for w, _ in cards]
    assert len(set(words)) == 25, (name, "duplicate word")
    random.Random(seed).shuffle(cards)
    out = [f"# board: {name}", f"# team: {'red' if team=='r' else 'blue'} (9 words)", f"# {desc}"]
    out += [f"# good: {g}" for g in good] + [f"# avoid: {b}" for b in bad]
    out += ["# grid:"]
    for row in range(5):
        out.append("#   " + "  ".join(f"{w.replace('_',' ').upper()}({r})" for w, r in cards[row*5:row*5+5]))
    out += [w.replace("_", " ") for w, _ in cards] + [r for _, r in cards]
    return "\n".join(out) + "\n"

if __name__ == "__main__":
    outdir = sys.argv[1] if len(sys.argv) > 1 else "tests/boards"
    os.makedirs(outdir, exist_ok=True)
    for i, b in enumerate(BOARDS):
        with open(os.path.join(outdir, b[0] + ".txt"), "w") as f:
            f.write(build(*b, seed=i))
    sessdir = os.path.join(os.path.dirname(outdir.rstrip("/")), "sessions")
    os.makedirs(sessdir, exist_ok=True)
    for i, b in enumerate(BOARDS):
        body = build(*b, seed=i)
        cmds = [f"# session: new_board + guesses for {b[0]}", "/codenames new_board", body.rstrip("\n")]
        if b[1] == "b":
            cmds.append("/codenames team b")
        cmds += ["/codenames guess 1", "/codenames guess 2", "/codenames guess 3"]
        with open(os.path.join(sessdir, b[0] + ".txt"), "w") as f:
            f.write("\n".join(cmds) + "\n")
    print(f"wrote {len(BOARDS)} boards to {outdir} and sessions to {sessdir}")
