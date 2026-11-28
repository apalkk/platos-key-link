"""Made-up facts: answer pools, fictional names, item generation and loaders.

Each item is one fact about a fictional person in one of five relations (``RELATIONS``): a one-sentence message,
a cloze query and a paraphrased query. With the default sizes a seed has 2,000 items (500 validation, 1,500 test;
100 / 300 per relation), and each item names a wrong-message partner of the same split and relation with the same message token
count and a different answer, under the Qwen2.5 tokenizer (``wrong_id``) and the Llama-3.1 tokenizer
(``wrong_id_llama``).

Generation runs on the CPU (``scripts/make_madeup.py``). Given the seed, the Qwen2.5 and Llama-3.1
tokenizers and the system word list it is deterministic, byte for byte. Output per seed, in
``<cfg.paths.root>/<cfg.madeup.dir>/seed{S}/``:

- ``items.jsonl``: one item per line with the fields ``ITEM_FIELDS``;
- ``pools.json``: ``{relation: [answers]}``, the same for every seed;
- ``meta.json``: counts, tokenizer checks, dropped pool candidates, token-count histograms, name
  statistics and the sha256 of ``items.jsonl`` and ``pools.json``.

The pools are filtered from hand-curated candidates (``CANDIDATES``). Names are built from syllable
inventories, and each part is rejected if it is in the word list, in ``BLOCKED_PARTS``, a single
vocabulary token, or contains a pool answer.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------------------------------
# Relations, templates, constants
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Relation:
    """Templates for one relation; ``after_a`` marks answers that follow the article "a"."""

    message: str
    query: str
    paraphrase: str
    after_a: bool


RELATIONS: dict[str, Relation] = {
    "birth_city": Relation("{name} was born in {answer}.", "{name} was born in the city of",
                           "The city where {name} was born is", after_a=False),
    "profession": Relation("{name} works as a {answer}.", "{name} works as a",
                           "The job of {name} is that of a", after_a=True),
    "instrument": Relation("{name} plays the {answer}.", "{name} plays the",
                           "The instrument that {name} plays is the", after_a=False),
    "residence": Relation("{name} lives in {answer}.", "{name} lives in the country of",
                          "The country where {name} lives is", after_a=False),
    "car": Relation("{name} drives a {answer}.", "{name} drives a",
                    "The car that {name} drives is a", after_a=True),
}
SPLITS = ("val", "test")
TOKENIZER_KEYS = ("qwen", "llama")  # wrong_id is matched under qwen, wrong_id_llama under llama
WRONG_FIELD = {"qwen": "wrong_id", "llama": "wrong_id_llama"}
ITEM_FIELDS = ("id", "split", "relation", "name", "answer", "message", "query", "query_paraphrase",
               "wrong_id", "wrong_id_llama")
POOL_MIN = 25
POOL_TARGET = 30
MIN_FIRST_TOKEN_CHARS = 3
DEFAULT_LEXICON = "/usr/share/dict/words"
MAX_NAME_ATTEMPTS = 100_000
MAX_REPAIR_ROUNDS = 200

# Hand-curated candidates, most familiar first. Single words, well known, unambiguous in context.
# Vowel-initial professions and car brands are listed on purpose: the filter drops them (they would
# need "an") and the drop report shows it.
CANDIDATES: dict[str, tuple[str, ...]] = {
    "birth_city": (
        "Paris", "London", "Tokyo", "Berlin", "Madrid", "Rome", "Moscow", "Cairo", "Sydney", "Toronto",
        "Chicago", "Boston", "Dublin", "Vienna", "Prague", "Athens", "Lisbon", "Oslo", "Stockholm",
        "Helsinki", "Warsaw", "Budapest", "Istanbul", "Mumbai", "Bangkok", "Seoul", "Beijing",
        "Shanghai", "Jakarta", "Manila", "Nairobi", "Lagos", "Havana", "Montreal", "Vancouver",
        "Seattle", "Denver", "Houston", "Miami", "Atlanta", "Detroit", "Amsterdam", "Brussels",
        "Copenhagen", "Zurich", "Geneva", "Munich", "Hamburg", "Milan", "Naples", "Venice", "Barcelona",
        "Marseille", "Edinburgh", "Glasgow", "Manchester", "Liverpool", "Melbourne", "Osaka", "Kyoto",
        "Hanoi", "Tehran", "Baghdad", "Dubai", "Jerusalem", "Beirut", "Delhi", "Lima",
    ),
    "profession": (
        "teacher", "doctor", "lawyer", "nurse", "farmer", "baker", "butcher", "carpenter", "plumber",
        "pilot", "dentist", "chef", "writer", "painter", "journalist", "librarian", "mechanic",
        "surgeon", "pharmacist", "firefighter", "soldier", "sailor", "tailor", "banker", "cashier",
        "waiter", "barber", "photographer", "programmer", "scientist", "physicist", "biologist",
        "historian", "translator", "designer", "dancer", "singer", "poet", "novelist", "judge",
        "priest", "veterinarian", "locksmith", "miner", "shepherd", "professor", "sculptor", "jeweler",
        "gardener", "fisherman", "chemist", "janitor", "blacksmith", "welder", "electrician",
        "engineer", "architect", "accountant", "economist", "astronaut",
    ),
    "instrument": (
        "piano", "guitar", "violin", "drums", "flute", "trumpet", "saxophone", "clarinet", "harp",
        "trombone", "cello", "accordion", "harmonica", "banjo", "tuba", "organ", "bass", "mandolin",
        "ukulele", "oboe", "bassoon", "viola", "xylophone", "bagpipes", "sitar", "lute", "harpsichord",
        "tambourine", "keyboard", "triangle", "piccolo", "synthesizer", "recorder", "fiddle", "horn",
        "marimba", "cymbals", "bongos", "tabla", "didgeridoo", "zither", "dulcimer", "glockenspiel",
        "timpani", "bugle", "cornet", "kazoo", "ocarina", "balalaika", "bouzouki", "theremin",
        "euphonium", "vibraphone", "castanets", "maracas", "conga", "gong", "lyre",
    ),
    "residence": (
        "France", "Germany", "Italy", "Spain", "Japan", "China", "India", "Brazil", "Canada", "Russia",
        "Egypt", "Kenya", "Nigeria", "Peru", "Chile", "Argentina", "Australia", "Sweden", "Norway",
        "Finland", "Denmark", "Poland", "Greece", "Turkey", "Iran", "Iraq", "Israel", "Pakistan",
        "Vietnam", "Thailand", "Indonesia", "Malaysia", "Ireland", "Portugal", "Austria",
        "Switzerland", "Belgium", "Hungary", "Romania", "Ukraine", "Morocco", "Algeria", "Ethiopia",
        "Ghana", "Cuba", "Colombia", "Venezuela", "Bolivia", "Jamaica", "Iceland", "Mongolia", "Nepal",
        "Bangladesh", "Mexico", "Croatia", "Serbia", "Bulgaria", "Tunisia", "Uganda", "Tanzania",
        "Senegal", "Ecuador", "Uruguay",
    ),
    "car": (
        "Toyota", "Honda", "Ford", "BMW", "Mercedes", "Volkswagen", "Nissan", "Mazda", "Subaru",
        "Hyundai", "Kia", "Chevrolet", "Tesla", "Porsche", "Ferrari", "Lamborghini", "Jaguar", "Volvo",
        "Peugeot", "Renault", "Fiat", "Cadillac", "Lexus", "Buick", "Dodge", "Jeep", "Chrysler",
        "Mitsubishi", "Suzuki", "Bentley", "Maserati", "Bugatti", "McLaren", "Skoda", "Saab", "Pontiac",
        "Lincoln", "Mini", "Lotus", "Lancia", "Dacia", "Datsun", "Rivian", "Polestar", "Hummer",
        "Plymouth", "Proton", "Tata", "Geely", "Lada", "Daewoo", "Holden", "Packard", "Studebaker",
        "Koenigsegg", "Pagani", "Audi", "Acura", "Opel", "Infiniti",
    ),
}

# Words whose first sound is a vowel although the first letter is a consonant ("an hour").
SILENT_H_PREFIXES = ("hour", "honest", "honor", "honour", "heir", "herb")
# Letters whose spoken name starts with a vowel sound ("an FBI agent"); matters for acronyms only.
VOWEL_SOUND_LETTERS = "AEFHILMNORSX"

# ----------------------------------------------------------------------------------------------
# Name inventories and blocklists
# ----------------------------------------------------------------------------------------------

INITIAL_ONSETS: tuple[tuple[str, float], ...] = (
    ("", 2), ("b", 2), ("br", 1), ("d", 2), ("dr", 1), ("f", 1), ("g", 1), ("gr", 1), ("h", 1),
    ("j", 1), ("k", 2), ("kr", 1), ("l", 2), ("m", 2), ("n", 2), ("p", 1), ("r", 2), ("s", 2),
    ("sh", 1), ("st", 1), ("t", 2), ("th", 1), ("tr", 1), ("v", 2), ("w", 1), ("z", 1),
)
MEDIAL_ONSETS: tuple[tuple[str, float], ...] = (
    ("b", 1), ("d", 2), ("g", 1), ("k", 2), ("l", 3), ("m", 2), ("n", 3), ("r", 3), ("s", 2),
    ("t", 2), ("v", 2), ("z", 1), ("th", 1), ("sh", 1),
)
VOWELS: tuple[tuple[str, float], ...] = (("a", 4), ("e", 3), ("i", 3), ("o", 3), ("u", 0.5))
MEDIAL_CODAS: tuple[tuple[str, float], ...] = (("", 12), ("l", 1), ("n", 1), ("r", 1), ("s", 0.5))
# Consonants allowed to follow a medial coda (keeps clusters such as "ld", "rk", "nd", "st").
CODA_ONSETS: dict[str, tuple[str, ...]] = {
    "l": ("b", "d", "g", "k", "m", "t", "v", "z"),
    "n": ("d", "g", "k", "t", "v", "z"),
    "r": ("b", "d", "g", "k", "m", "n", "t", "v", "z"),
    "s": ("k", "m", "t"),
}
FINAL_CODAS: dict[str, tuple[tuple[str, float], ...]] = {
    "first": (("", 6), ("n", 3), ("r", 2), ("l", 2), ("s", 1), ("th", 1), ("x", 0.5), ("k", 0.5)),
    "last": (("", 1), ("n", 3), ("r", 2), ("l", 2), ("s", 1), ("k", 2), ("ck", 1), ("th", 1),
             ("x", 0.5), ("nd", 1), ("rk", 0.5), ("lk", 0.5), ("m", 1), ("t", 1), ("sh", 0.5)),
}
SYLLABLE_WEIGHTS: tuple[tuple[int, float], ...] = ((2, 0.65), (3, 0.35))
MAX_PART_CHARS = 8
MAX_SAME_CONSONANT = 2  # one consonant letter three times ("Kekorkick") reads as noise

MIN_PART_CHARS = 5  # four-letter parts ("Lera", "Esha") collide with real names most often
# Parts the inventory can produce that are real given names, surnames, brands, fictional or
# foreign words or otherwise loaded, but that are absent from the word list and are not single
# tokens. Found by reading generated candidates; lowercase.
BLOCKED_PARTS = frozenset({
    # given names and surnames
    "adalin", "adara", "akito", "aleta", "alina", "alira", "amara", "anika", "askin", "azari",
    "baldo", "barin", "bashir", "beren", "bezos", "bilal", "birgith", "bodan", "borin", "boris",
    "brena", "brielle", "broman", "daken", "dalin", "dalvin", "damir", "danza", "darek", "darin",
    "davin", "delan", "delia", "deven", "devin", "dodik", "donda", "dorel", "dorin", "doron",
    "elara", "elemer", "elodi", "ergin", "evander", "favino", "fethi", "galen", "galin", "garin",
    "gasim", "gaten", "gerdes", "gernot", "girma", "hakon", "halil", "halim", "imara", "inara",
    "irina", "isadora", "jalen", "janar", "jarda", "jarek", "jarin", "jerzi", "jitin", "josten",
    "julan", "kaden", "kadir", "kalen", "kamen", "kamila", "karin", "karki", "kavin", "keren",
    "kiran", "kiril", "kisha", "kolin", "korin", "kovak", "kozak", "kozol", "kriti", "ladan",
    "lalith", "lavina", "lekan", "lenka", "levar", "libor", "liora", "lorin", "makena", "malin",
    "manan", "maran", "mardan", "marek", "marin", "matan", "mateo", "mirela", "mirek", "miren",
    "miron", "mondal", "moradi", "nadar", "nadia", "nalani", "nalin", "nando", "naren", "natan",
    "navas", "navon", "nethan", "nathen", "neris", "nevan", "nezir", "nikita", "ninel", "nomar",
    "onora", "pavel", "piven", "radek", "raden", "ramesh", "ramil", "ramona", "ranim", "ranko",
    "rasha", "rolan", "ronak", "rushi", "sabin", "samir", "sanda", "selen", "selin", "selma",
    "senka", "seren", "shekar", "sheril", "sherol", "shilo", "shoma", "sobol", "soner", "sorin",
    "soren", "stana", "surin", "tabita", "talen", "tamsin", "tanel", "taran", "teodor", "tevon",
    "thimo", "tinzin", "tiril", "tomas", "tomek", "torin", "tosin", "travon", "valen", "varek",
    "varol", "vasek", "veran", "vesna", "vidan", "westin", "zarina", "zenon", "zenos", "zoran",
    "bader", "bekim", "belal", "birol", "davor", "delon", "disha", "draven", "drostan", "dugin",
    "ermal", "eshan", "fazal", "garen", "gidon", "ilmar", "jalal", "kader", "kanan", "karan",
    "karun", "konomi", "kosma", "lemos", "lerman", "loras", "magar", "manish", "meral", "milen",
    "montel", "nilton", "nisar", "nitasha", "polat", "rader", "rinat", "ritik", "sagal", "sathesh",
    "detisha", "sedin", "segun", "senol", "shivon", "stanger", "stanko", "stengel", "tarik", "tasheka",
    "vashek",
    "tharun", "thinesh", "torkil", "toshi", "valon", "vidas", "vikas", "waris", "wilem", "zevon",
    "zusak",
    # brands, places, fiction and foreign or loaded words
    "alanon", "balin", "besos", "betar", "bibel", "bolex", "bonzo", "bresil", "buthan", "dalas",
    "danon", "darmok", "dastan", "dizon", "doden", "dogen", "drano", "eroto", "fendi", "fireston",
    "ganon", "gildor", "gitar", "hanzi", "himen", "holon", "hormel", "hosur", "jamun", "jiren",
    "kanon", "kiler", "kotel", "kreta", "lanos", "lingon", "livin", "lovin", "lumos", "magik",
    "magix", "midol", "mintel", "misir", "monin", "morgoth", "movin", "namor", "narok", "nashi",
    "naver", "omalet", "pizan", "radison", "rasta", "ravon", "sagat", "samick", "shera", "shizo",
    "shonan", "shugar", "shulker", "shumen", "shuri", "sodor", "sothoth", "soveti", "stasi", "stoli",
    "tavor", "teror", "tesol", "thena", "tikal", "trantor", "turok", "valar", "vesak", "virgen",
})
# Substrings that make a name read as a slur, obscenity or other loaded word (in any language).
BANNED_SUBSTRINGS = (
    "fuck", "shit", "cunt", "dick", "cock", "piss", "porn", "rape", "slut", "whore", "nazi", "hitler",
    "nig", "fag", "kike", "spic", "anal", "anus", "penis", "vagin", "sex", "tit", "butt", "fart",
    "poop", "turd", "jizz", "homo", "retard", "isis", "jihad", "kill", "dead", "satan", "molest",
    "jerk", "vomi", "joder", "sibal", "tarado", "drunk", "ratard",
)

# ----------------------------------------------------------------------------------------------
# Tokenizer helpers
# ----------------------------------------------------------------------------------------------


def load_tokenizers(paths: Mapping[str, str]) -> dict[str, Any]:
    """Load the tokenizers named in ``paths`` (keys ``TOKENIZER_KEYS``) from local snapshot dirs."""
    from transformers import AutoTokenizer  # deferred: the loaders below do not need transformers

    if set(paths) != set(TOKENIZER_KEYS):
        raise ValueError(f"need tokenizer paths for exactly {TOKENIZER_KEYS}, got {sorted(paths)}")
    toks = {}
    for key in TOKENIZER_KEYS:
        p = Path(paths[key])
        if not (p / "tokenizer.json").is_file():
            raise FileNotFoundError(f"{key}: no tokenizer.json in {p}")
        toks[key] = AutoTokenizer.from_pretrained(str(p), local_files_only=True)
    return toks


def token_ids(tok: Any, text: str) -> list[int]:
    """Token ids of ``text`` with ``add_special_tokens=False``."""
    return tok(text, add_special_tokens=False).input_ids


def first_token_id(tok: Any, answer: str) -> int:
    """Id of the first token of ``" " + answer``."""
    ids = token_ids(tok, " " + answer)
    if not ids:
        raise ValueError(f"answer {answer!r} tokenises to nothing")
    return ids[0]


def token_text(tok: Any, tid: int) -> str:
    """Decoded text of one token id (leading space kept)."""
    return tok.decode([tid], clean_up_tokenization_spaces=False)


def first_token_problem(tok: Any, answer: str) -> str | None:
    """Why the first token of ``" " + answer`` is unusable as a pool key, or None if it is fine.

    It must start with the space and carry at least ``MIN_FIRST_TOKEN_CHARS`` characters after it.
    """
    text = token_text(tok, first_token_id(tok, answer))
    if not text.startswith(" "):
        return f"first token {text!r} does not start with the space"
    if len(text) - 1 < MIN_FIRST_TOKEN_CHARS:
        return f"first token {text!r} has fewer than {MIN_FIRST_TOKEN_CHARS} characters after the space"
    return None


def pool_first_ids(tok: Any, pool: Sequence[str]) -> list[int]:
    """First token id of ``" " + answer`` for every answer, in pool order.

    Raises if two answers share a first token or a first token is too short (see
    ``first_token_problem``), since restricted-choice scoring needs one distinct key per answer.
    """
    ids = [first_token_id(tok, a) for a in pool]
    for a in pool:
        problem = first_token_problem(tok, a)
        if problem is not None:
            raise ValueError(f"pool answer {a!r}: {problem}")
    if len(set(ids)) != len(ids):
        dup = [(a, token_text(tok, i)) for a, i in zip(pool, ids) if ids.count(i) > 1]
        raise ValueError(f"pool first tokens are not distinct: {dup}")
    return ids


def file_sha256(path: str | Path) -> str:
    """Hex sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------
# Answer pools
# ----------------------------------------------------------------------------------------------


def starts_with_consonant_sound(word: str) -> bool:
    """True if ``word`` takes the article "a" (acronyms are judged by the name of their first letter)."""
    if word.isupper():
        return word[0] not in VOWEL_SOUND_LETTERS
    low = word.lower()
    return low[0] not in "aeiou" and not low.startswith(SILENT_H_PREFIXES)


@dataclass
class Pools:
    """Filtered pools (answers in curated order) and every dropped candidate with its reason."""

    pools: dict[str, list[str]]
    dropped: dict[str, list[dict[str, str]]]


def build_pools(toks: Mapping[str, Any]) -> Pools:
    """Filter ``CANDIDATES`` into pools of ``POOL_TARGET`` answers under both tokenizers.

    Per relation: drop non-words, vowel-sound answers after "a" and answers whose first token is too
    short under either tokenizer; then keep candidates greedily in priority order (single token in
    Qwen, then single token in Llama, then curated order), dropping any whose first token clashes
    with a kept answer under either tokenizer, or that is a case-insensitive prefix of a kept answer
    or has one as a prefix, until ``POOL_TARGET`` are kept. Raises if fewer than ``POOL_MIN`` remain.
    """
    seen: dict[str, str] = {}
    for rel, cands in CANDIDATES.items():
        for c in cands:
            if c.lower() in seen:
                raise ValueError(f"candidate {c!r} of {rel} is already a candidate of {seen[c.lower()]}")
            seen[c.lower()] = rel
    pools: dict[str, list[str]] = {}
    dropped: dict[str, list[dict[str, str]]] = {}
    for rel, cands in CANDIDATES.items():
        drops: list[dict[str, str]] = []
        eligible: list[str] = []
        for c in cands:
            reason = None
            if not (c.isascii() and c.isalpha()):
                reason = "not a single ASCII word"
            elif RELATIONS[rel].after_a and not starts_with_consonant_sound(c):
                reason = "follows 'a' but starts with a vowel sound"
            else:
                for key in TOKENIZER_KEYS:
                    problem = first_token_problem(toks[key], c)
                    if problem is not None:
                        reason = f"{key}: {problem}"
                        break
            if reason is None:
                eligible.append(c)
            else:
                drops.append({"answer": c, "reason": reason})
        order = sorted(eligible, key=lambda c: (len(token_ids(toks["qwen"], " " + c)) > 1,
                                                len(token_ids(toks["llama"], " " + c)) > 1,
                                                cands.index(c)))
        kept: list[str] = []
        first_ids: dict[str, dict[int, str]] = {key: {} for key in TOKENIZER_KEYS}
        for c in order:
            reason = None
            for key in TOKENIZER_KEYS:
                fid = first_token_id(toks[key], c)
                if fid in first_ids[key]:
                    reason = (f"{key}: first token {token_text(toks[key], fid)!r} clashes with kept "
                              f"{first_ids[key][fid]!r}")
                    break
            if reason is None:
                for k in kept:
                    if k.lower().startswith(c.lower()) or c.lower().startswith(k.lower()):
                        reason = f"prefix clash with kept {k!r}"
                        break
            if reason is None and len(kept) == POOL_TARGET:
                reason = f"pool already has {POOL_TARGET} answers of higher priority"
            if reason is None:
                kept.append(c)
                for key in TOKENIZER_KEYS:
                    first_ids[key][first_token_id(toks[key], c)] = c
            else:
                drops.append({"answer": c, "reason": reason})
        if len(kept) < POOL_MIN:
            raise ValueError(f"{rel}: only {len(kept)} answers survive the filters (need {POOL_MIN})")
        pools[rel] = sorted(kept, key=cands.index)
        dropped[rel] = sorted(drops, key=lambda d: cands.index(d["answer"]))
    return Pools(pools=pools, dropped=dropped)


# ----------------------------------------------------------------------------------------------
# Names
# ----------------------------------------------------------------------------------------------


def load_lexicon(path: str | Path = DEFAULT_LEXICON) -> frozenset[str]:
    """Lowercased words of a one-word-per-line list (English words and many given names and surnames)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"word list {p} is missing; pass another one with --lexicon")
    words = frozenset(w.strip().lower() for w in p.read_text(encoding="utf-8", errors="strict").splitlines()
                      if w.strip())
    if len(words) < 50_000:
        raise ValueError(f"word list {p} has only {len(words)} words; expected a full dictionary")
    return words


def _pick(rng: random.Random, table: Sequence[tuple[Any, float]]) -> Any:
    return rng.choices([v for v, _ in table], weights=[w for _, w in table])[0]


def count_syllables(part: str) -> int:
    """Number of vowel groups in a name part (each inventory syllable has exactly one vowel)."""
    low, n, prev = part.lower(), 0, False
    for ch in low:
        is_v = ch in "aeiou"
        n += is_v and not prev
        prev = is_v
    return n


def _raw_part(rng: random.Random, kind: str) -> tuple[str, list[str], str]:
    """One candidate part: (capitalised text, its onset+vowel syllables, final coda)."""
    n = _pick(rng, SYLLABLE_WEIGHTS)
    text, sylls, coda = "", [], ""
    for i in range(n):
        if i == 0:
            onset = _pick(rng, INITIAL_ONSETS)
        elif coda:
            onset = rng.choice(CODA_ONSETS[coda])
        else:
            onset = _pick(rng, MEDIAL_ONSETS)
        vowel = _pick(rng, VOWELS)
        coda = _pick(rng, MEDIAL_CODAS) if i < n - 1 else _pick(rng, FINAL_CODAS[kind])
        sylls.append(onset + vowel)
        text += onset + vowel + coda
    return text.capitalize(), sylls, coda


class NameGenerator:
    """Draws fresh fictional names "First Last"; each part has 2-3 syllables and is used once.

    Each ``draw(key)`` uses its own random stream, seeded by (seed, key), so editing a blocklist
    changes only the names that hit it. A part is rejected if it is shorter than ``MIN_PART_CHARS``
    or longer than ``MAX_PART_CHARS``, repeats a syllable back to back or a consonant letter more
    than ``MAX_SAME_CONSONANT`` times, ends in a silent-looking "e", contains a banned substring or
    a pool answer, is in the word list or ``BLOCKED_PARTS``, or is a single vocabulary token
    (capitalised or lowercase, after a space) in either tokenizer. ``stats`` counts rejections.
    """

    def __init__(self, seed: int, lexicon: frozenset[str], answers: Sequence[str],
                 toks: Mapping[str, Any]) -> None:
        self.seed = seed
        self.lexicon = lexicon
        self.answers = tuple(a.lower() for a in answers)
        self.toks = toks
        self.used: set[str] = set()
        self.stats: Counter[str] = Counter()

    def reject_reason(self, part: str) -> str | None:
        """Content checks on a part (its shape is checked in ``_part``); None if acceptable."""
        low = part.lower()
        if low in self.used:
            return "already used"
        if any(b in low for b in BANNED_SUBSTRINGS):
            return "banned substring"
        if any(a in low for a in self.answers):
            return "contains a pool answer"
        if low in self.lexicon:
            return "in the word list"
        if low in BLOCKED_PARTS:
            return "in the curated blocklist"
        for key in TOKENIZER_KEYS:
            if any(len(token_ids(self.toks[key], " " + form)) == 1 for form in (part, low)):
                return f"single {key} token"
        return None

    def _part(self, rng: random.Random, kind: str) -> str:
        """A fresh valid first (``kind="first"``) or last (``kind="last"``) name part."""
        for _ in range(MAX_NAME_ATTEMPTS):
            text, sylls, coda = _raw_part(rng, kind)
            if not MIN_PART_CHARS <= len(text) <= MAX_PART_CHARS:
                reason = "length out of range"
            elif any(a == b for a, b in zip(sylls, sylls[1:])):
                reason = "repeated syllable"
            elif max(Counter(c for c in text.lower() if c not in "aeiou").values()) > MAX_SAME_CONSONANT:
                reason = "repeated consonant"
            elif not coda and text.endswith("e"):
                reason = "ends in e"
            else:
                reason = self.reject_reason(text)
            if reason is None:
                self.used.add(text.lower())
                return text
            self.stats[reason] += 1
        raise RuntimeError(f"no valid {kind} name part in {MAX_NAME_ATTEMPTS} attempts: {dict(self.stats)}")

    def draw(self, key: str) -> str:
        """A fresh "First Last" name from the random stream named by (seed, ``key``)."""
        rng = random.Random(f"keylink-madeup:{self.seed}:name:{key}")
        return f"{self._part(rng, 'first')} {self._part(rng, 'last')}"


# ----------------------------------------------------------------------------------------------
# Items
# ----------------------------------------------------------------------------------------------


def render(relation: str, name: str, answer: str) -> dict[str, str]:
    """Message, query and paraphrased query of one item."""
    r = RELATIONS[relation]
    return {"message": r.message.format(name=name, answer=answer),
            "query": r.query.format(name=name),
            "query_paraphrase": r.paraphrase.format(name=name)}


@dataclass
class Dataset:
    """One generated seed: items in file order, pools, meta; ``files()`` gives the exact bytes."""

    items: list[dict[str, Any]]
    pools: dict[str, list[str]]
    meta: dict[str, Any]

    def files(self) -> dict[str, bytes]:
        """``{"items.jsonl", "pools.json", "meta.json"}`` -> file bytes."""
        return {"items.jsonl": items_bytes(self.items), "pools.json": json_bytes(self.pools),
                "meta.json": json_bytes(self.meta)}


def items_bytes(items: Sequence[dict[str, Any]]) -> bytes:
    """JSONL bytes with the fields in ``ITEM_FIELDS`` order."""
    lines = []
    for it in items:
        if tuple(it) != ITEM_FIELDS:
            raise ValueError(f"item {it.get('id')!r} has fields {tuple(it)}, expected {ITEM_FIELDS}")
        lines.append(json.dumps(it, ensure_ascii=True) + "\n")
    return "".join(lines).encode("ascii")


def json_bytes(obj: Any) -> bytes:
    """Indented JSON bytes with a trailing newline."""
    return (json.dumps(obj, indent=2, ensure_ascii=True) + "\n").encode("ascii")


def _summary(values: Sequence[int]) -> dict[str, Any]:
    return {"min": min(values), "max": max(values), "mean": round(sum(values) / len(values), 4)}


def _histogram(values: Sequence[int]) -> dict[str, Any]:
    c = Counter(values)
    return {**_summary(values), "hist": {str(k): c[k] for k in sorted(c)}}


def _partners(items: Sequence[dict], n_msg: Sequence[int]) -> list[list[int]]:
    """Per item, the indices j != i with the same split, relation and message token count and a
    different answer (ascending)."""
    groups: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        groups[(it["split"], it["relation"], n_msg[i])].append(i)
    return [[j for j in groups[(it["split"], it["relation"], n_msg[i])] if items[j]["answer"] != it["answer"]]
            for i, it in enumerate(items)]


def generate(seed: int, toks: Mapping[str, Any], n_val: int, n_test: int,
             lexicon_path: str | Path = DEFAULT_LEXICON) -> Dataset:
    """Generate one seed: ``n_val`` + ``n_test`` items, split evenly over ``RELATIONS``.

    Answers are drawn uniformly with replacement from the pools. Every item gets a fresh name; an
    item without a wrong-message partner (same split and relation, same message token count,
    different answer) under either tokenizer gets a new name until all items have one. Then
    ``wrong_id`` is drawn among the Qwen partners, and ``wrong_id_llama`` is the same item when it
    is also a Llama partner, else drawn among the Llama partners. Separate seeded random streams are
    used for names, answers and partners.
    """
    n_rel = len(RELATIONS)
    if n_val % n_rel or n_test % n_rel or n_val <= 0 or n_test <= 0:
        raise ValueError(f"n_val={n_val} and n_test={n_test} must be positive multiples of {n_rel}")
    pool_info = build_pools(toks)
    pools = pool_info.pools
    lexicon = load_lexicon(lexicon_path)
    all_answers = [a for p in pools.values() for a in p]
    names = NameGenerator(seed, lexicon, all_answers, toks)
    rng_answer = random.Random(f"keylink-madeup:{seed}:answers")
    rng_wrong = random.Random(f"keylink-madeup:{seed}:wrong")

    items: list[dict[str, Any]] = []
    for rel in RELATIONS:
        k = 0
        for split, n_split in (("val", n_val), ("test", n_test)):
            for _ in range(n_split // n_rel):
                iid = f"s{seed}-{rel}-{k:03d}"
                name, answer = names.draw(iid), rng_answer.choice(pools[rel])
                items.append({"id": iid, "split": split, "relation": rel,
                              "name": name, "answer": answer, **render(rel, name, answer),
                              "wrong_id": None, "wrong_id_llama": None})
                k += 1
    items.sort(key=lambda it: (SPLITS.index(it["split"]), list(RELATIONS).index(it["relation"]), it["id"]))

    def count(key: str, i: int) -> int:
        return len(token_ids(toks[key], items[i]["message"]))

    n_msg = {key: [count(key, i) for i in range(len(items))] for key in TOKENIZER_KEYS}
    n_redrawn = 0
    for rnd in range(1, MAX_REPAIR_ROUNDS + 1):
        partners = {key: _partners(items, n_msg[key]) for key in TOKENIZER_KEYS}
        lonely = [i for i in range(len(items)) if any(not partners[key][i] for key in TOKENIZER_KEYS)]
        if not lonely:
            break
        for i in lonely:
            it = items[i]
            it["name"] = names.draw(f"{it['id']}/rename{rnd}")
            it.update(render(it["relation"], it["name"], it["answer"]))
            for key in TOKENIZER_KEYS:
                n_msg[key][i] = count(key, i)
        n_redrawn += len(lonely)
    else:
        raise RuntimeError(f"items still lack a wrong-message partner after {MAX_REPAIR_ROUNDS} rounds")

    n_partners = {key: [len(p) for p in partners[key]] for key in TOKENIZER_KEYS}
    n_shared = 0
    for i, it in enumerate(items):
        jq = rng_wrong.choice(partners["qwen"][i])
        jl = jq if jq in partners["llama"][i] else rng_wrong.choice(partners["llama"][i])
        n_shared += jl == jq
        it["wrong_id"], it["wrong_id_llama"] = items[jq]["id"], items[jl]["id"]

    meta = _build_meta(seed, items, pools, pool_info, toks, n_msg, n_partners, n_shared, names,
                       n_redrawn, lexicon_path, lexicon)
    ds = Dataset(items=items, pools=pools, meta=meta)
    validate(ds, toks)
    return ds


def _build_meta(seed: int, items: list[dict], pools: dict[str, list[str]], pool_info: Pools,
                toks: Mapping[str, Any], n_msg: dict[str, list[int]], n_partners: dict[str, list[int]],
                n_shared: int, names: NameGenerator, n_redrawn: int, lexicon_path: str | Path,
                lexicon: frozenset[str]) -> dict[str, Any]:
    counts = {s: {r: sum(it["split"] == s and it["relation"] == r for it in items) for r in RELATIONS}
              for s in SPLITS}
    pool_checks: dict[str, Any] = {}
    for rel, pool in pools.items():
        entry: dict[str, Any] = {"size": len(pool)}
        for key in TOKENIZER_KEYS:
            n_tok = [len(token_ids(toks[key], " " + a)) for a in pool]
            fids = pool_first_ids(toks[key], pool)
            entry[key] = {"first_ids": fids, "first_tokens": [token_text(toks[key], i) for i in fids],
                          "n_tokens": n_tok,
                          "single_token_share": round(sum(n == 1 for n in n_tok) / len(pool), 4)}
        pool_checks[rel] = entry
    tok_meta = {}
    for key in TOKENIZER_KEYS:
        d = Path(toks[key].name_or_path)
        tok_meta[key] = {"path": str(d), "tokenizer_json_sha256": file_sha256(d / "tokenizer.json")}
    return {
        "seed": seed,
        "generator": "keylink.data.madeup",
        "n_items": len(items),
        "counts": counts,
        "items_sha256": hashlib.sha256(items_bytes(items)).hexdigest(),
        "pools_sha256": hashlib.sha256(json_bytes(pools)).hexdigest(),
        "templates": {r: {"message": t.message, "query": t.query, "paraphrase": t.paraphrase}
                      for r, t in RELATIONS.items()},
        "tokenizers": tok_meta,
        "pool_rules": {"min_size": POOL_MIN, "target_size": POOL_TARGET,
                       "min_first_token_chars": MIN_FIRST_TOKEN_CHARS,
                       "first_tokens_distinct": list(TOKENIZER_KEYS), "prefix_free": True,
                       "consonant_sound_after_a": [r for r, t in RELATIONS.items() if t.after_a]},
        "pool_checks": pool_checks,
        "pool_dropped": pool_info.dropped,
        "message_tokens": {key: _histogram(n_msg[key]) for key in TOKENIZER_KEYS},
        "query_tokens": {key: _histogram([len(token_ids(toks[key], " " + it["query"])) for it in items])
                         for key in TOKENIZER_KEYS},
        "query_paraphrase_tokens": {
            key: _histogram([len(token_ids(toks[key], " " + it["query_paraphrase"])) for it in items])
            for key in TOKENIZER_KEYS},
        "wrong_partners": {**{key: _summary(n_partners[key]) for key in TOKENIZER_KEYS},
                           "wrong_id_equals_wrong_id_llama": n_shared},
        "names": {"n_parts_accepted": len(names.used), "n_items_renamed_for_partner": n_redrawn,
                  "rejections": dict(sorted(names.stats.items())),
                  "lexicon": {"path": str(lexicon_path), "sha256": file_sha256(lexicon_path),
                              "n_words": len(lexicon)},
                  "blocked_parts": len(BLOCKED_PARTS)},
    }


def validate(ds: Dataset, toks: Mapping[str, Any]) -> None:
    """Assert every invariant of a generated dataset; raises AssertionError on the first breach."""
    items, pools = ds.items, ds.pools
    by_id = {it["id"]: it for it in items}
    assert len(by_id) == len(items), "item ids are not unique"
    names = [it["name"] for it in items]
    assert len(set(names)) == len(names), "names are not unique"
    parts = [p.lower() for n in names for p in n.split(" ")]
    assert len(set(parts)) == len(parts), "a name part is used twice"
    answers = [a.lower() for p in pools.values() for a in p]
    for it in items:
        assert tuple(it) == ITEM_FIELDS, f"{it['id']}: fields {tuple(it)}"
        assert it["answer"] in pools[it["relation"]], f"{it['id']}: answer not in pool"
        assert it == {**it, **render(it["relation"], it["name"], it["answer"])}, f"{it['id']}: text"
        first, last = it["name"].split(" ")
        for p in (first, last):
            assert p.isalpha() and p[0].isupper() and 2 <= count_syllables(p) <= 3, f"bad part {p!r}"
        assert not any(a in it["name"].lower() for a in answers), f"{it['id']}: name contains an answer"
        for key in TOKENIZER_KEYS:
            w = by_id[it[WRONG_FIELD[key]]]
            assert w["id"] != it["id"], f"{it['id']}: {WRONG_FIELD[key]} is itself"
            assert (w["split"], w["relation"]) == (it["split"], it["relation"]), f"{it['id']}: partner group"
            assert w["answer"] != it["answer"], f"{it['id']}: partner has the same answer"
            assert len(token_ids(toks[key], w["message"])) == len(token_ids(toks[key], it["message"])), \
                f"{it['id']}: {WRONG_FIELD[key]} message length differs under {key}"
    for rel, pool in pools.items():
        assert len(pool) >= POOL_MIN, f"{rel}: pool too small"
        for key in TOKENIZER_KEYS:
            pool_first_ids(toks[key], pool)
        low = [a.lower() for a in pool]
        assert not any(a != b and b.startswith(a) for a in low for b in low), f"{rel}: prefix clash"
        if RELATIONS[rel].after_a:
            assert all(starts_with_consonant_sound(a) for a in pool), f"{rel}: vowel sound after 'a'"


def write_dataset(ds: Dataset, out_dir: str | Path) -> None:
    """Write ``items.jsonl``, ``pools.json`` and ``meta.json`` into ``out_dir`` (created if needed)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in ds.files().items():
        tmp = out / f".{name}.tmp"
        tmp.write_bytes(data)
        tmp.replace(out / name)


# ----------------------------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------------------------


def dataset_dir(cfg: Any, seed: int | None = None) -> Path:
    """``<cfg.paths.root>/<cfg.madeup.dir>/seed{S}``, with S = ``cfg.madeup.seed`` unless given."""
    s = cfg.madeup.seed if seed is None else seed
    return Path(cfg.paths.root) / cfg.madeup.dir / f"seed{s}"


def _load_meta(d: Path) -> dict[str, Any]:
    if not (d / "meta.json").is_file():
        raise FileNotFoundError(f"no made-up facts in {d}; run scripts/make_madeup.py")
    return json.loads((d / "meta.json").read_text())


def _verified(d: Path, name: str, expected_sha: str) -> bytes:
    data = (d / name).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != expected_sha:
        raise ValueError(f"{d / name}: sha256 {sha} does not match meta.json ({expected_sha}); "
                         "the file changed after generation")
    return data


def load_items(cfg: Any, split: str, seed: int | None = None) -> list[dict[str, Any]]:
    """Items of one split (``"val"`` or ``"test"``) in file order, after checking the sha256 in meta.json."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    d = dataset_dir(cfg, seed)
    meta = _load_meta(d)
    data = _verified(d, "items.jsonl", meta["items_sha256"])
    items = [json.loads(line) for line in data.decode("ascii").splitlines()]
    out = [it for it in items if it["split"] == split]
    expected = sum(meta["counts"][split].values())
    if len(out) != expected:
        raise ValueError(f"{d}: {len(out)} {split} items, meta.json says {expected}")
    return out


def load_pools(cfg: Any, seed: int | None = None) -> dict[str, list[str]]:
    """``{relation: [answers]}`` for a seed, after checking the sha256 in meta.json."""
    d = dataset_dir(cfg, seed)
    meta = _load_meta(d)
    return json.loads(_verified(d, "pools.json", meta["pools_sha256"]))
