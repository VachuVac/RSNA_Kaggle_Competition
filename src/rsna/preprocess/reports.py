"""Reports: the free text in `train.csv` and what is derived from it at training time.

Owns Report language detection (a stopword-and-script heuristic, enough for the audit and for
routing a Report to a language-specific label rule) and, later, Derived Labels for Report-only
Studies. Training-time only: a Report never reaches inference (CLAUDE.md hard rule 8).
"""

import re
import unicodedata
from collections import Counter

# Function words and knee-report vocabulary that are frequent in one Latin-script language and
# rare in the others seen in the audit (docs/experiments/000-data-audit.md). Ambiguous words
# such as "no", "de", "en", "in" are left out on purpose.
LATIN_MARKERS: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "is", "are", "with", "there", "of", "knee", "tear"}),
    "es": frozenset({"la", "del", "con", "sin", "los", "las", "se", "señal", "rotura", "menisco", "rodilla"}),
    "tr": frozenset(
        {"ve", "bir", "ile", "diz", "çapraz", "menisküs", "normaldir", "izlenmektedir", "bulgular"}
    ),
    "de": frozenset({"der", "die", "und", "des", "mit", "im", "ohne", "kein", "keine", "meniskus", "riss"}),
    "hr": frozenset(
        {
            "je",
            "uz",
            "signala",
            "intenziteta",
            "koljena",
            "koljeno",
            "meniskusa",
            "meniska",
            "prednje",
            "uredne",
            "stražnjeg",
            "hrskavice",
            "koštani",
        }
    ),
    "nl": frozenset({"van", "het", "een", "geen", "niet", "met", "knie", "toont", "scheur"}),
    "fr": frozenset({"le", "les", "des", "du", "genou", "pas", "sans", "avec", "ménisque"}),
    "it": frozenset({"il", "di", "della", "ginocchio", "non", "che", "menisco", "lesione"}),
    "pt": frozenset({"não", "com", "sem", "joelho", "do", "da", "dos", "das", "menisco"}),
}
# Cyrillic letters that Russian has and Bulgarian lacks.
RUSSIAN_ONLY_LETTERS = frozenset("ыэё")
OTHER = "other"

_WORD = re.compile(r"[^\W\d_]+")


def detect_language(report: str) -> str:
    """ISO 639-1 code of a Report's language, or `"other"` when nothing recognisable is found.

    Script decides first: Greek letters mean `el`; Cyrillic means `bg`, or `ru` when a
    Russian-only letter appears. Latin text is scored by how many of its words are in each
    language's `LATIN_MARKERS`; the highest count wins, and a tie or a zero score is `other`.
    A heuristic, not a model: good enough to bucket the training Reports, not to trust on one
    short sentence.
    """
    letters = Counter(_script(ch) for ch in report if ch.isalpha())
    if not letters:
        return OTHER
    script, _ = letters.most_common(1)[0]
    if script == "GREEK":
        return "el"
    if script == "CYRILLIC":
        return "ru" if RUSSIAN_ONLY_LETTERS & set(report.lower()) else "bg"
    if script != "LATIN":
        return OTHER
    words = Counter(_WORD.findall(report.lower()))
    scores = {
        lang: sum(count for word, count in words.items() if word in markers)
        for lang, markers in LATIN_MARKERS.items()
    }
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best, runner_up = ranked[0], ranked[1]
    if best[1] == 0 or best[1] == runner_up[1]:
        return OTHER
    return best[0]


def _script(char: str) -> str:
    return unicodedata.name(char, "").split(" ")[0]
