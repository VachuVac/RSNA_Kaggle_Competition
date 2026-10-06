"""Reports: the free text in `train.csv` and what is derived from it at training time.

Owns Report language detection (a stopword-and-script heuristic, enough for the audit and for
routing a Report to a language-specific label rule), the yardstick for Derived Labels and, later,
the Derived Labels for Report-only Studies. The yardstick is the dev/locked split of the Labelled
Studies (rebuilt from the Study table and a seed, never stored, like the CV folds), the agreement
of Derived Labels with the annotations, and the append-only ledger of locked-split scores under
`<cache>/derived-labels/`, which allows one score per Derived Label version so the locked split
stays an honest check. Training-time only: a Report never reaches inference (CLAUDE.md hard rule 8).
"""

import json
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rsna.data.tables import FINDINGS, labelled_studies
from rsna.data.targets import WEIGHT_COLUMNS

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


DEV = "dev"
LOCKED = "locked"
MIN_POSITIVES_PER_SIDE = 4
DERIVED_LABELS_DIR = "derived-labels"
LEDGER_FILE = "locked-ledger.jsonl"
AGREEMENT_COLUMNS = (
    "studies", "tp", "fp", "fn", "tn", "sensitivity", "specificity", "kappa",
    "excluded", "excluded positives",
)  # fmt: skip
_SPLIT_ATTEMPTS = 1000


def split_labelled(study_table: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Deterministic 50/50 split of the Labelled Studies into the dev and the locked split.

    `study_table` is what `rsna.data.tables.load_study_table` returns; Report-only Studies are
    left out. Each Report language (`detect_language`) is halved between the sides; the odd
    Study of each language goes to either side so the side sizes differ by at most one. Among
    such splits, one is searched (seeded random start, then same-language swaps that reduce the
    shortfall, restarted when stuck) with at least `MIN_POSITIVES_PER_SIDE` annotated positives
    per Finding on each side. The same Studies, annotations and `seed` give the same split whatever
    the row order. Not stored: rebuild it, so no Study list is ever committed.

    Returns:
        One row per Labelled Study, sorted by `StudyInstanceUID`: `StudyInstanceUID`,
        `language`, `split` (`DEV` or `LOCKED`).

    Raises:
        ValueError: a Finding has fewer than `2 * MIN_POSITIVES_PER_SIDE` positives (named in the
            message), or no split meeting the floor was found.
    """
    labelled = study_table[study_table["StudyInstanceUID"].isin(labelled_studies(study_table))]
    labelled = labelled.sort_values("StudyInstanceUID", kind="stable").reset_index(drop=True)
    positives = labelled[list(FINDINGS)].to_numpy() == 1.0  # (Studies, Findings)
    too_rare = [
        f for f, n in zip(FINDINGS, positives.sum(axis=0), strict=True) if n < 2 * MIN_POSITIVES_PER_SIDE
    ]
    if too_rare:
        raise ValueError(
            f"fewer than {2 * MIN_POSITIVES_PER_SIDE} positives, so no split meets the floor: {too_rare}"
        )
    languages = labelled["Report"].map(detect_language).to_numpy()

    rng = np.random.default_rng(seed)
    for _ in range(_SPLIT_ATTEMPTS):
        in_dev = _repair(_stratified_start(languages, rng), positives, languages)
        if in_dev is not None:
            return pd.DataFrame(
                {
                    "StudyInstanceUID": labelled["StudyInstanceUID"].to_numpy(),
                    "language": languages,
                    "split": np.where(in_dev, DEV, LOCKED),
                }
            )
    raise ValueError(
        f"no split with {MIN_POSITIVES_PER_SIDE} positives per Finding per side in {_SPLIT_ATTEMPTS} attempts"
    )


def _stratified_start(languages: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    in_dev = np.zeros(len(languages), dtype=bool)
    leftovers = []
    for language in sorted(set(languages)):
        members = rng.permutation(np.flatnonzero(languages == language))
        half = len(members) // 2
        in_dev[members[:half]] = True
        leftovers.extend(members[2 * half :])
    in_dev[rng.permutation(np.array(leftovers, dtype=int))[::2]] = True
    return in_dev


def _repair(in_dev: np.ndarray, positives: np.ndarray, languages: np.ndarray) -> np.ndarray | None:
    """Swap same-language Studies across sides while that lowers the shortfall; None when stuck."""
    total = positives.sum(axis=0)

    def shortfall(dev_positives: np.ndarray) -> np.ndarray:
        return (
            np.maximum(0, MIN_POSITIVES_PER_SIDE - dev_positives)
            + np.maximum(0, MIN_POSITIVES_PER_SIDE - (total - dev_positives))
        ).sum(-1)

    while True:
        dev_positives = positives[in_dev].sum(axis=0)
        current = shortfall(dev_positives)
        if current == 0:
            return in_dev
        dev, locked = np.flatnonzero(in_dev), np.flatnonzero(~in_dev)
        # (dev, locked, Findings): dev positives after swapping dev Study i with locked Study j.
        swapped = dev_positives - positives[dev][:, None, :] + positives[locked][None, :, :]
        cost = np.where(
            languages[dev][:, None] == languages[locked][None, :], shortfall(swapped), np.iinfo(int).max
        )
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        if cost[i, j] >= current:
            return None
        in_dev[dev[i]], in_dev[locked[j]] = False, True


@dataclass(frozen=True)
class Agreement:
    """Agreement of Derived Labels with the annotations over one set of Labelled Studies.

    `findings` has one row per Finding (index in `FINDINGS` order) and the `AGREEMENT_COLUMNS`:
    `studies` with weight 1, confusion counts `tp` / `fp` / `fn` / `tn` (annotation is the
    reference), `sensitivity`, `specificity`, Cohen's `kappa` (NaN when undefined: no Study, or
    both raters give one class only), `excluded`, the share of the Studies with weight 0, and
    `excluded positives`, that share among the annotated positives (NaN when there are none).
    """

    findings: pd.DataFrame

    @property
    def macro_kappa(self) -> float:
        """Mean κ over the Findings where it is defined; NaN when it is defined for none."""
        return self.macro_kappa_over(FINDINGS)

    def macro_kappa_over(self, findings: Iterable[str]) -> float:
        """Mean κ over `findings` (e.g. those with weight 1 in a version) where it is defined."""
        kappa = self.findings.loc[list(findings), "kappa"].dropna()
        return float(kappa.mean()) if len(kappa) else float("nan")


def agreement(derived: pd.DataFrame, study_table: pd.DataFrame, studies: Iterable[str]) -> Agreement:
    """Compare Derived Labels with the annotations of `studies` (e.g. one side of `split_labelled`).

    `derived` holds `StudyInstanceUID`, a 0/1 value column per Finding and a weight column per
    Finding (`WEIGHT_COLUMNS`), as the status mapping produces them before the annotations are
    put back for the Labelled Studies. A Finding is compared over the Studies whose weight for it
    is 1; those with weight 0 count as `excluded`. `study_table` supplies the annotations.

    Raises:
        ValueError: a Study in `studies` is repeated, is not Labelled or has no row in `derived`;
            a weight is not 0 or 1; or a compared Derived Label is not 0 or 1.
    """
    studies, annotated, mapped = _compared(derived, study_table, studies)
    rows = {}
    for finding, weight in zip(FINDINGS, WEIGHT_COLUMNS, strict=True):
        weights = mapped[weight].to_numpy()
        if not np.isin(weights, (0.0, 1.0)).all():
            raise ValueError(f"Derived Label weights for {finding} must be 0 or 1")
        compared = weights == 1.0
        positive = annotated[finding].to_numpy() == 1.0
        values = mapped[finding].to_numpy()[compared]
        if not np.isin(values, (0.0, 1.0)).all():
            raise ValueError(f"Derived Labels for {finding} must be 0 or 1 where the weight is 1")
        rows[finding] = _agreement_row(positive[compared], values == 1.0) | {
            "excluded": 1 - compared.mean() if studies else np.nan,
            "excluded positives": 1 - compared[positive].mean() if positive.any() else np.nan,
        }
    return Agreement(pd.DataFrame.from_dict(rows, orient="index")[list(AGREEMENT_COLUMNS)])


def disagreements(derived: pd.DataFrame, study_table: pd.DataFrame, studies: Iterable[str]) -> pd.DataFrame:
    """Each (Study, Finding) of `studies` where the Derived Label is not the annotation.

    Inputs as for `agreement`. A Finding with weight 0 for a Study is listed too (it is excluded
    from the comparison), with `derived` NaN. Columns `StudyInstanceUID`, `Finding`, `annotation`,
    `derived`; rows by Finding in `FINDINGS` order, then in the order of `studies`.

    Raises:
        ValueError: a Study in `studies` is repeated, is not Labelled or has no row in `derived`.
    """
    studies, annotated, mapped = _compared(derived, study_table, studies)
    rows = []
    for finding, weight in zip(FINDINGS, WEIGHT_COLUMNS, strict=True):
        value = mapped[finding].where(mapped[weight] == 1.0)
        differs = value.isna() | (value != annotated[finding])
        truth = annotated[finding]
        rows += [(study, finding, truth[study], value[study]) for study in value.index[differs]]
    return pd.DataFrame(rows, columns=["StudyInstanceUID", "Finding", "annotation", "derived"])


def markdown_table(frame: pd.DataFrame) -> str:
    """`frame` as a Markdown table for an agreement report: the index first, floats to 3 places."""

    def cell(value: object) -> str:
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    header = [str(frame.index.name or ""), *map(str, frame.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    # itertuples keeps each column's dtype; to_numpy() would turn counts into floats beside κ.
    rows = frame.itertuples(index=True, name=None)
    lines += ["| " + " | ".join([str(i), *map(cell, row)]) + " |" for i, *row in rows]
    return "\n".join(lines)


def _compared(
    derived: pd.DataFrame, study_table: pd.DataFrame, studies: Iterable[str]
) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """`studies` as a list, and their annotation and Derived Label rows in that order."""
    studies = list(studies)
    repeated = sorted({study for study, n in Counter(studies).items() if n > 1})
    if repeated:
        raise ValueError(f"{len(repeated)} Studies are listed more than once: {repeated[:5]}")
    not_labelled = sorted(set(studies) - labelled_studies(study_table))
    if not_labelled:
        raise ValueError(f"{len(not_labelled)} Studies are not Labelled: {not_labelled[:5]}")
    missing = sorted(set(studies) - set(derived["StudyInstanceUID"]))
    if missing:
        raise ValueError(f"{len(missing)} Studies have no Derived Label row: {missing[:5]}")
    annotated = study_table.set_index("StudyInstanceUID").loc[studies]
    return studies, annotated, derived.set_index("StudyInstanceUID").loc[studies]


def _agreement_row(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    tp, fp = int((truth & predicted).sum()), int((~truth & predicted).sum())
    fn, tn = int((truth & ~predicted).sum()), int((~truth & ~predicted).sum())
    n = tp + fp + fn + tn
    observed = (tp + tn) / n if n else np.nan
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2 if n else np.nan
    kappa = (observed - expected) / (1 - expected) if n and expected < 1 else np.nan
    return {
        "studies": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "kappa": kappa,
    }


def ledger_path(cache: Path) -> Path:
    """The locked-split ledger: `<cache>/derived-labels/locked-ledger.jsonl`."""
    return cache / DERIVED_LABELS_DIR / LEDGER_FILE


def read_ledger(cache: Path) -> list[dict]:
    """Every locked-split score recorded under `cache`, oldest first; `[]` when there is none.

    Each entry has `version`, `date`, `commit`, `seed`, `macro_kappa` and `kappa` (Finding → κ,
    `None` where undefined).
    """
    path = ledger_path(cache)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def score_locked(
    derived: pd.DataFrame,
    study_table: pd.DataFrame,
    version: str,
    cache: Path,
    *,
    commit: str,
    date: str,
    seed: int = 0,
) -> Agreement:
    """Score Derived Label version `version` on the locked split once, and record it in the ledger.

    The locked split is rebuilt with `split_labelled(study_table, seed)`; `derived` is as for
    `agreement`. The ledger is checked before anything is computed, so a refused call reveals no
    score. On success one line (version, `date`, `commit`, `seed`, macro κ, per-Finding κ) is
    appended to `ledger_path(cache)`, which is created if needed. No Study id is written.

    Raises:
        FileExistsError: `version` already has a locked score in the ledger.
        ValueError: as for `split_labelled` and `agreement`.
    """
    if any(entry["version"] == version for entry in read_ledger(cache)):
        raise FileExistsError(
            f"Derived Label version {version!r} already has a locked-split score in {ledger_path(cache)}"
        )
    split = split_labelled(study_table, seed)
    result = agreement(derived, study_table, split.loc[split["split"] == LOCKED, "StudyInstanceUID"])
    kappa = {finding: _json_number(k) for finding, k in result.findings["kappa"].items()}
    entry = {
        "version": version,
        "date": date,
        "commit": commit,
        "seed": seed,
        "macro_kappa": _json_number(result.macro_kappa),
        "kappa": kappa,
    }
    path = ledger_path(cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as ledger:
        ledger.write(json.dumps(entry, ensure_ascii=False) + "\n")
        ledger.flush()
        os.fsync(ledger.fileno())
    return result


def _json_number(value: float) -> float | None:
    return None if np.isnan(value) else float(value)
