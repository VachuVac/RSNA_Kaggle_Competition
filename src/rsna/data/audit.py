"""Data audit: the numbers `docs/experiments/000-data-audit.md` reports, computed from the tables.

Owns every statistic in the audit note (Study and Series counts, Labelled vs Report-only split,
Finding prevalence, Series per Study, plane × contrast, Report languages, Slices per Series,
bytes per Slice) and its Markdown rendering, so the note references this module instead of
pasting queries. Pure: takes the Study table, the Series table and the manifest as frames and
touches no filesystem; `scripts/audit_data.py` wires the I/O.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rsna.data.tables import FINDINGS
from rsna.preprocess.reports import detect_language

QUANTILE_KEYS = ("min", "p5", "median", "mean", "p95", "max")
SERIES_KEY = ["split", "StudyInstanceUID", "SeriesInstanceUID"]
PLANES = ("Sagittal", "Coronal", "Axial")


@dataclass(frozen=True)
class DataAudit:
    """Result of `audit_tables`. Distributions from the manifest cover the train split only."""

    studies: dict[str, int]
    finding_prevalence: pd.DataFrame  # index Finding; columns positives, prevalence (among Labelled)
    series_per_study: pd.DataFrame  # index Series count; columns split; values Studies
    plane_contrast: pd.DataFrame  # index Anatomical_Plane; columns Fluid_Sensitive; train Series
    fat_suppression_equals_fluid_sensitive: bool
    languages: pd.Series  # index language code; values train Studies, descending
    slices_per_series: dict[str, float]  # QUANTILE_KEYS over train Series
    slices_per_plane: pd.DataFrame  # index Anatomical_Plane; columns Series + QUANTILE_KEYS
    bytes_per_slice: dict[str, float]  # QUANTILE_KEYS over train Slices
    train_bytes: int

    def to_markdown(self) -> str:
        """The audit as Markdown sections, one table each, ready to paste into the note."""
        prevalence = self.finding_prevalence.assign(prevalence=lambda f: f["prevalence"].map("{:.1%}".format))
        contrast = self.plane_contrast.rename(columns={0: "Fluid_Sensitive = 0", 1: "Fluid_Sensitive = 1"})
        same_flags = (
            "`Fat_Suppression` equals `Fluid_Sensitive` on every train row: "
            f"{self.fat_suppression_equals_fluid_sensitive}"
        )
        slices = pd.DataFrame([self.slices_per_series], index=["train Series"])
        size = pd.DataFrame([self.bytes_per_slice], index=["train Slices"])
        total = f"train split total: {self.train_bytes:,} bytes ({self.train_bytes / 1e9:,.1f} GB)"
        sections = [
            ("Studies", _table(pd.Series(self.studies, name="count").to_frame(), "item")),
            ("Finding prevalence", _table(prevalence, "Finding")),
            ("Series per Study", _table(self.series_per_study, "Series")),
            ("Plane and contrast", _table(contrast, "Anatomical_Plane") + "\n\n" + same_flags),
            ("Report languages", _table(self.languages.rename("Studies").to_frame(), "language")),
            (
                "Slices per Series",
                _table(slices, "scope") + "\n\n" + _table(self.slices_per_plane, "Anatomical_Plane"),
            ),
            ("Bytes per Slice", _table(size, "scope") + "\n\n" + total),
        ]
        return "\n\n".join(f"### {title}\n\n{body}" for title, body in sections) + "\n"


def audit_tables(study_table: pd.DataFrame, series_table: pd.DataFrame, manifest: pd.DataFrame) -> DataAudit:
    """Compute every audit statistic from the three loaded frames.

    Inputs are what `load_study_table`, `load_series_table` and `read_manifest` return. A Study
    is Labelled when all twelve `FINDINGS` are non-null, Report-only when all are null; anything
    in between counts as partially labelled. Languages come from `detect_language`. Slice and
    byte distributions use the manifest's train split, since the test split on disk is a
    placeholder; quantiles are linear interpolation.
    """
    labels = study_table[list(FINDINGS)]
    labelled = labels.notna().all(axis=1)
    report_only = labels.isna().all(axis=1)
    train_series = series_table[series_table["split"] == "train"]
    test_series = series_table[series_table["split"] == "test"]
    studies = {
        "train Studies (train.csv)": int(study_table["StudyInstanceUID"].nunique()),
        "Labelled Studies": int(labelled.sum()),
        "Report-only Studies": int(report_only.sum()),
        "partially labelled Studies": int((~labelled & ~report_only).sum()),
        "train Studies (train_series.csv)": int(train_series["StudyInstanceUID"].nunique()),
        "train Series": len(train_series),
        "test Studies (test_series.csv)": int(test_series["StudyInstanceUID"].nunique()),
        "test Series": len(test_series),
    }

    positives = labels[labelled].sum().astype(int)
    prevalence = pd.DataFrame({"positives": positives, "prevalence": positives / max(int(labelled.sum()), 1)})

    per_study = series_table.groupby(["split", "StudyInstanceUID"]).size().rename("Series").reset_index()
    series_per_study = pd.crosstab(per_study["Series"], per_study["split"]).sort_index()
    series_per_study = series_per_study.reindex(columns=["train", "test"], fill_value=0)

    fluid = train_series["Fluid_Sensitive"].astype(int)
    plane_contrast = pd.crosstab(train_series["Anatomical_Plane"], fluid)
    plane_contrast = plane_contrast.reindex(index=list(PLANES), columns=[0, 1], fill_value=0)
    same_flags = bool((train_series["Fat_Suppression"].astype(int) == fluid).all())

    languages = study_table["Report"].map(detect_language).value_counts()

    train_slices = manifest[manifest["split"] == "train"]
    per_series = train_slices.groupby(SERIES_KEY).size().rename("Slices").reset_index()
    with_plane = per_series.merge(train_series[[*SERIES_KEY, "Anatomical_Plane"]], on=SERIES_KEY, how="left")
    by_plane = with_plane.groupby("Anatomical_Plane")["Slices"]
    slices_per_plane = pd.DataFrame({plane: _quantiles(group) for plane, group in by_plane}).T
    slices_per_plane = slices_per_plane.reindex(list(PLANES))
    slices_per_plane.insert(0, "Series", by_plane.size().reindex(list(PLANES)).fillna(0).astype(int))

    return DataAudit(
        studies=studies,
        finding_prevalence=prevalence,
        series_per_study=series_per_study,
        plane_contrast=plane_contrast,
        fat_suppression_equals_fluid_sensitive=same_flags,
        languages=languages,
        slices_per_series=_quantiles(per_series["Slices"]),
        slices_per_plane=slices_per_plane,
        bytes_per_slice=_quantiles(train_slices["size_bytes"]),
        train_bytes=int(train_slices["size_bytes"].sum()),
    )


def _quantiles(values: pd.Series) -> dict[str, float]:
    if values.empty:
        return dict.fromkeys(QUANTILE_KEYS, float("nan"))
    array = values.to_numpy(dtype=float)
    return {
        "min": float(array.min()),
        "p5": float(np.percentile(array, 5)),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def _table(frame: pd.DataFrame, index_name: str) -> str:
    """A GitHub Markdown table with the index as the first column; floats shown to 1 decimal."""
    header = [index_name, *map(str, frame.columns)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for index, row in frame.iterrows():
        lines.append("| " + " | ".join([str(index), *(_cell(v) for v in row)]) + " |")
    return "\n".join(lines)


def _cell(value: object) -> str:
    if isinstance(value, float | np.floating):
        return f"{int(value):,}" if float(value).is_integer() else f"{value:,.1f}"
    if isinstance(value, int | np.integer):
        return f"{int(value):,}"
    return str(value)
