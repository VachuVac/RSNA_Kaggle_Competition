"""Series header table: one header per Series, for the facts the Cache records do not keep.

Milestone 5 needs two facts only the Raw Data can give: whether a patient has more than one
Study (folds must then be grouped by patient), and which image axis of each Series runs along
patient left-right (the Study-level mirror). `read_headers` reads the first Slice (manifest order)
of every Series, header only, on a thread pool because the share is latency-bound, and returns
one row per Series with `PatientID`, `Laterality`, `BodyPartExamined`, `PatientPosition` and
`ImageOrientationPatient`; a Series whose header cannot be read keeps its row with the error.
`summarize` turns the table and the Series table into the report the decisions rest on.
Paths come only from the manifest (CLAUDE.md hard rule 2). `scripts/read_series_headers.py`
wires it up: Host Agent in the Prep Env against `Z:`, or the Training Container against the Raw
Data sample.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydicom import dcmread
from pydicom.errors import InvalidDicomError

from rsna.data.raw import SPLIT_DIRS, slice_path
from rsna.preprocess.manifest import SERIES_KEY

log = logging.getLogger(__name__)

HEADER_TABLE_FILE = "series_headers.parquet"
ID_COLUMNS = [*SERIES_KEY, "SOPInstanceUID"]
TEXT_TAGS = ("PatientID", "Laterality", "BodyPartExamined", "PatientPosition")
# ImageOrientationPatient: iop_0..2 is the row direction (along a row, as the column index grows),
# iop_3..5 the column direction, both as cosines against patient x (left), y, z.
IOP_COLUMNS = [f"iop_{i}" for i in range(6)]
HEADER_FIELDS = [*TEXT_TAGS, *IOP_COLUMNS, "error"]
HEADER_COLUMNS = [*ID_COLUMNS, *HEADER_FIELDS]
DEFAULT_THREADS = 32
AXES = ("rows", "columns", "normal")
ALIGNMENT_COLUMNS = ["plane", "axis", "series", "closest", "median", "p05", "min"]
MAX_LISTED = 20
# Recorded on the Series' row instead of raised: one unreadable Slice must not stop 24 k reads.
# OSError is included (unlike the transform's): a missing or unreachable file is an answer here.
READ_ERRORS = (OSError, InvalidDicomError, EOFError, ValueError, TypeError, AttributeError, KeyError)


def read_headers(raw: Path, manifest: pd.DataFrame, threads: int = DEFAULT_THREADS) -> pd.DataFrame:
    """Read the header of the first Slice of every Series in `manifest`; never reads pixel data.

    `manifest` needs `ID_COLUMNS` (the manifest, or the Raw Data sample's index); rows of splits
    other than train and test are ignored. Slice paths are built under `raw`. Returns one row per
    Series in manifest order with `HEADER_COLUMNS`: an absent or empty tag is `None`, a missing
    or malformed orientation is `NaN`, and `error` is `None` or `"<ExceptionType>: <message>"`
    for a Series whose Slice could not be read (its other fields are then empty). Logs progress.
    """
    slices = manifest.loc[manifest["split"].isin(SPLIT_DIRS), ID_COLUMNS]
    first = slices.drop_duplicates(SERIES_KEY, keep="first")
    paths = [slice_path(raw, *ids) for ids in first.itertuples(index=False)]
    records: list[dict] = [{}] * len(paths)
    with ThreadPoolExecutor(threads) as pool:
        futures = {pool.submit(_read_one, path): i for i, path in enumerate(paths)}
        for done, future in enumerate(as_completed(futures), start=1):
            records[futures[future]] = future.result()
            if done % 1000 == 0 or done == len(paths):
                log.info("read %d of %d Series headers", done, len(paths))
    table = pd.concat([first.reset_index(drop=True), pd.DataFrame(records, columns=HEADER_FIELDS)], axis=1)
    return table[HEADER_COLUMNS]


def write_table(table: pd.DataFrame, path: Path) -> None:
    """Write a `read_headers` table as parquet, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)


def read_table(path: Path) -> pd.DataFrame:
    """Read a table written by `write_table`."""
    return pd.read_parquet(path)


def _read_one(path: Path) -> dict:
    empty = {**dict.fromkeys(TEXT_TAGS), **dict.fromkeys(IOP_COLUMNS, np.nan), "error": None}
    try:
        ds = dcmread(path, stop_before_pixels=True, specific_tags=[*TEXT_TAGS, "ImageOrientationPatient"])
    except READ_ERRORS as error:
        return {**empty, "error": f"{type(error).__name__}: {error}"}
    record = {**empty, **{k: str(ds[k].value) for k in TEXT_TAGS if k in ds and not ds[k].is_empty}}
    iop = ds.get("ImageOrientationPatient")
    if iop is not None and len(iop) == 6:
        record.update(zip(IOP_COLUMNS, map(float, iop), strict=True))
    return record


@dataclass(frozen=True)
class HeaderReport:
    """What `summarize` measured on a Series header table.

    `studies_per_patient` maps each `PatientID` with more than one Study to its Study count.
    `laterality` counts Series per `Laterality` value, `(none)` for an absent one. `alignment`
    has `ALIGNMENT_COLUMNS`, one row per plane and axis (`rows`: the row direction, `columns`,
    `normal`: row x column) over the Series with an orientation: `closest` counts the Series
    whose axis is, of the three, the closest to patient left-right, and `median` / `p05` / `min`
    describe |cosine| between the axis and patient x (1 = along left-right).
    """

    series: int
    errors: pd.DataFrame
    patients: int
    studies_without_patient: int
    studies_with_several_patients: int
    studies_per_patient: dict[str, int]
    laterality: dict[str, int]
    studies_with_both_lateralities: int
    series_without_orientation: int
    alignment: pd.DataFrame

    def to_text(self) -> str:
        """Plain text with a Markdown alignment table, for pasting into a ticket or note."""
        lines = [f"Series: {self.series}, read errors: {len(self.errors)}"]
        for r in self.errors.head(MAX_LISTED).itertuples():
            lines.append(f"  {r.split}/{r.StudyInstanceUID}/{r.SeriesInstanceUID}: {r.error}")
        lines += _more(len(self.errors))
        lines.append(
            f"Patients (distinct PatientID): {self.patients}; "
            f"Studies without a PatientID: {self.studies_without_patient}; "
            f"Studies whose Series carry more than one PatientID: {self.studies_with_several_patients}"
        )
        counts = pd.Series(self.studies_per_patient, dtype="int64").value_counts().sort_index()
        breakdown = ", ".join(f"{n} patients with {k} Studies" for k, n in counts.items())
        lines.append(
            f"Patients with more than one Study: {len(self.studies_per_patient)}"
            + (f" ({breakdown})" if breakdown else "")
        )
        for patient, n in list(self.studies_per_patient.items())[:MAX_LISTED]:
            lines.append(f"  {patient}: {n} Studies")
        lines += _more(len(self.studies_per_patient))
        lines += [
            "Laterality (Series): " + ", ".join(f"{k} {n}" for k, n in self.laterality.items()),
            f"Studies with Series of both lateralities: {self.studies_with_both_lateralities}",
            f"Series without an orientation: {self.series_without_orientation}",
            "",
            "Alignment with patient left-right, |cosine| with patient x (1 = along left-right).",
            "rows: the row direction (iop_0..2, left to right across the image; a mirror flips columns);",
            "columns: the column direction (iop_3..5, top to bottom; a mirror flips rows);",
            "normal: row x column, across the Slices (a mirror reverses the Slice order).",
            "",
            "| plane | axis | Series | closest to left-right | median | p05 | min |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in self.alignment.itertuples():
            lines.append(
                f"| {r.plane} | {r.axis} | {r.series} | {r.closest} "
                f"| {r.median:.3f} | {r.p05:.3f} | {r.min:.3f} |"
            )
        return "\n".join(lines)


def summarize(headers: pd.DataFrame, series_table: pd.DataFrame) -> HeaderReport:
    """Patients, `Laterality` and per-plane axis alignment of a `read_headers` table.

    `series_table` is `rsna.data.tables.load_series_table`'s result (needs `split`, the two
    UIDs and `Anatomical_Plane`); a Series it does not list has plane `unknown`.
    """
    read = headers[headers["error"].isna()]
    with_patient = read.dropna(subset=["PatientID"])
    studies = with_patient.groupby("PatientID")["StudyInstanceUID"].nunique()
    patients_per_study = with_patient.groupby("StudyInstanceUID")["PatientID"].nunique()
    several = studies[studies > 1].sort_values(ascending=False, kind="stable")
    laterality = read["Laterality"].fillna("(none)").value_counts()
    sides = read.dropna(subset=["Laterality"]).groupby("StudyInstanceUID")["Laterality"].nunique()
    return HeaderReport(
        series=len(headers),
        errors=headers.loc[headers["error"].notna(), [*SERIES_KEY, "error"]],
        patients=len(studies),
        studies_without_patient=read["StudyInstanceUID"].nunique()
        - with_patient["StudyInstanceUID"].nunique(),
        studies_with_several_patients=int((patients_per_study > 1).sum()),
        studies_per_patient={str(k): int(v) for k, v in several.items()},
        laterality={str(k): int(v) for k, v in laterality.items()},
        studies_with_both_lateralities=int((sides > 1).sum()),
        series_without_orientation=int(read[IOP_COLUMNS].isna().any(axis=1).sum()),
        alignment=_alignment(read.dropna(subset=IOP_COLUMNS), series_table),
    )


def alignment_with_patient_x(headers: pd.DataFrame) -> np.ndarray:
    """|cosine| with patient x (left-right) of each Series' `AXES`, float `(Series, 3)`.

    `headers` holds `IOP_COLUMNS`; `rows` is the row direction, `columns` the column direction,
    `normal` their cross product. A Series without an orientation gives NaN.
    """
    rows_dir = headers[IOP_COLUMNS[:3]].to_numpy(np.float64)
    columns_dir = headers[IOP_COLUMNS[3:]].to_numpy(np.float64)
    normal = np.cross(rows_dir, columns_dir)
    return np.abs(np.stack([rows_dir[:, 0], columns_dir[:, 0], normal[:, 0]], axis=1))


def _alignment(oriented: pd.DataFrame, series_table: pd.DataFrame) -> pd.DataFrame:
    planes = oriented.merge(series_table[[*SERIES_KEY, "Anatomical_Plane"]], on=SERIES_KEY, how="left")
    along_x = alignment_with_patient_x(planes)
    closest = along_x.argmax(axis=1)
    out = []
    for plane, index in planes.groupby(
        planes["Anatomical_Plane"].fillna("unknown"), sort=True
    ).indices.items():
        for a, axis in enumerate(AXES):
            values = along_x[index, a]
            out.append(
                [plane, axis, len(index), int((closest[index] == a).sum()), float(np.median(values)),
                 float(np.quantile(values, 0.05)), float(values.min())]
            )  # fmt: skip
    return pd.DataFrame(out, columns=ALIGNMENT_COLUMNS)


def _more(n: int) -> list[str]:
    return [f"  ... {n - MAX_LISTED} more"] if n > MAX_LISTED else []
