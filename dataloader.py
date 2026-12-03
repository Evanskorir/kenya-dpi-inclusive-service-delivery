"""Read the DPI study inputs without recoding, merging, analysis or exports."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import pyreadstat


@dataclass(frozen=True)
class SurveyData:
    """A survey table with its original codes and available source metadata."""

    name: str
    source: str
    unit_of_analysis: str
    path: Path
    frame: pd.DataFrame
    variable_labels: dict[str, str]
    value_labels: dict[str, dict[Any, str]]
    missing_ranges: dict[str, list[dict[str, Any]]]
    missing_user_values: dict[str, list[Any]]

    @property
    def shape(self) -> tuple[int, int]:
        return self.frame.shape


class DataLoader:
    """Load separate surveys and supporting inputs from the project directory.

    Supply paths={source_name: path} for files with different names/locations.
    Relative paths are resolved against project_root. Only absent optional
    inputs are skipped; unreadable or incorrectly configured files raise errors.
    """

    FILES = {
        "afrobarometer_2024": (
            "afrobarometer_2024", "individual",
            "data/raw/afrobarometer_2024/afrobarometer_kenya_r10_2024.sav",
            "data/raw/afrobarometer_2024/KEN_R10.Data_28June24.wtd_.final_.release_updated.13Feb25.sav",
        ),
        "finaccess_2024": (
            "finaccess_2024", "individual respondent",
            "data/raw/finaccess_2024/2024_Finaccess_Publicdata.dta",
        ),
        "finaccess_2021": (
            "finaccess_2021", "individual respondent",
            "data/raw/finaccess_2021/finaccess_2021_weighted.sav",
        ),
        "khs_household_2023_24": (
            "khs_2023_24", "household",
            "data/raw/khs_2023_24/Household_Information_Data.dta",
        ),
        "khs_individual_2023_24": (
            "khs_2023_24", "individual",
            "data/raw/khs_2023_24/Individual_Data.dta",
        ),
        "findex_2024": (
            "global_findex_2025_fieldwork_2024", "individual",
            "data/raw/findex_2024/Findex_Microdata_2025_updateKenya.dta",
            "data/raw/findex_2025/Findex_Microdata_2025_updateKenya.dta",
            "data/raw/Findex_Microdata_2025_updateKenya.dta",
            "data/raw/findex_2024/Findex_Microdata_2025_Kenya.dta",
            "data/raw/findex_2024/Findex_Microdata_2025_Kenya.csv",
            "data/raw/findex_2025/Findex_Microdata_2025_Kenya.dta",
            "data/raw/findex_2025/Findex_Microdata_2025_Kenya.csv",
        ),
    }
    OPTIONAL = {"finaccess_2021", "findex_2024"}
    SUPPORTING_FILES = {
        "county_boundaries": (
            "data/raw/kenya_counties.geojson",
            "data/coordinates/kenya_counties.geojson",
            "data/kenya_counties.geojson",
            "data/raw/counties.json",
        ),
        "county_population_2019": (
            "data/raw/county_pop.xlsx",
            "data/raw/knbs_2019/county_pop.xlsx",
            "data/raw/knbs_2019/county_population_2019.csv",
        ),
        "ca_report_2021": (
            "data/raw/Voice and Data Access Gap Report 2021.pdf",
            "data/raw/Voice and Data Access Gap Report 2021(1).pdf",
            "data/raw/ca_2021/Voice and Data Access Gap Report 2021.pdf",
        ),
    }

    def __init__(self, project_root: str | Path | None = None,
                 paths: Mapping[str, str | Path] | None = None) -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parent).expanduser().resolve()
        self.paths = dict(paths or {})
        unknown = set(self.paths) - set(self.FILES) - set(self.SUPPORTING_FILES)
        if unknown:
            raise KeyError(f"Unknown input names: {sorted(unknown)}")
        self.surveys: dict[str, SurveyData] = {}
        self.missing: dict[str, tuple[str, ...]] = {}

    def _find(self, name: str, candidates: tuple[str, ...]) -> Path | None:
        if name in self.paths:
            path = Path(self.paths[name]).expanduser()
            path = path if path.is_absolute() else self.project_root / path
            if not path.is_file():
                raise FileNotFoundError(f"Configured {name} file not found: {path}")
            self.missing.pop(name, None)
            return path.resolve()
        # Use the project layout first; flat upload folders are supported too.
        locations = [self.project_root / p for p in candidates]
        locations += [folder / Path(p).name for p in candidates
                      for folder in (self.project_root / "upload", self.project_root)]
        for path in locations:
            if path.is_file():
                self.missing.pop(name, None)
                return path.resolve()
        self.missing[name] = candidates
        return None

    @staticmethod
    def _read(path: Path) -> tuple[pd.DataFrame, Any]:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path, low_memory=False), None
        readers = {".dta": pyreadstat.read_dta, ".sav": pyreadstat.read_sav}
        if path.suffix.lower() not in readers:
            raise ValueError(f"Unsupported survey format: {path.suffix}")
        return readers[path.suffix.lower()](
            path, apply_value_formats=False, formats_as_category=False, user_missing=True
        )

    def load_file(self, name: str) -> SurveyData:
        source, unit, *candidates = self.FILES[name]
        path = self._find(name, tuple(candidates))
        if path is None:
            raise FileNotFoundError(f"Missing {name}. Expected: {candidates}")
        frame, metadata = self._read(path)
        survey = SurveyData(
            name=name, source=source, unit_of_analysis=unit, path=path, frame=frame,
            variable_labels=dict(getattr(metadata, "column_names_to_labels", None) or {}),
            value_labels=dict(getattr(metadata, "variable_value_labels", None) or {}),
            missing_ranges=dict(getattr(metadata, "missing_ranges", None) or {}),
            missing_user_values=dict(getattr(metadata, "missing_user_values", None) or {}),
        )
        self.surveys[name] = survey
        return survey

    def load_all(self, allow_missing: bool = False) -> dict[str, SurveyData]:
        self.surveys = {}
        for name, (_, _, *candidates) in self.FILES.items():
            if self._find(name, tuple(candidates)) is None:
                if name not in self.OPTIONAL and not allow_missing:
                    raise FileNotFoundError(f"Missing {name}. Expected: {candidates}")
                continue
            self.load_file(name)
        return dict(self.surveys)

    def load_county_boundaries(self):
        path = self._find("county_boundaries", self.SUPPORTING_FILES["county_boundaries"])
        if path is None:
            return None
        import geopandas as gpd
        return gpd.read_file(path)

    def load_county_population(self) -> pd.DataFrame | None:
        path = self._find("county_population_2019", self.SUPPORTING_FILES["county_population_2019"])
        if path is None:
            return None
        if path.suffix.lower() == ".xlsx":
            return pd.read_excel(path, engine="openpyxl")
        return pd.read_csv(path)

    def load_ca_report(self) -> bytes | None:
        """Load the original PDF bytes; extracting analytical tables is a later step."""
        path = self._find("ca_report_2021", self.SUPPORTING_FILES["ca_report_2021"])
        return path.read_bytes() if path else None
