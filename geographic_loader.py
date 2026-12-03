"""Load county boundaries, the county registry and per-county JSON records."""
from pathlib import Path
import json
import re
import geopandas as gpd


class GeographicDataLoader:
    COUNTIES = (
        'Mombasa', 'Kwale', 'Kilifi', 'Tana River', 'Lamu', 'Taita Taveta',
        'Garissa', 'Wajir', 'Mandera', 'Marsabit', 'Isiolo', 'Meru',
        'Tharaka Nithi', 'Embu', 'Kitui', 'Machakos', 'Makueni', 'Nyandarua',
        'Nyeri', 'Kirinyaga', "Murang'a", 'Kiambu', 'Turkana', 'West Pokot',
        'Samburu', 'Trans Nzoia', 'Uasin Gishu', 'Elgeyo Marakwet', 'Nandi',
        'Baringo', 'Laikipia', 'Nakuru', 'Narok', 'Kajiado', 'Kericho', 'Bomet',
        'Kakamega', 'Vihiga', 'Bungoma', 'Busia', 'Siaya', 'Kisumu', 'Homa Bay',
        'Migori', 'Kisii', 'Nyamira', 'Nairobi City',
    )

    def __init__(self, project_root, county_boundary_file=None,
                 county_registry_file=None, coordinate_directory=None):
        self.project_root = Path(project_root).expanduser().resolve()
        self.boundary_file = self._resolve(county_boundary_file, [
            'data/raw/kenya_counties.geojson', 'data/coordinates/kenya_counties.geojson',
            'data/kenya_counties.geojson'])
        self.registry_file = self._resolve(county_registry_file, [
            'data/raw/counties.json', 'data/counties.json', 'data/coordinates/counties.json'])
        directory = Path(coordinate_directory or 'data/coordinates').expanduser()
        self.coordinate_directory = directory if directory.is_absolute() else self.project_root / directory

    def _resolve(self, explicit, candidates):
        paths = [Path(explicit).expanduser()] if explicit else [Path(p) for p in candidates]
        for path in paths:
            path = path if path.is_absolute() else self.project_root / path
            if path.is_file():
                return path
        raise FileNotFoundError(f'County input not found: {explicit or candidates}')

    @staticmethod
    def _key(value):
        key = re.sub(r'[^a-z0-9]', '', str(value).casefold())
        if key.endswith('county'):
            key = key[:-6]
        return {'nairobi': 'nairobicity', 'wpokot': 'westpokot',
                'makweni': 'makueni', 'transzoia': 'transnzoia'}.get(key, key)

    @classmethod
    def _name(cls, value):
        lookup = {cls._key(name): name for name in cls.COUNTIES}
        key = cls._key(value)
        if key not in lookup:
            raise ValueError(f'Unrecognised county name: {value}')
        return lookup[key]

    def load_counties(self):
        frame = gpd.read_file(self.boundary_file)
        lookup = {str(c).casefold(): c for c in frame.columns}
        column = next((lookup[k] for k in ['county', 'county_name', 'county_nam',
            'name_1', 'adm1_en', 'shapename', 'name'] if k in lookup), None)
        if column is None or frame.crs is None:
            raise ValueError('County polygons need a name field and declared CRS')
        frame = frame.to_crs(4326).copy()
        frame['county'] = frame[column].map(self._name)
        if len(frame) != 47 or set(frame.county) != set(self.COUNTIES):
            raise ValueError('Expected exactly 47 recognised county polygons')
        if (frame.geometry.isna().any() or frame.geometry.is_empty.any()
                or not frame.geometry.is_valid.all()
                or not frame.geometry.geom_type.isin(['Polygon', 'MultiPolygon']).all()):
            raise ValueError('County geometries must be valid non-empty polygons')
        return frame[['county', 'geometry']].sort_values('county').reset_index(drop=True)

    def load_registry(self):
        with self.registry_file.open(encoding='utf-8') as stream:
            records = json.load(stream)
        if not isinstance(records, list) or len(records) != 47:
            raise ValueError('counties.json must contain 47 county records')
        records = [dict(record, county=self._name(record['name'])) for record in records]
        if {record['county'] for record in records} != set(self.COUNTIES):
            raise ValueError('County registry does not match the 47 county names')
        return records

    def load_coordinates(self):
        """Load named per-county files unchanged; no assumed JSON schema.

        These supporting files are not substituted for the national polygon
        geometry when constructing contiguity weights.
        """
        records = {}
        if not self.coordinate_directory.is_dir():
            return records
        lookup = {self._key(name): name for name in self.COUNTIES}
        for path in sorted(self.coordinate_directory.glob('*.json')):
            county = lookup.get(self._key(path.stem))
            if county is not None:
                if county in records:
                    raise ValueError(f'Duplicate coordinate files for {county}')
                with path.open(encoding='utf-8') as stream:
                    records[county] = json.load(stream)
        return records

    def load_all(self):
        return {'counties': self.load_counties(), 'registry': self.load_registry(),
                'coordinates': self.load_coordinates()}
