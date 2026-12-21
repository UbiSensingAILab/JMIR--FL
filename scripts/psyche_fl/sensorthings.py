"""SensorThings representation of the PSYCHE-D wearable information (OGC SensorThings API Part 1: Sensing, v1.1).

What this is: an in-process data layer that follows the SensorThings entity model (Thing, Sensor, ObservedProperty,
Datastream, Observation, FeatureOfInterest), stores the entities as tables, answers the queries the feature pipeline
needs, and can write any entity as SensorThings JSON. It is NOT a conformant SensorThings service (no HTTP interface).

What PSYCHE-D allows:
  * The release holds no original sensor measurements. Every wearable value is an AGGREGATED statistic (for example
    the mean minutes asleep on weekdays) or a DERIVED trend (score, coefficient and intercept of a linear regression)
    computed by the data set authors from Fitbit step and sleep records. Each Datastream states which of the two it is
    in properties.processingLevel.
  * There are no calendar dates, only the study month (1-12). phenomenonTime is therefore an interval on a RELATIVE
    time axis that starts at an arbitrary anchor; the true study month is kept in Observation.parameters.studyMonth.
  * The device model, the participant's location and the time the value was computed are not released: Locations are
    omitted, resultTime is null, and the FeatureOfInterest (the participant) has no geometry.
"""
from __future__ import annotations
import json
import re
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from config import STA_DIR
from data_loading import load_table, load_dictionary, column_groups

OM = "http://www.opengis.net/def/observationType/OGC-OM/2.0/"
SOURCE = "https://doi.org/10.5281/zenodo.5085146"
ANCHOR = datetime(2000, 1, 1, tzinfo=timezone.utc)      # arbitrary start of the relative time axis
MONTH_DAYS, WINDOW_DAYS = 30, 14                        # one study month = 30 days; summaries cover up to 14 days

UNITS = {
    "steps": {"name": "steps", "symbol": "{steps}", "definition": "http://unitsofmeasure.org/ucum.html#para-curly"},
    "min": {"name": "minute", "symbol": "min", "definition": "http://unitsofmeasure.org/ucum.html#iso1000"},
    "h": {"name": "hour of day", "symbol": "h", "definition": "http://unitsofmeasure.org/ucum.html#iso1000"},
    "d": {"name": "days", "symbol": "d", "definition": "http://unitsofmeasure.org/ucum.html#iso1000"},
    "count": {"name": "count", "symbol": "{count}", "definition": "http://unitsofmeasure.org/ucum.html#para-curly"},
    "ratio": {"name": "ratio", "symbol": "1", "definition": "http://unitsofmeasure.org/ucum.html#section-Derived-Unit-Atoms"},
    "pct": {"name": "percent", "symbol": "%", "definition": "http://unitsofmeasure.org/ucum.html#para-29"},
}


def _base_unit(name: str) -> str:
    n = name.lower()
    if "ratio" in n: return "ratio"
    if "efficiency" in n: return "pct"
    if "start_hour" in n: return "h"
    if "day_count" in n or "hypersomnia" in n or "hyposomnia" in n: return "d"
    if "nap_count" in n or "countdistinct" in n: return "count"
    if n.startswith("sleep"): return "min"
    if any(k in n for k in ("mvpa", "lpa", "light_activity", "not_moving")): return "min"
    return "steps"


def describe_property(name: str, row) -> dict:
    """Unit, processing level and description of one wearable column."""
    m = re.search(r"__(score|coeff|intercept)_?$", name)
    base = _base_unit(name)
    if m:
        part = m.group(1)
        unit = dict(UNITS["ratio"]) if part == "score" else dict(UNITS[base])
        if part == "coeff":
            unit = {"name": f"{UNITS[base]['name']} per day", "symbol": f"{UNITS[base]['symbol']}/d",
                    "definition": UNITS[base]["definition"]}
        level = "derived trend (linear regression over the summary window)"
        desc = f"Linear regression {part} of {re.sub(r'__(score|coeff|intercept)_?$', '', name)} (not described in the release)"
        source = "inferred from the column name"
    else:
        unit = dict(UNITS[base]); level = "aggregated statistic"
        desc = str(row.description); source = "inferred from the published description"
    return {"unit": unit, "level": level, "description": desc, "unitSource": source,
            "obsType": OM + ("OM_CountObservation" if (not m and base in ("d", "count")) else "OM_Measurement")}


def build(force: bool = False) -> None:
    """Create the SensorThings tables from the PSYCHE-D release."""
    if (STA_DIR / "Observations.parquet").exists() and not force:
        return
    df = load_table(); dic = load_dictionary().set_index("name"); wear = column_groups()["wearable"]
    pids = np.array(sorted(df.pid.unique()))
    things = pd.DataFrame({"id": np.arange(1, len(pids) + 1), "pid": pids})
    things["name"] = "Wearable of participant " + things.pid.astype(str)
    sensors = pd.DataFrame({
        "id": [1, 2],
        "name": ["Fitbit step counting", "Fitbit sleep tracking"],
        "description": ["Consumer wrist-worn Fitbit activity tracker, step records (device model not released)",
                        "Consumer wrist-worn Fitbit activity tracker, sleep records (device model not released)"],
        "encodingType": ["text/html", "text/html"], "metadata": [SOURCE, SOURCE]})
    props = []
    for j, name in enumerate(wear, start=1):
        info = describe_property(name, dic.loc[name])
        props.append({"id": j, "name": name, "definition": f"{SOURCE}#{name}", "description": info["description"],
                      "category": dic.loc[name].category, "processingLevel": info["level"],
                      "unit": json.dumps(info["unit"]), "unitSource": info["unitSource"], "observationType": info["obsType"],
                      "sensor_id": 1 if dic.loc[name].category == "Steps" else 2})
    props = pd.DataFrame(props)
    # Datastream id = (thing - 1) * n_properties + property : one Datastream per participant and observed property
    n_p = len(props)
    tid = things.set_index("pid").id
    long = df[["pid", "month"] + wear].melt(["pid", "month"], var_name="prop", value_name="result").dropna(subset=["result"])
    pid_of = props.set_index("name").id
    long["thing_id"] = long.pid.map(tid).astype(np.int32)
    long["prop_id"] = long.prop.map(pid_of).astype(np.int16)
    obs = pd.DataFrame({"datastream_id": ((long.thing_id.to_numpy() - 1).astype(np.int64) * n_p + long.prop_id.to_numpy()),
                        "study_month": long.month.to_numpy().astype(np.int8),
                        "result": long.result.to_numpy().astype(np.float64),
                        "feature_of_interest_id": long.thing_id.to_numpy()})
    obs = obs.sort_values(["datastream_id", "study_month"]).reset_index(drop=True)
    obs.insert(0, "id", np.arange(1, len(obs) + 1))
    things.to_parquet(STA_DIR / "Things.parquet"); sensors.to_parquet(STA_DIR / "Sensors.parquet")
    props.to_parquet(STA_DIR / "ObservedProperties.parquet"); obs.to_parquet(STA_DIR / "Observations.parquet")
    things.rename(columns={"name": "thing_name"}).assign(
        name="Participant " + things.pid.astype(str)).drop(columns="thing_name").to_parquet(STA_DIR / "FeaturesOfInterest.parquet")


def phenomenon_time(month: int) -> str:
    end = ANCHOR + timedelta(days=MONTH_DAYS * int(month)); start = end - timedelta(days=WINDOW_DAYS)
    return f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}"


class Store:
    """Query interface over the SensorThings tables (the only way the wearable pipeline reads wearable values)."""

    def __init__(self):
        build()
        self.things = pd.read_parquet(STA_DIR / "Things.parquet")
        self.sensors = pd.read_parquet(STA_DIR / "Sensors.parquet")
        self.props = pd.read_parquet(STA_DIR / "ObservedProperties.parquet")
        self.fois = pd.read_parquet(STA_DIR / "FeaturesOfInterest.parquet")
        self._obs = None
        self.n_p = len(self.props)

    @property
    def obs(self) -> pd.DataFrame:
        if self._obs is None:
            self._obs = pd.read_parquet(STA_DIR / "Observations.parquet")
        return self._obs

    # ---- counts -------------------------------------------------------------------------------------------------
    def counts(self) -> dict:
        ds = self.obs.datastream_id.nunique()
        return {"Things": len(self.things), "Sensors": len(self.sensors), "ObservedProperties": len(self.props),
                "Datastreams (with at least one Observation)": int(ds), "Observations": len(self.obs),
                "FeaturesOfInterest": len(self.fois)}

    # ---- queries ------------------------------------------------------------------------------------------------
    def observations(self, properties=None, month_ge: int = 1, month_le: int = 12) -> pd.DataFrame:
        """Observations of the named ObservedProperties with studyMonth in [month_ge, month_le].
        Equivalent request: /Observations?$filter=Datastream/ObservedProperty/name in (...) and
        phenomenonTime ge <start> and phenomenonTime le <end>&$expand=Datastream/Thing."""
        o = self.obs
        o = o[(o.study_month >= month_ge) & (o.study_month <= month_le)]
        prop_id = ((o.datastream_id - 1) % self.n_p + 1).astype(np.int16)
        thing_id = ((o.datastream_id - 1) // self.n_p + 1).astype(np.int32)
        out = pd.DataFrame({"thing_id": thing_id.to_numpy(), "prop_id": prop_id.to_numpy(),
                            "study_month": o.study_month.to_numpy(), "result": o.result.to_numpy()})
        if properties is not None:
            ids = self.props[self.props.name.isin(properties)].id.to_numpy()
            out = out[out.prop_id.isin(ids)]
        return out

    def wide(self, properties=None, month_ge: int = 1, month_le: int = 12) -> pd.DataFrame:
        """Observations as a table: one row per participant and study month, one column per ObservedProperty."""
        o = self.observations(properties, month_ge, month_le)
        w = o.pivot(index=["thing_id", "study_month"], columns="prop_id", values="result")
        w.columns = self.props.set_index("id").name.reindex(w.columns).to_numpy()
        w = w.reset_index()
        w.insert(0, "pid", w.thing_id.map(self.things.set_index("id").pid))
        return w.drop(columns="thing_id").rename(columns={"study_month": "month"})

    # ---- SensorThings JSON --------------------------------------------------------------------------------------
    def datastream_json(self, thing_id: int, prop_id: int) -> dict:
        p = self.props.set_index("id").loc[prop_id]; ds = (thing_id - 1) * self.n_p + prop_id
        return {"@iot.id": int(ds), "name": f"{p['name']} of participant {self.things.set_index('id').pid[thing_id]}",
                "description": p["description"], "observationType": p["observationType"],
                "unitOfMeasurement": json.loads(p["unit"]),
                "properties": {"processingLevel": p["processingLevel"], "unitSource": p["unitSource"],
                               "temporalResolution": "one value per study month, summarising up to 14 days before the monthly survey",
                               "timeAxis": "relative; anchor 2000-01-01 is arbitrary, see Observation.parameters.studyMonth"},
                "Thing": {"@iot.id": int(thing_id)}, "Sensor": {"@iot.id": int(p["sensor_id"])},
                "ObservedProperty": {"@iot.id": int(prop_id)}}

    def thing_json(self, thing_id: int, max_datastreams: int = 3) -> dict:
        """One Thing with its first Datastreams and their Observations, as nested SensorThings JSON."""
        t = self.things.set_index("id").loc[thing_id]
        o = self.obs; lo = (thing_id - 1) * self.n_p
        mine = o[(o.datastream_id > lo) & (o.datastream_id <= lo + self.n_p)]
        streams = []
        for ds in sorted(mine.datastream_id.unique())[:max_datastreams]:
            d = self.datastream_json(thing_id, int(ds - lo))
            d["Observations"] = [{"@iot.id": int(r.id), "phenomenonTime": phenomenon_time(r.study_month), "resultTime": None,
                                  "result": float(r.result), "parameters": {"studyMonth": int(r.study_month)},
                                  "FeatureOfInterest": {"@iot.id": int(r.feature_of_interest_id)}}
                                 for r in mine[mine.datastream_id == ds].itertuples()]
            streams.append(d)
        return {"@iot.id": int(thing_id), "name": t["name"],
                "description": "Consumer Fitbit device worn by one study participant (pseudonymous)",
                "properties": {"pseudonymousId": str(t["pid"]), "source": SOURCE}, "Datastreams": streams}

    def catalogue_json(self) -> dict:
        """Sensors and ObservedProperties (no participant-level content)."""
        return {"Sensors": [{"@iot.id": int(r.id), "name": r.name, "description": r.description,
                             "encodingType": r.encodingType, "metadata": r.metadata} for r in self.sensors.itertuples()],
                "ObservedProperties": [{"@iot.id": int(r.id), "name": r.name, "definition": r.definition,
                                        "description": r.description,
                                        "properties": {"category": r.category, "processingLevel": r.processingLevel,
                                                       "unitOfMeasurement": json.loads(r.unit)}}
                                       for r in self.props.itertuples()]}


def verify_round_trip(store: Store) -> dict:
    """Every wearable value read back through the SensorThings layer equals the value in the release."""
    df = load_table(); wear = column_groups()["wearable"]
    w = store.wide().set_index(["pid", "month"]).reindex(columns=wear)
    ref = df.set_index(["pid", "month"])[wear]
    w = w.reindex(ref.index)
    same = np.isclose(w.to_numpy(float), ref.to_numpy(float), equal_nan=True)
    assert same.all(), "SensorThings layer does not reproduce the release"
    return {"values_compared": int(same.size), "non_missing": int(ref.notna().to_numpy().sum()), "all_equal": True}
