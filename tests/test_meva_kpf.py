from pathlib import Path

import yaml

from adapters.meva_kpf import parse_meva_annotation


def test_parse_meva_triplet(tmp_path: Path):
    video = "2018-03-11.11-15-04.11-20-04.school.G300"
    activities = [
        {"meta": {"source": "test"}},
        {"act": {"id2": 7, "act2": {"person_enters_vehicle": 1.0}, "timespan": [{"tsr0": [10, 20]}], "actors": [{"id1": 4, "timespan": [{"tsr0": [10, 20]}]}]}},
    ]
    geom = [
        {"meta": {"source": "test"}},
        *[{"geom": {"id1": 4, "ts0": frame, "g0": f"1 2 {10 + frame} {20 + frame}"}} for frame in range(10, 21)],
    ]
    types = [{"meta": {"source": "test"}}, {"types": {"id1": 4, "cset3": {"Person": 1.0}}}]
    (tmp_path / f"{video}.activities.yml").write_text(yaml.safe_dump(activities), encoding="utf-8")
    (tmp_path / f"{video}.geom.yml").write_text(yaml.safe_dump(geom), encoding="utf-8")
    (tmp_path / f"{video}.types.yml").write_text(yaml.safe_dump(types), encoding="utf-8")

    parsed = parse_meva_annotation(tmp_path / f"{video}.activities.yml")
    assert len(parsed) == 1
    assert parsed[0].activity_type == "person_enters_vehicle"
    assert parsed[0].start_frame == 10
    assert parsed[0].actors[0].actor_type == "Person"
    assert len(parsed[0].actors[0].boxes) == 11
