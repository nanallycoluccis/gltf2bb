from __future__ import annotations

import base64
import json
import random
import struct
import tempfile
import unittest
from pathlib import Path

from src.config import ComplexSplitConfig
from src.convert import (
    accumulator_from_auto_spatial_part,
    apply_generic_complex_split,
    cap_auto_spatial_parts,
    classify_generic_material,
    connected_face_components,
    convert_model,
    split_auto_spatial_parts,
)
from src.conversion.types import AutoSpatialPart, SplitFace


def face(points: list[list[float]], source: str) -> SplitFace:
    return SplitFace(0, "hair", points, [(source, i) for i in range(3)], "hair")


class GenerationGeometryTest(unittest.TestCase):
    def test_connectivity_joins_export_seams_and_keeps_point_contacts_separate(self) -> None:
        faces = [
            face([[0, 0, 0], [1, 0, 0], [1, 1, 0]], "primitive_0"),
            face([[1, 0, 0], [2, 1, 0], [1, 1, 0]], "primitive_1"),
            face([[2, 1, 0], [3, 1, 0], [3, 2, 0]], "touching_accessory"),
            face([[10, 0, 0], [11, 0, 0], [11, 1, 0]], "separate_strand"),
        ]
        self.assertEqual(connected_face_components(faces), [[0, 1], [2], [3]])

    def test_hybrid_keeps_a_hair_strip_across_primitive_seams(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "seam.gltf"
            binary = bytearray()
            views, accessors, primitives = [], [], []

            def accessor(rows: list[tuple], fmt: str, component: int, kind: str) -> int:
                start = len(binary)
                for row in rows:
                    binary.extend(struct.pack("<" + fmt, *row))
                views.append({"buffer": 0, "byteOffset": start, "byteLength": len(binary) - start})
                accessors.append({"bufferView": len(views) - 1, "componentType": component,
                                  "count": len(rows), "type": kind})
                return len(accessors) - 1

            for x in (0, 1):
                primitives.append({
                    "attributes": {
                        "POSITION": accessor([(x, 0, 0), (x + 1, 0, 0), (x + 1, 1, 0), (x, 1, 0)], "fff", 5126, "VEC3"),
                        "JOINTS_0": accessor([(0, 0, 0, 0)] * 4, "HHHH", 5123, "VEC4"),
                        "WEIGHTS_0": accessor([(1, 0, 0, 0)] * 4, "ffff", 5126, "VEC4"),
                    },
                    "indices": accessor([(i,) for i in (0, 1, 2, 0, 2, 3)], "I", 5125, "SCALAR"),
                    "material": 0,
                })
            path.write_text(json.dumps({
                "asset": {"version": "2.0"},
                "nodes": [{"name": "hair_chain"}, {"mesh": 0, "skin": 0}],
                "skins": [{"joints": [0]}], "meshes": [{"primitives": primitives}],
                "materials": [{"name": "hair"}], "accessors": accessors, "bufferViews": views,
                "buffers": [{"byteLength": len(binary), "uri": "data:application/octet-stream;base64," + base64.b64encode(binary).decode()}],
            }))
            output = Path(temp) / "seam.bbmodel"
            result = convert_model(path, output, mode="hybrid", target_height=1)
            data = json.loads(output.read_text())

        self.assertEqual(len(result.cubes), 1)
        self.assertEqual(result.cubes[0].faces, 4)
        self.assertEqual(result.cubes[0].from_xyz, [-1, 0, 0])
        self.assertEqual(result.cubes[0].to_xyz, [1, 1, 0])
        self.assertEqual(data["elements"][0]["type"], "cube")
        self.assertEqual(data["outliner"][0]["children"], [data["elements"][0]["uuid"]])

    def test_geometric_seams_preserve_material_boundaries(self) -> None:
        first = face([[0, 0, 0], [1, 0, 0], [1, 1, 0]], "strand")
        second = face([[1, 0, 0], [2, 1, 0], [1, 1, 0]], "ribbon")
        second.material_name = "ribbon"
        self.assertEqual(connected_face_components([first, second]), [[0], [1]])
        self.assertEqual(classify_generic_material([first, second]), "hair")
        self.assertEqual(classify_generic_material([second, first]), "head_accessory")

    def test_spatial_split_covers_triangle_crossing_an_empty_centroid_bucket(self) -> None:
        triangle = face([[0, 0, 0], [8, 8, 0], [8, 8.2, 0]], "diagonal")
        parts = split_auto_spatial_parts([AutoSpatialPart("ribbon", [triangle], [0, 0, 0], [8, 8.2, 0])], 0, 2)
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0].min_xyz, [0, 0, 0])
        self.assertEqual(parts[0].max_xyz, [4, 4.1, 0])
        self.assertEqual(parts[1].min_xyz, [4, 4, 0])
        self.assertEqual(parts[1].max_xyz, [8, 8.2, 0])
        left = accumulator_from_auto_spatial_part(parts[0])
        self.assertIn([4, 4, 0], list(left.points_by_vertex.values()))
        self.assertIn([4, 4.1, 0], list(left.points_by_vertex.values()))

    def test_budget_cap_chooses_tight_axis_and_deduplicates_crossing_faces(self) -> None:
        faces = [
            face([[0, 0, 0], [10, 0, 0], [10, 0.1, 0]], "lower"),
            face([[0, 2, 0], [10, 2, 0], [0, 1.9, 0]], "upper"),
        ]
        requested = [AutoSpatialPart(str(i), faces, [0, 0, 0], [10, 2, 0]) for i in range(4)]
        capped, changed = cap_auto_spatial_parts(requested, 2)
        self.assertTrue(changed)
        self.assertEqual(len(capped), 2)
        self.assertTrue(all(part.max_xyz[1] - part.min_xyz[1] < 0.11 for part in capped))
        self.assertEqual(sum(len(part.faces) for part in capped), 2)

    def test_spatial_grid_and_budget_cap_keep_source_surface_coverage(self) -> None:
        generator = random.Random(42)
        faces = [face([[generator.uniform(0, 10) for _ in range(3)] for _ in range(3)], str(i)) for i in range(20)]
        parts = [AutoSpatialPart("panel", faces, [0, 0, 0], [10, 10, 10])]
        for axis in range(3):
            parts = split_auto_spatial_parts(parts, axis, 4)
        capped, changed = cap_auto_spatial_parts(parts, 2)
        self.assertTrue(changed)
        self.assertLessEqual(len(capped), 2)
        for triangle in faces:
            for weights in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.2, 0.3, 0.5)):
                point = [sum(weight * vertex[axis] for weight, vertex in zip(weights, triangle.points)) for axis in range(3)]
                self.assertTrue(any(
                    all(part.min_xyz[axis] - 1e-9 <= point[axis] <= part.max_xyz[axis] + 1e-9 for axis in range(3))
                    for part in capped
                ), point)

    def test_large_generic_hair_uses_model_scale_and_preserves_small_strands(self) -> None:
        faces = [face([[0, 0, 0], [4.8, 0, 1], [0, 4.8, 0]], "hair") for _ in range(64)]
        config = ComplexSplitConfig(enabled=True, bones=("hair",))
        accumulators = {}
        report = apply_generic_complex_split(0, faces, accumulators, config, model_height=32, model_volume=5000)
        self.assertEqual(len(accumulators), 2)
        self.assertEqual({part.method for part in report.subparts}, {"auto_spatial_grid"})
        self.assertEqual({key.owner_bone for key in accumulators}, {0})
        small = {}
        report = apply_generic_complex_split(0, faces, small, config, model_height=320, model_volume=5_000_000)
        self.assertEqual(len(small), 1)
        self.assertEqual({part.method for part in report.subparts}, {"connected_component"})


if __name__ == "__main__":
    unittest.main()
