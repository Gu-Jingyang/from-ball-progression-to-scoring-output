"""Regression checks for Windows fallback and final-submission safeguards."""

from pathlib import Path
import ast
import importlib.util
import tempfile
import unittest
from unittest.mock import patch

GROUP = Path(__file__).resolve().parents[2]
SOURCE = GROUP / "code/runtime/Group/tools/reproduce_computation.py"
spec = importlib.util.spec_from_file_location("core_reproduction", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SubmissionTests(unittest.TestCase):
    def test_windows_copy_fallback_retains_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "source"
            source.mkdir()
            (source / "record.txt").write_text("protected source")
            destination = base / "scratch"
            with patch.object(Path, "symlink_to", side_effect=OSError("symlink not permitted")):
                module.link_or_copy_directory(destination, source)
            self.assertEqual((destination / "record.txt").read_text(), "protected source")
            self.assertEqual((source / "record.txt").read_text(), "protected source")

    def test_fallback_never_overwrites_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp) / "source", Path(tmp) / "existing"
            source.mkdir()
            destination.mkdir()
            (destination / "keep.txt").write_text("keep")
            with patch.object(Path, "symlink_to", side_effect=OSError("no link")):
                with self.assertRaises(FileExistsError):
                    module.link_or_copy_directory(destination, source)
            self.assertEqual((destination / "keep.txt").read_text(), "keep")

    def test_original_successful_link_does_not_copy(self):
        with (
            patch.object(Path, "symlink_to") as link,
            patch.object(module.shutil, "copytree") as copy,
        ):
            module.link_or_copy_directory(Path("destination"), Path("source"))
            link.assert_called_once()
            copy.assert_not_called()

    def test_neural_float_tolerance_rejects_material_change(self):
        import numpy as np

        source = GROUP / "code/final_upgrade/neural_event_comparator.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check_table"
        )
        saved = [{"episode_id": "same", "probability": "0.5"}]
        namespace = {"np": np, "read_csv": lambda _: saved}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        check = namespace["check_table"]
        check(Path("example.csv"), [{"episode_id": "same", "probability": 0.5000001}])
        with self.assertRaises(AssertionError):
            check(Path("example.csv"), [{"episode_id": "same", "probability": 0.501}])
        with self.assertRaises(AssertionError):
            check(Path("example.csv"), [{"episode_id": "different", "probability": 0.5}])

    def test_dependency_order_and_cycle_detection(self):
        spec = importlib.util.spec_from_file_location(
            "project_entry", GROUP / "code/run_project.py"
        )
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        stages = {"features": {"depends_on": []}, "model": {"depends_on": ["features"]}}
        self.assertEqual(entry.ordered_stages(["model"], stages), ["features", "model"])
        with self.assertRaises(ValueError):
            entry.ordered_stages(["unknown"], stages)
        stages["features"]["depends_on"] = ["model"]
        with self.assertRaises(ValueError):
            entry.ordered_stages(["model"], stages)

    def test_output_directory_protects_submission(self):
        spec = importlib.util.spec_from_file_location(
            "project_entry", GROUP / "code/run_project.py"
        )
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        with self.assertRaises(ValueError):
            entry.validate_destination(GROUP / "new_output")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                entry.validate_destination(Path(tmp))
            self.assertEqual(
                entry.validate_destination(Path(tmp) / "new"), Path(tmp).resolve() / "new"
            )

    def test_source_fingerprint_accepts_formatting_but_rejects_logic_change(self):
        import hashlib
        import json

        source = (
            GROUP
            / "code/runtime/output/controlled_cluster_closure_2026-11-26/verify_controlled_cluster_closure.py"
        )
        spec = importlib.util.spec_from_file_location("controlled_audit", source)
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            runtime = package / "code/runtime"
            relative = "code/runtime/Group/project/source.py"
            path = package / relative
            path.parent.mkdir(parents=True)
            original = b"value=1\n"
            expected = hashlib.sha256(original).hexdigest()
            syntax = ast.dump(ast.parse(original.decode()), include_attributes=False)
            record = {
                expected: {
                    "path": relative,
                    "ast_sha256": hashlib.sha256(syntax.encode()).hexdigest(),
                }
            }
            (package / "data").mkdir()
            (package / "data/source_ast_fingerprints.json").write_text(json.dumps(record))
            path.write_text("value = 1  # same program\n")
            result = audit.verify_captured_input_hashes(
                {"Group/project/source.py": expected}, runtime
            )
            self.assertEqual(
                result["Group/project/source.py"]["comparison"], "PARSED_PROGRAM_IDENTICAL"
            )
            path.write_text("value = 2\n")
            with self.assertRaises(ValueError):
                audit.verify_captured_input_hashes({"Group/project/source.py": expected}, runtime)

    def test_real33_feature_group_contract(self):
        source = (
            GROUP
            / "code/runtime/output/football_value_redesign_2026-11-26/prototype_tactical_style_preshot_v2.py"
        )
        tree = ast.parse(source.read_text(encoding="utf-8"))
        node = next(
            n
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "GROUPS" for t in n.targets)
        )
        groups = ast.literal_eval(node.value)
        self.assertEqual([len(v) for v in groups.values()], [5, 7, 7, 6, 6, 2])
        self.assertEqual(len(set(c for v in groups.values() for c in v)), 33)


if __name__ == "__main__":
    unittest.main(verbosity=2)
