import unittest

from .train import resume_config_matches


def run_config(root):
    experiment = f"{root}/task2/experiments/crop_v2_256_seed42"
    return {
        "data_root": f"{root}/data", "experiment_dir": experiment,
        "checkpoint_dir": f"{experiment}/checkpoints", "log_dir": f"{experiment}/logs",
        "seed": 42, "split_seed": 42, "hard_class_sampling": False,
        "hard_sampling_warmup": 10, "hard_mining_images": 0,
        "split_sha256": "same-split", "augmentation": "crop_v2", "lr": 3e-4,
    }


class ResumeConfigTests(unittest.TestCase):
    def test_project_move(self):
        old, new = run_config("/old"), run_config("/new")
        self.assertTrue(resume_config_matches(old, old))
        self.assertTrue(resume_config_matches(old, new))
        self.assertEqual(old, run_config("/old"))

    def test_legacy_defaults(self):
        old = run_config("/old")
        for key in ("split_seed", "hard_class_sampling", "hard_sampling_warmup", "hard_mining_images"):
            del old[key]
        self.assertTrue(resume_config_matches(old, run_config("/new")))

    def test_incompatible_changes(self):
        old, new = run_config("/old"), run_config("/new")
        changes = {
            "data_root": "/new/other", "experiment_dir": "/new/task2/experiments/other",
            "checkpoint_dir": old["checkpoint_dir"], "log_dir": old["log_dir"],
            "split_sha256": "different", "split_seed": 123, "augmentation": "crop_only",
            "hard_class_sampling": True, "lr": 1e-4,
        }
        for field, value in changes.items():
            with self.subTest(field=field):
                self.assertFalse(resume_config_matches(old, {**new, field: value}))
