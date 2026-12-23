import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from region_depth_fusion import evaluate, infer, priors, train
from region_depth_fusion.data import FusionDataset, index_pairs, pack_masks
from region_depth_fusion.losses import FusionLoss, restore_color, visible_luminance
from region_depth_fusion.model import MODES, FusionModel, PriorGuidance
from region_depth_fusion.runtime import load_checkpoint


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "pairs"
        self.cache = self.root / "cache"
        self.cache.mkdir()
        (self.data / "ir").mkdir(parents=True)
        (self.data / "vis").mkdir()
        height, width = 12, 14
        rows, columns = np.indices((height, width))
        for stem, shift in (("sample01", 0), ("sample02", 1)):
            infrared = (24 + columns * 5 + (rows > 5) * 60 + shift).astype(np.uint8)
            visible = np.stack([infrared, infrared // 2 + 20, infrared // 2 + 70], axis=-1)
            Image.fromarray(infrared).save(self.data / "ir" / f"{stem}.png")
            Image.fromarray(visible).save(self.data / "vis" / f"{stem}.png")
            ir_masks, ir_quality = pack_masks([columns > 5], [0.9], height, width)
            vis_masks, vis_quality = pack_masks([rows > 5], [0.8], height, width)
            np.savez_compressed(
                self.cache / f"{stem}.npz",
                schema_version=np.array(1), shape=np.array([height, width]),
                sam_masks_ir=ir_masks, sam_scores_ir=ir_quality,
                sam_masks_vis=vis_masks, sam_scores_vis=vis_quality,
                depth_ir=columns.astype(np.float32), depth_vis=rows.astype(np.float32),
            )

    def test_alignment_and_baseline(self):
        pairs = index_pairs(self.data)
        self.assertEqual([pair.stem for pair in pairs], ["sample01", "sample02"])
        batch = FusionDataset(self.data, self.cache)[0]
        self.assertEqual(batch["region"].shape, (2, 4, 12, 14))
        self.assertEqual(batch["depth"].shape, (2, 12, 14))
        self.assertGreater(batch["region"][0, 0, 5, 5].item(), 0)
        self.assertGreater(batch["region"][1, 2, 5, 5].item(), 0)
        self.assertEqual(batch["region"][0, 0, 5, 13].item(), 0)
        self.assertNotIn("depth", FusionDataset(self.data, require_priors=False)[0])
        (self.data / "vis" / "sample02.png").unlink()
        with self.assertRaises(ValueError):
            index_pairs(self.data)

    def test_modes_and_loss(self):
        batch = next(iter(DataLoader(FusionDataset(self.data, self.cache), batch_size=1)))
        visible, infrared = batch["visible"], batch["infrared"]
        priors = {name: batch[name] for name in ("region", "region_conf", "depth", "depth_conf")}
        for mode in MODES:
            with self.subTest(mode=mode):
                model = FusionModel(mode=mode, dim=8, blocks=1, heads=2)
                used = {} if mode == "baseline" else priors
                fused = model(visible, infrared, **used)
                self.assertEqual(fused.shape, infrared.shape)
                loss, _ = FusionLoss()(fused, visible_luminance(visible), infrared)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
        self.assertTrue(torch.allclose(restore_color(visible_luminance(visible), visible), visible, atol=1e-7))

    def test_interaction_reduces_cross_boundary_exchange(self):
        module = PriorGuidance(2)
        feature = torch.zeros(1, 2, 5, 5)
        feature[..., 3:] = 1
        regions = torch.zeros(1, 2, 4, 5, 5)
        regions[:, :, 0, :, 2] = 1
        regions[:, :, 1, :, 3] = 1
        regions[:, :, 3, :, 2] = 1
        confidence = torch.ones_like(regions)
        depth = feature.clone()
        independent = module(feature, regions, confidence, depth, torch.ones_like(depth), False)
        joint = module(feature, regions, confidence, depth, torch.ones_like(depth), True)
        self.assertLess(joint[0, 0, 2, 2].item(), independent[0, 0, 2, 2].item())
        self.assertGreater(joint[0, 0, 2, 3].item(), independent[0, 0, 2, 3].item())
        no_support = module(feature, regions, confidence * 0, depth, torch.zeros_like(depth), True)
        self.assertTrue(torch.equal(no_support, feature))

    def test_cache_cli_routes_both_modalities_and_resumes(self):
        (self.data / "vis").rename(self.data / "vi")
        sam_root = self.root / "segment-anything-main"
        depth_root = self.root / "Depth-Anything-V2-main"
        sam_weights = sam_root / "checkpoints" / "sam_vit_h_4b8939.pth"
        depth_weights = depth_root / "checkpoints" / "depth_anything_v2_vitl.pth"
        for weights in (sam_weights, depth_weights):
            weights.parent.mkdir(parents=True)
            weights.touch()
        new_cache = self.root / "generated_cache"
        args = [
            "--data-root", str(self.data), "--cache-dir", str(new_cache),
            "--vis-dir", "vi", "--device", "cpu", "--resume",
        ]
        grayscale_inputs = []

        def extract(rgb):
            grayscale_inputs.append(bool(np.array_equal(rgb[..., 0], rgb[..., 1])))
            depth = rgb.mean(axis=2)
            masks, scores = pack_masks([depth >= depth.mean()], [0.95], *depth.shape)
            return {"sam_masks": masks, "sam_scores": scores, "depth": depth}

        with patch.object(priors, "PriorExtractor") as extractor:
            extractor.return_value.extract.side_effect = extract
            priors.main(args + ["--models-root", str(self.root)])
            priors.main(args + ["--sam-root", str(sam_root), "--depth-root", str(depth_root)])
            self.assertEqual(extractor.call_count, 1)
            resolved, selected_sam, selected_depth = extractor.call_args.args
            self.assertEqual(resolved.sam_root, sam_root.resolve())
            self.assertEqual(resolved.depth_root, depth_root.resolve())
            self.assertEqual(selected_sam, sam_weights.resolve())
            self.assertEqual(selected_depth, depth_weights.resolve())
        self.assertEqual(grayscale_inputs, [True, False, True, False])
        sample = FusionDataset(self.data, new_cache, vis_dir="vi")[0]
        self.assertEqual(sample["depth"].shape, (2, 12, 14))
        self.assertGreater(sample["depth_conf"].sum().item(), 0)

    def test_import_local_without_is_relative_to(self):
        module_name = "region_depth_local_import_probe"
        marker = f"{module_name}.py"
        repository = self.root / "repository"
        sibling = self.root / "repository-other"
        for directory in (repository, sibling):
            directory.mkdir()
            (directory / marker).write_text("value = 42\n", encoding="utf-8")
        self.addCleanup(sys.modules.pop, module_name, None)
        with patch.object(Path, "is_relative_to", create=True, side_effect=AttributeError):
            loaded = priors.import_local(repository.resolve(), module_name, marker)
            self.assertEqual(loaded.value, 42)
            with self.assertRaises(ImportError):
                priors.import_local(sibling.resolve(), module_name, marker)

    def test_training_inference_and_evaluation(self):
        experiment = self.root / "experiment"
        inference = self.root / "inference"
        train.main([
            "--train-root", str(self.data), "--train-cache", str(self.cache),
            "--output", str(experiment), "--epochs", "1", "--patch-size", "8",
            "--batch-size", "2", "--dim", "8", "--blocks", "1", "--heads", "2", "--device", "cpu",
        ])
        checkpoint = experiment / "best.pt"
        self.assertEqual(load_checkpoint(checkpoint)["epoch"], 1)
        infer.main([
            "--data-root", str(self.data), "--cache-dir", str(self.cache),
            "--checkpoint", str(checkpoint), "--output", str(inference), "--device", "cpu",
        ])
        with Image.open(inference / "fused" / "sample01.png") as image:
            self.assertEqual(image.size, (14, 12))
        report = self.root / "scores.json"
        evaluate.main([
            "--data-root", str(self.data), "--luma-dir", str(inference / "luma"),
            "--output", str(report),
        ])
        result = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(result["count"], 2)
        self.assertTrue(np.isfinite(list(result["mean"].values())).all())


if __name__ == "__main__":
    unittest.main()
