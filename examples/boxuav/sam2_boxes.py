"""Single-object, forward-only SAM 2.1 Small box provider for Gym3600."""

from pathlib import Path

import numpy as np
from sam2.build_sam import build_sam2
from sam2.utils.misc import mask_to_box
import torch
import torch.nn.functional as F


class Sam2Boxes:
    def __init__(
        self,
        weights: Path | None = None
    ):
        if weights is None:
            weights = Path(torch.hub.get_dir()) / "checkpoints/sam2.1_hiera_small.pt"
        self.model = build_sam2(
            "configs/sam2.1/sam2.1_hiera_s.yaml",
            str(weights.expanduser().resolve(strict=True)),
            hydra_overrides_extra=["++model.binarize_mask_from_pts_for_mem_enc=true"]
        )
        self.size = (self.model.image_size,) * 2
        device = self.model.device
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406],
            device=device
        )[:, None, None] * 255
        self.std = torch.tensor(
            [0.229, 0.224, 0.225],
            device=device
        )[:, None, None] * 255
        self.box_labels = torch.tensor(
            [[2, 3]],
            device=device,
            dtype=torch.int32
        )
        self.outputs = None

    @torch.inference_mode()
    def get_box(
        self,
        rgb,
        first_box
    ):
        height, width = rgb.shape[:2]
        prompt = None
        if first_box is not None:
            self.outputs = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
            self.index = 0
            self.shape = (height, width)
            coords = self.mean.new_tensor(first_box).reshape((1, 2, 2))
            coords *= self.model.image_size / coords.new_tensor([width, height])
            prompt = {"point_coords": coords, "point_labels": self.box_labels}
        elif self.outputs is None or self.shape != (height, width):
            raise ValueError("Initialize SAM2 with the first box at the current image dimensions")

        pixels = np.require(
            rgb,
            requirements=["C", "W"]
        )
        image = torch.from_numpy(pixels).to(self.model.device).permute((2, 0, 1)).float()[None]
        image = F.interpolate(
            image,
            size=self.size,
            mode="bilinear",
            align_corners=False,
            antialias=True
        )
        image.sub_(self.mean).div_(self.std)
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=torch.cuda.is_bf16_supported()
        ):
            features = self.model.forward_image(image)
            _, vision, positions, sizes = self.model._prepare_backbone_features(features)
            out = self.model.track_step(
                frame_idx=self.index,
                is_init_cond_frame=prompt is not None,
                current_vision_feats=vision,
                current_vision_pos_embeds=positions,
                feat_sizes=sizes,
                point_inputs=prompt,
                mask_inputs=None,
                output_dict=self.outputs,
                num_frames=self.index + 1
            )
        bank = self.outputs["cond_frame_outputs" if prompt is not None else "non_cond_frame_outputs"]
        bank[self.index] = {key: out[key] for key in ("maskmem_features", "maskmem_pos_enc", "obj_ptr")}
        self.index += 1
        if first_box is not None:
            return first_box
        mask = F.interpolate(
            out["pred_masks"].float(),
            size=self.shape,
            mode="bilinear",
            align_corners=False
        ) > 0
        left, top, right, bottom = mask_to_box(mask).flatten().tolist()
        if right < left or bottom < top:
            return None
        return left, top, right + 1, bottom + 1
