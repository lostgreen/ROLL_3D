"""Inspect a crop of public evidence; register exactly those pixels for generation."""

import base64
import io
import json
import math
import uuid

from PIL import Image, ImageDraw, ImageFont

from environment.artifacts import ArtifactManifest
from environment.budget import Usage
from tools.base import ToolResult, ToolSpec


class ReferenceProvider:
    VERSION = "reference-crop-v1"
    BATCH_VERSION = "reference-inspect-batch-v1"
    IMAGE_BATCH_VERSION = "image-inspect-batch-v1"

    def __init__(self, store, references, segmenter=None, render_slots=None):
        self.store, self.references = store, references
        self.segmenter = segmenter
        self.initial_references = dict(references)
        self.render_slots = render_slots if render_slots is not None else {}

    def register(self, registry):
        registry.register(ToolSpec(
            "reference.crop", "Observe one object in a supplied reference image. Return the crop image "
            "and a new reference_image ID usable by asset.generate_3d_from_image. "
            "bbox is [left, top, right, bottom] in normalized 0..1 image coordinates. "
            "Keep the whole visible object and a small margin; this crops, not segments or completes it.",
            {"type": "object", "properties": {
                "reference_image": {"type": "string"},
                "bbox": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                         "minItems": 4, "maxItems": 4}},
             "required": ["reference_image", "bbox"], "additionalProperties": False},
            "reference", self.VERSION, category="observation", side_effects=("creates_artifact",)), self.crop)
        registry.register(ToolSpec(
            "reference.inspect_batch", "Inspect 1..6 reference regions in ONE tool call. "
            "Use items instead of issuing multiple reference.crop calls. Each item has a registered "
            "reference_image ID, normalized bbox=[left,top,right,bottom], and optional short label. "
            "Returns ONE numbered contact sheet (maximum edge 1024px), plus independently registered "
            "crop IDs usable for asset generation. The sheet is for inspection, not asset generation.",
            {"type": "object", "properties": {"items": {
                "type": "array", "minItems": 1, "maxItems": 6,
                "items": {"type": "object", "properties": {
                    "reference_image": {"type": "string"},
                    "bbox": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                             "minItems": 4, "maxItems": 4},
                    "label": {"type": "string", "maxLength": 48, "pattern": r"^[^\x00-\x1f\x7f]*$"}},
                    "required": ["reference_image", "bbox"], "additionalProperties": False}}},
             "required": ["items"], "additionalProperties": False},
            "reference", self.BATCH_VERSION, category="observation",
            side_effects=("creates_artifact",)), self.inspect_batch)
        if registry.permitted("image.inspect_batch"):
            registry.register(ToolSpec(
                "image.inspect_batch", "Inspect 1..6 regions from public reference images and current render "
                "observations in one numbered contact sheet. Use an initial reference ID, a currently attached "
                "render image_id, or render:latest. Each bbox is [left,top,right,bottom] normalized to "
                "0..1 with top-left origin. Optional sample_color measures the top three sRGB color bins "
                "in that region and returns visible-pixel fractions and linear RGB.",
                {"type": "object", "properties": {"items": {
                    "type": "array", "minItems": 1, "maxItems": 6,
                    "items": {"type": "object", "properties": {
                        "image_id": {"type": "string"},
                        "bbox": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                                 "minItems": 4, "maxItems": 4},
                        "label": {"type": "string", "maxLength": 48, "pattern": r"^[^\x00-\x1f\x7f]*$"},
                        "sample_color": {"type": "boolean"}},
                        "required": ["image_id", "bbox"], "additionalProperties": False}}},
                 "required": ["items"], "additionalProperties": False},
                "reference", self.IMAGE_BATCH_VERSION, category="observation",
                side_effects=("creates_artifact",)), self.inspect_images)
        if self.segmenter is not None:
            registry.register(ToolSpec(
                "reference.segment", "Segment one visible object selected by a normalized bbox. "
                "Returns an RGBA cutout usable for generation, then a full-image mask overlay for inspection. "
                "Select the complete object; segmentation cannot recover occluded or missing parts.",
                {"type": "object", "properties": {
                    "reference_image": {"type": "string"},
                    "bbox": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                             "minItems": 4, "maxItems": 4}},
                 "required": ["reference_image", "bbox"], "additionalProperties": False},
                "reference", self.segmenter.version, category="observation",
                side_effects=("creates_artifact",)), self.segment)

    def _prepare_crop(self, args, sources=None):
        if sources is None:
            sources = self.references
        ref, box = args.get("reference_image"), args.get("bbox")
        if (args.keys() - {"reference_image", "bbox"} or not isinstance(ref, str)
                or ref not in sources or not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in box)
                or box[0] >= box[2] or box[1] >= box[3]):
            return ToolResult("ERROR: use a registered image ID and ordered normalized bbox.",
                              usage=Usage.zero(), status="rejected", error_type="invalid_arguments")
        with Image.open(sources[ref]) as source:
            w, h = source.size
            pixels = [math.floor(box[0]*w), math.floor(box[1]*h),
                      math.ceil(box[2]*w), math.ceil(box[3]*h)]
            crop = source.convert("RGBA").crop(pixels)
        if min(crop.size) < 8:
            return ToolResult("ERROR: crop must be at least 8 pixels on each side.",
                              usage=Usage.zero(), status="rejected", error_type="invalid_arguments")
        return crop, {"parent_reference": ref, "bbox": list(box), "bbox_pixels": pixels,
                      "source_size": [w, h], "size": list(crop.size)}

    def _register_crop(self, crop, provenance, tool_name, version):
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG")
        data = buffer.getvalue()
        artifact_id = "crop_" + uuid.uuid4().hex
        target = self.store.root / (artifact_id + ".png")
        target.write_bytes(data)
        manifest = self.store.register(ArtifactManifest(
            artifact_id, "evidence", target.name, "png", tool_name, version,
            "image_pixels", "pixel", evidence_refs=(provenance["parent_reference"],),
            source="observed", normalization=provenance))
        self.references[artifact_id] = str(target)
        result = {"reference_image": artifact_id, "sha256": manifest["sha256"], **provenance}
        return result, data

    def crop(self, args):
        prepared = self._prepare_crop(args)
        if isinstance(prepared, ToolResult):
            return prepared
        result, data = self._register_crop(*prepared, "reference.crop", self.VERSION)
        return ToolResult(json.dumps(result), images=[{"mime": "image/png", "data": base64.b64encode(data).decode()}],
                          artifact_ids=[result["reference_image"]], structured=result)

    def inspect_batch(self, args):
        return self._inspect_regions(args, reference_only=True)

    def inspect_images(self, args):
        return self._inspect_regions(args, reference_only=False)

    def _inspect_regions(self, args, *, reference_only):
        if reference_only:
            source_key, tool_name, version = "reference_image", "reference.inspect_batch", self.BATCH_VERSION
            sources, fields = self.references, {"reference_image", "bbox", "label"}
        else:
            source_key, tool_name, version = "image_id", "image.inspect_batch", self.IMAGE_BATCH_VERSION
            sources = {**self.initial_references, **self.render_slots}
            fields = {"image_id", "bbox", "label", "sample_color"}
        items = args.get("items")
        if (args.keys() != {"items"} or not isinstance(items, list) or not 1 <= len(items) <= 6
                or any(not isinstance(item, dict) or item.keys() - fields
                       or type(item.get("sample_color", False)) is not bool
                       or not isinstance(item.get("label", ""), str) or len(item.get("label", "")) > 48
                       or any(ord(c) < 32 or ord(c) == 127 for c in item.get("label", "")) for item in items)):
            return ToolResult("ERROR: items must contain 1..6 image regions with optional short labels.",
                              status="rejected", error_type="invalid_arguments")
        # Validate the entire batch before creating any artifacts or reference IDs.
        prepared = []
        for index, item in enumerate(items, 1):
            source_id = item.get(source_key)
            if not reference_only and source_id == "render:latest":
                source_id = self.render_slots.get("render:latest")
            crop = self._prepare_crop({"reference_image": source_id, "bbox": item.get("bbox")}, sources)
            if isinstance(crop, ToolResult):
                crop.text = "Item " + str(index) + ": " + crop.text
                return crop
            prepared.append(crop)

        columns, rows = 2, 2 if len(items) <= 4 else 3
        cell_width, cell_height = 512, 1024 // rows
        sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "#e9edf2")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()
        for name in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                     "/System/Library/Fonts/PingFang.ttc", "DejaVuSans.ttf"):
            try:
                font = ImageFont.truetype(name, 18)
                break
            except OSError:
                pass
        results, panels = [], []
        for index, (item, (crop, provenance)) in enumerate(zip(items, prepared), 1):
            if reference_only:
                result, _ = self._register_crop(crop, provenance, tool_name, version)
            else:
                result = {k: v for k, v in provenance.items() if k != "parent_reference"}
                result["image_id"] = provenance["parent_reference"]
                if item.get("sample_color"):
                    result["dominant_colors"] = self._dominant_colors(crop)
            label = item.get("label", "")
            result.update(index=index, label=label)
            results.append(result)
            left = ((index - 1) % columns) * cell_width
            top = ((index - 1) // columns) * cell_height
            draw.rectangle((left + 2, top + 2, left + cell_width - 3, top + cell_height - 3), fill="white")
            caption = f'[{index}] {provenance["parent_reference"]} {label}'.strip()
            try:
                draw.textbbox((0, 0), caption, font=font)
            except UnicodeEncodeError:
                caption = caption.encode("ascii", "backslashreplace").decode()
            while draw.textbbox((0, 0), caption, font=font)[2] > cell_width - 20:
                caption = caption[:-4] + "..."
            draw.text((left + 10, top + 8), caption, fill="#17212b", font=font)
            scale = min((cell_width - 20) / crop.width, (cell_height - 54) / crop.height)
            size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
            preview = crop.resize(size, getattr(Image, "Resampling", Image).LANCZOS)
            x, y = left + (cell_width - size[0]) // 2, top + 44 + (cell_height - 54 - size[1]) // 2
            sheet.paste(preview, (x, y), preview.getchannel("A"))
            panels.append({"index": index, source_key: result[source_key],
                           "cell_pixels": [left, top, left + cell_width, top + cell_height],
                           "image_pixels": [x, y, x + size[0], y + size[1]]})
        artifact_id = "inspect_batch_" + uuid.uuid4().hex
        target = self.store.root / (artifact_id + ".png")
        sheet.save(target)
        layout = {"rows": rows, "columns": columns, "size": list(sheet.size), "panels": panels}
        crop_ids = [r["reference_image"] for r in results] if reference_only else []
        manifest = self.store.register(ArtifactManifest(
            artifact_id, "evidence", target.name, "png", tool_name, version,
            "image_pixels", "pixel", input_artifact_ids=tuple(crop_ids),
            evidence_refs=tuple(dict.fromkeys(p["parent_reference"] for _, p in prepared)),
            source="generated", normalization=layout))
        result = {"items": results, "contact_sheet": {"artifact_id": artifact_id,
                  "sha256": manifest["sha256"], **layout}}
        return ToolResult(json.dumps(result),
                          images=[{"mime": "image/png", "data": base64.b64encode(target.read_bytes()).decode()}],
                          artifact_ids=crop_ids + [artifact_id], structured=result)

    @staticmethod
    def _dominant_colors(crop):
        """Group opaque/nonzero-alpha pixels by their upper five sRGB bits per channel."""
        import numpy as np
        rgba = np.asarray(crop)
        rgb = rgba[:, :, :3][rgba[:, :, 3] > 0]
        if not len(rgb):
            return []
        bins = rgb.astype(np.uint16) >> 3
        keys = (bins[:, 0] << 10) | (bins[:, 1] << 5) | bins[:, 2]
        counts = np.bincount(keys, minlength=1 << 15)
        top = np.argsort(-counts, kind="stable")[:3]
        result = []
        for key in top:
            if not counts[key]:
                break
            srgb = np.rint(rgb[keys == key].mean(axis=0)).astype(int)
            unit = srgb / 255.0
            linear = np.where(unit <= 0.04045, unit / 12.92, ((unit + 0.055) / 1.055) ** 2.4)
            result.append({"srgb_0_255": srgb.tolist(), "linear_rgb_0_1": linear.round(7).tolist(),
                           "area_fraction": round(int(counts[key]) / len(rgb), 7)})
        return result

    def segment(self, args):
        # Use the same public-reference and bbox boundary as crop; never accept paths.
        ref, box = args.get("reference_image"), args.get("bbox")
        if (args.keys() - {"reference_image", "bbox"} or not isinstance(ref, str)
                or ref not in self.references or not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in box)
                or box[0] >= box[2] or box[1] >= box[3]):
            return ToolResult("ERROR: use a registered image ID and ordered normalized bbox.",
                              usage=Usage.zero(), status="rejected", error_type="invalid_arguments")
        import numpy as np
        try:
            with Image.open(self.references[ref]) as image:
                source = image.convert("RGBA")
            w, h = source.size
            mask, score = self.segmenter.predict(source.convert("RGB"), [box[0]*w, box[1]*h, box[2]*w, box[3]*h])
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != (h, w): raise ValueError("mask shape mismatch")
            alpha = np.asarray(source.getchannel("A"))
            mask &= alpha > 0
            if not mask.any() or not math.isfinite(float(score)): raise ValueError("empty or invalid mask")
            ys, xs = np.where(mask)
            pad = max(2, math.ceil(max(xs.max()-xs.min()+1, ys.max()-ys.min()+1)*.03))
            pixels = [max(0, int(xs.min())-pad), max(0, int(ys.min())-pad),
                      min(w, int(xs.max())+1+pad), min(h, int(ys.max())+1+pad)]
            rgba = source.copy()
            rgba.putalpha(Image.fromarray(np.where(mask, alpha, 0).astype("uint8")))
            overlay = np.asarray(source.convert("RGB")).copy()
            overlay[mask] = (.55*overlay[mask] + .45*np.array([0, 220, 120])).astype("uint8")
            artifact_id = "segment_" + uuid.uuid4().hex
            metadata = {"parent_reference": ref, "prompt_bbox": box, "bbox_pixels": pixels,
                        "source_size": [w, h], "mask_score": float(score), "foreground_pixels": int(mask.sum()),
                        "mask_is_model_prediction": True, "backend": self.segmenter.version,
                        "touches_source_border": bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())}
            images, ids = [], []
            for suffix, output in [("", rgba.crop(pixels)), ("_overlay", Image.fromarray(overlay)),
                                   ("_mask", Image.fromarray(mask.astype("uint8")*255))]:
                name = artifact_id + suffix
                target = self.store.root / (name + ".png")
                output.save(target)
                manifest = self.store.register(ArtifactManifest(name, "evidence", target.name, "png",
                    "reference.segment", self.segmenter.version, "image_pixels", "pixel",
                    evidence_refs=(ref,), source="observed" if not suffix else "generated", normalization=metadata))
                ids.append(name)
                if not suffix:
                    metadata["sha256"] = manifest["sha256"]
                    self.references[name] = str(target)
                if suffix != "_mask":
                    images.append({"mime": "image/png", "data": base64.b64encode(target.read_bytes()).decode()})
            result = {"reference_image": artifact_id, "mask_artifact_id": artifact_id+"_mask", **metadata}
            return ToolResult(json.dumps(result), images=images, artifact_ids=ids, structured=result)
        except Exception as exc:
            return ToolResult("ERROR: segmentation failed ("+type(exc).__name__+")", status="failed",
                              error_type="segmentation_failed")
