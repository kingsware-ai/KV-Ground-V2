# a zoomin wrapper for models
# - It contains an actual core model
#.  Assume the core model implements method `ground_only_positive`, returns
# result_dict = {
#             "result": "positive",
#             "format": "x1y1x2y2",
#             "raw_response": None,
#             "bbox": None,
#             "point": None # List[int], e.g., [0.1,0.2], relative coordinates, normalized to [0,1]
#         }
# - It first ground using the core model
# - Then it crops an area centered at the grounded location, zoomin to the original image size
# - Call the model for grounding again on the new image
# - Convert the coordinates back to original image as final prediction

import base64
import json
import re
from io import BytesIO

from PIL import Image, ImageDraw

from models.qwen3_5_vllm_oai import call_llm, get_qwen3_5_prompt_msg


def _parse_point(response):
    """Same parsing as the core model: <tool_call> JSON with a 2- or 4-number coordinate in 0-1000."""
    try:
        action = json.loads(response.split('<tool_call>\n')[-1].split('\n</tool_call>')[-2])
        c = action['arguments']['coordinate']
        if len(c) == 2:
            return [c[0] / 1000, c[1] / 1000]
        if len(c) == 4:
            return [(c[0] + c[2]) / 2000, (c[1] + c[3]) / 2000]
    except (IndexError, KeyError, TypeError, ValueError):
        pass
    return None


def _png_part(image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")}}


def ground_describe(core, instruction, image, zoomed, box, zoom, overview_mp=0.0):
    """Ground on `zoomed` (the crop `box` of `image`, resized) in two calls:
    1. the full screenshot with the crop outlined in red (downscaled to at most overview_mp megapixels; 0 = full size)
       plus the zoomed crop: the model only DESCRIBES the target element in words (no coordinates);
    2. the usual single-image grounding on the zoomed crop, with that description added to the instruction.
    Returns a core-style result dict (plus "description"); point is in the zoomed image, or None.
    The vllm server needs --limit-mm-per-prompt.image >= 2."""
    width, height = image.size
    out = {"result": "positive", "format": "x1y1x2y2", "raw_response": None, "bbox": None, "point": None}
    s = min(1.0, (overview_mp * 1e6 / (width * height)) ** 0.5) if overview_mp > 0 else 1.0
    full = image if s >= 1.0 else image.resize((max(1, round(width * s)), max(1, round(height * s))), Image.LANCZOS)
    full = full.convert("RGB") if full is not image else full.copy()
    obox = [round(v * s) for v in box]
    ImageDraw.Draw(full).rectangle(obox, outline=(255, 0, 0), width=max(3, round(0.003 * min(full.size))))
    ask = (f"The first image is the full screenshot; the red box marks the region shown {zoom:.3g}x enlarged "
           f"in the second image.\nTask: {instruction}\nDo not give coordinates and do not call any tool. In one "
           f"or two sentences, describe exactly which UI element in the second image should be clicked for this "
           f"task: its type, its visible text or icon, and where it is relative to nearby elements.")
    dmsg = [{"role": "user", "content": [_png_part(full), _png_part(zoomed), {"type": "text", "text": ask}]}]
    try:
        r = call_llm(endpoint_url=core.endpoint_url, api_key=core.api_key,
                     served_model_name=core.served_model_name, messages=dmsg,
                     payload_kwargs=core.generation_kwargs, retry_limit=core.retry_limit,
                     sleep_between_retries=core.sleep_between_retries, timeout=core.timeout)
        d = r["choices"][0]["message"]["content"]
        d = d[d.rfind("</think>") + len("</think>"):] if "</think>" in d else d
        d = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", d, flags=re.S).strip()[:500]
    except Exception as e:
        print(f"ZoominAgent describe call failed: {e}")
        d = ""
    out["description"] = d
    messages = get_qwen3_5_prompt_msg(
        zoomed, instruction + (f"\nTarget element (identified from the full screenshot): {d}" if d else ""))
    try:
        result = call_llm(endpoint_url=core.endpoint_url, api_key=core.api_key,
                          served_model_name=core.served_model_name, messages=messages,
                          payload_kwargs=core.generation_kwargs, retry_limit=core.retry_limit,
                          sleep_between_retries=core.sleep_between_retries, timeout=core.timeout)
        response = result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"ZoominAgent pass-2 call failed: {e}")
        out["raw_response"] = f"ERROR calling LLM: {e}"
        return out
    out["raw_response"] = response
    out["point"] = _parse_point(response)
    return out


class ZoominAgent:
    # The crop window is (W, H) / zoom_factor, centered at the 1st-pass point and shifted to stay inside the image
    # (the point may then be off-center); it is resized to (W, H) for the 2nd pass.
    def __init__(self, core_model, zoom_factor: float = 4):
        assert zoom_factor > 1, "zoom_factor must be > 1."
        self.core_model = core_model
        self.zoom_factor = zoom_factor

    def set_generation_config(self, **kwargs):
        self.core_model.set_generation_config(**kwargs)

    # image is the path to the image file, or a PIL Image
    def ground_only_positive(self, instruction, image):
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        assert isinstance(image, Image.Image), "Invalid input image."
        width, height = image.size

        # 1st pass: ground on the full image
        first = self.core_model.ground_only_positive(instruction=instruction, image=image)
        if first["point"] is None:
            return first

        crop_w, crop_h = width / self.zoom_factor, height / self.zoom_factor
        cx, cy = first["point"][0] * width, first["point"][1] * height
        left = round(min(max(cx - crop_w / 2, 0), width - crop_w))
        top = round(min(max(cy - crop_h / 2, 0), height - crop_h))
        box = (left, top, left + round(crop_w), top + round(crop_h))
        crop = image.crop(box)
        zoomed = crop.resize((width, height), Image.LANCZOS)

        # 2nd pass: ground on the zoomed-in crop
        second = self.core_model.ground_only_positive(instruction=instruction, image=zoomed)
        if second["point"] is None:
            return first

        # Map the point back to the original image (normalized to [0, 1])
        x = (left + second["point"][0] * crop.width) / width
        y = (top + second["point"][1] * crop.height) / height

        return {
            "result": "positive",
            "format": "x1y1x2y2",
            "raw_response": second["raw_response"],
            "bbox": None,
            "point": [x, y],
            "zoom_factor": self.zoom_factor,
            "crop_box": list(box),
            "steps": [first, second]
        }

    def ground_allow_negative(self, instruction, image):
        raise NotImplementedError()


# ==============================================================================================================
# PrescaleAgent (tier 3 = PrescaleAgent(ZoominAgent); also used by the self-verify agent)
# ==============================================================================================================
# A prescale wrapper for models
# - It upscales the full screenshot by `prescale` before handing it to the wrapped model
# - The wrapped model can be a core model or another agent (e.g. ZoominAgent); in the latter case
#   the zoom-in crop is taken from the upscaled image, so the effective zoom is prescale * zoom_factor
# - Predicted points are normalized to [0, 1], so they need no mapping back
# - The vllm server's max_pixels must cover the upscaled size, otherwise the server silently
#   downsizes the image again and the prescale has no effect
# - max_mp > 0: images of max_mp megapixels or more are not prescaled (policy D: 1.5x below 8.4 MP)


class PrescaleAgent:
    def __init__(self, core_model, prescale: float = 1.5, max_mp: float = 8.4):
        assert prescale > 0, "prescale must be > 0."
        self.core_model = core_model
        self.prescale = prescale
        self.max_mp = max_mp

    def set_generation_config(self, **kwargs):
        self.core_model.set_generation_config(**kwargs)

    # image is the path to the image file, or a PIL Image
    def ground_only_positive(self, instruction, image):
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        assert isinstance(image, Image.Image), "Invalid input image."
        width, height = image.size

        scale = self.prescale
        if self.max_mp and width * height / 1e6 >= self.max_mp:
            scale = 1.0
        if scale != 1:
            scaled_size = (round(width * scale), round(height * scale))
            image = image.resize(scaled_size, Image.LANCZOS)
        else:
            scaled_size = (width, height)

        result = self.core_model.ground_only_positive(instruction=instruction, image=image)
        result["prescale"] = scale
        result["prescale_max_mp"] = self.max_mp
        result["prescaled_size"] = list(scaled_size)
        return result

    def ground_allow_negative(self, instruction, image):
        raise NotImplementedError()
