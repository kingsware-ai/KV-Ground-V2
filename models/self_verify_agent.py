# Self-verify agent (tier 4, --self_verify): the model checks and corrects its own zoom-in answer.
# It uses only the agent's own outputs, never ground truth or any score. Every setting is a constructor default.
#
#   SelfVerifyAgent = LeanAgent(ViewVoteAgent(PrescaleAgent(PairwiseRefineAgent(CascadeJudgeAgent))))
#
#   CascadeJudgeAgent    zoom-in answer, judged by the model; region search / describe rescue when rejected,
#                        multiscale gate when accepted
#   PairwiseRefineAgent  pairwise check of the cascade answer against its best alternative, then a refine step
#   PrescaleAgent        upscale the screenshot first (models/zoomin_agent.py, shared with tier 3)
#   ViewVoteAgent        when the cascade is unsure, rerun at other prescales and take the plurality
#   LeanAgent            pass-1 vs zoom disagreement resolved by a pairwise judge panel
#   PairwiseJudge        the pairwise comparison used by PairwiseRefineAgent and LeanAgent
#
# The core model must be Qwen3_5_VLLM_OAI_Model: the judges call its OpenAI-compatible endpoint directly. Judge calls
# send 2 images: the vllm server needs --limit-mm-per-prompt.image >= 2.

import base64
import copy
import hashlib
import json
import math
import re
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from models.qwen3_5_vllm_oai import call_llm, get_qwen3_5_prompt_msg
from models.zoomin_agent import PrescaleAgent, ZoominAgent, ground_describe


# ==============================================================================================================
# CascadeJudgeAgent
# ==============================================================================================================
# A cascade "judge then search" wrapper: addresses pass-1 recall misses of the zoom-in agent.
#
# 1. Zoom: run the zoom-in agent as usual (pass-1 click on the full image, then a zoomed crop around it).
# 2. Judge the zoom answer: the model sees the full screenshot with a red marker on the candidate click, and
#    a close-up around the marker, and answers whether a click there carries out the instruction:
#    JSON {"correct": true/false, "confidence": 0-1}. Accepted -> the zoom answer (subject to the gate in 5).
# 3. Search (only when the judge rejects the zoom answer): split the image into a grid x grid layout of
#    slightly overlapping regions; for each region, crop it, zoom it in, ground on it, map the click back,
#    and judge that candidate the same way.
#    gate_on_reject: also ground at each gate factor around the pass-1 click and add those (judged) answers to the pool.
# 4. Pick, among the candidates the judge accepted (zoom included), the one with the highest confidence.
#    Ties: zoom first, then the region that holds the pass-1 click, then grid order. Nothing accepted ->
#    the zoom answer.
#    describe_rescue: when the zoom answer is rejected, re-ground on the same zoom crop with a describe-then-ground
#    call pair (models/zoomin_agent.py: ground_describe); if that answer differs from the zoom answer (> 0.01 diag) and the
#    judge accepts it, it is chosen.
# 5. multiscale_gate=F: when the judge accepts the zoom answer, also ground pass 2 on a crop of factor F around the
#    same pass-1 click; if the two answers are > 0.01 (normalized) apart, judge the factor-F answer and keep whichever
#    accepted answer has the higher judge confidence (tie: the zoom answer).
#
# The core model must be Qwen3_5_VLLM_OAI_Model: the judge calls its OpenAI-compatible endpoint directly.


_JUDGE_SYSTEM_TEXT = "You are a helpful assistant that inspects GUI screenshots."

# Judge prompt: evidence first, short two-step reasoning, explicit name-matching and open-menu rules.
_JUDGE_TEXT = (
    "Image 1 is a GUI screenshot. A red circle marks a candidate click point. Image 2 is a close-up of the "
    "same screenshot around the red circle.\n"
    "Instruction: \"{instruction}\"\n"
    "Decide whether a left click at the center of the red circle carries out this instruction.\n"
    "Step 1: describe what is at the center of the circle in Image 2 (visible text copied exactly or \"no "
    "text\", icon picture, element type, containing panel).\n"
    "Step 2: decide whether that element is what the instruction asks for.\n"
    "Use only what is visible in the images. Do not rely on a remembered default layout or icon order of the "
    "application: toolbars and panels differ between versions, themes and user settings, so read the screen "
    "instead. Visible evidence is: text on or next to the element, a tooltip, the icon picture itself, and the "
    "name of the panel, tab, menu or dialog that contains it.\n"
    "Matching names: the same command under a translated name (for example a Chinese UI label) or an obvious "
    "synonym matches. A different command whose name only overlaps (a more specific or more general variant, a "
    "sibling tool in the same group, the opposite action) does not match.\n"
    "Be brief: a few sentences per step are enough. Decide once from the visible evidence; do not go back and "
    "forth.\n"
    "Check before you decide: if a menu, dropdown, list or dialog is open and shows the target item itself, the "
    "target is that item; a click on the menu title or button that opened it does not carry out the instruction.\n"
    "After your reasoning, answer with only a JSON object {{\"correct\": true or false, \"confidence\": p}}, "
    "where confidence p (0 to 1) is the probability that the marked point is correct. "
    "Output nothing after the JSON object."
)

_ROWS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_OBJ_RE = re.compile(r"\{[^{}]*\}")
_MARK = (255, 0, 0)


def _as_bool(v):
    """true/false, 1/0, "yes"/"no", "true"/"false" -> bool; anything else -> None."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        t = v.strip().lower()
        if t in ("true", "yes", "1"):
            return True
        if t in ("false", "no", "0"):
            return False
    return None


def _data_url(image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def thinking_enabled(core_model):
    ctk = core_model.generation_kwargs.get("chat_template_kwargs") or {}
    return bool(ctk.get("enable_thinking", False))


def _draw_marker(image, x, y, radius):
    """Hollow red circle with a crosshair outside it, so the element under the point stays visible."""
    img = image.copy()
    d = ImageDraw.Draw(img)
    r = max(6, round(radius))
    w = max(2, round(r / 5))
    d.ellipse((x - r, y - r, x + r, y + r), outline=_MARK, width=w)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        d.line((x + dx * r, y + dy * r, x + dx * 1.8 * r, y + dy * 1.8 * r), fill=_MARK, width=w)
    return img


def _crop_box(W, H, p, f):
    """(W, H) / f window centered at the normalized point p, shifted to stay inside the image."""
    cw, ch = W / f, H / f
    l = round(min(max(p[0] * W - cw / 2, 0), W - cw)); t = round(min(max(p[1] * H - ch / 2, 0), H - ch))
    return (l, t, l + round(cw), t + round(ch))


class CascadeJudgeAgent:
    def __init__(self, core_model, zoom_factor: float = 4, grid: int = 3, overlap: float = 0.15,
                 region_zoom: float = 0.0, judge_zoom: float = 3.0, judge_max_tokens: int = 8192,
                 describe_rescue: bool = True, describe_overview_mp: float = 4.0, multiscale_gate: float = 2.0,
                 gate_on_reject: bool = True):
        """
        grid: the search splits the image into grid x grid regions.
        overlap: each region is enlarged by this fraction of its size (half on each side, shifted to stay
            inside the image), so an element on a region border is whole in at least one region.
        region_zoom: a region crop is resized by this factor before grounding; 0 = resize it to the size of
            the full image (zoom = grid / (1 + overlap)).
        judge_zoom: the judge's close-up is a (W/judge_zoom, H/judge_zoom) window around the candidate,
            resized to (W, H).
        """
        assert 2 <= grid <= len(_ROWS), f"grid must be in [2, {len(_ROWS)}]."
        assert 0 <= overlap < 1, "overlap must be in [0, 1)."
        assert region_zoom == 0 or region_zoom > 0, "region_zoom must be 0 (fit) or > 0."
        assert judge_zoom >= 1, "judge_zoom must be >= 1."
        for attr in ("endpoint_url", "api_key", "served_model_name", "generation_kwargs"):
            assert hasattr(core_model, attr), \
                f"CascadeJudgeAgent needs an OpenAI-endpoint core model (Qwen3_5_VLLM_OAI_Model); missing `{attr}`."
        self.core_model = core_model
        self.zoom_agent = ZoominAgent(core_model, zoom_factor=zoom_factor)
        self.describe_rescue = bool(describe_rescue)
        self.describe_overview_mp = describe_overview_mp
        self.multiscale_gates = [float(multiscale_gate)] if multiscale_gate else []  # 0 = off
        self.gate_on_reject = bool(gate_on_reject)
        self.zoom_factor = zoom_factor
        self.grid = grid
        self.overlap = overlap
        self.region_zoom = region_zoom
        self.judge_zoom = judge_zoom
        self.judge_max_tokens = judge_max_tokens

    def set_generation_config(self, **kwargs):
        self.core_model.set_generation_config(**kwargs)

    # ---------- judge ----------
    def _judge_images(self, image, point):
        W, H = image.size
        x, y = point[0] * W, point[1] * H
        full = _draw_marker(image, x, y, 0.008 * min(W, H))
        cw, ch = W / self.judge_zoom, H / self.judge_zoom
        left = round(min(max(x - cw / 2, 0), W - cw))
        top = round(min(max(y - ch / 2, 0), H - ch))
        crop = image.crop((left, top, left + round(cw), top + round(ch))).resize((W, H), Image.LANCZOS)
        sx, sy = W / round(cw), H / round(ch)
        close = _draw_marker(crop, (x - left) * sx, (y - top) * sy, 0.012 * min(W, H))
        return full, close

    def _parse_judge(self, content):
        """Returns (correct: bool or None, confidence: float or None)."""
        think_end = content.rfind("</think>")
        if think_end < 0 and thinking_enabled(self.core_model):
            return None, None  # thinking cut off by max_tokens: no answer
        answer = content[think_end + len("</think>"):] if think_end >= 0 else content
        for m in reversed(list(_OBJ_RE.finditer(answer))):
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            correct = _as_bool(obj.get("correct"))
            try:
                conf = float(obj.get("confidence"))
                conf = min(max(conf, 0.0), 1.0) if math.isfinite(conf) else None
            except (TypeError, ValueError):
                conf = None
            if correct is None and conf is None:
                continue
            if correct is None:
                correct = conf >= 0.5
            if conf is None:
                conf = 1.0 if correct else 0.0
            return correct, conf
        return None, None

    def _judge(self, instruction, image, point):
        full, close = self._judge_images(image, point)
        messages = get_qwen3_5_prompt_msg(full, _JUDGE_TEXT.format(instruction=instruction))
        messages[0]["content"][0]["text"] = _JUDGE_SYSTEM_TEXT
        user = messages[1]["content"]
        user.insert(1, {"type": "image_url", "image_url": {"url": _data_url(close)}})
        core = self.core_model
        payload_kwargs = copy.deepcopy(core.generation_kwargs)
        if self.judge_max_tokens:
            payload_kwargs["max_tokens"] = self.judge_max_tokens
        out = {}
        try:
            result = call_llm(endpoint_url=core.endpoint_url, api_key=core.api_key,
                              served_model_name=core.served_model_name, messages=messages,
                              payload_kwargs=payload_kwargs, retry_limit=core.retry_limit,
                              sleep_between_retries=core.sleep_between_retries, timeout=core.timeout)
            content = (result["choices"][0].get("message") or {}).get("content") or ""
            out["raw_response"] = content
            out["finish_reason"] = result["choices"][0].get("finish_reason")
            out["usage"] = result.get("usage")
            out["correct"], out["confidence"] = self._parse_judge(content)
        except Exception as e:
            print(f"CascadeJudgeAgent judge call failed: {e}")
            out["raw_response"] = f"ERROR in judge: {e}"
            out["correct"], out["confidence"] = None, None
        out["accepted"] = out["correct"] is True
        return out

    # ---------- search ----------
    def _regions(self, W, H):
        """grid x grid regions, each enlarged by `overlap` and shifted inside the image: [(id, (l, t, r, b))]."""
        n = self.grid
        rw, rh = W / n * (1 + self.overlap), H / n * (1 + self.overlap)
        regions = []
        for r in range(n):
            for c in range(n):
                cx, cy = (c + 0.5) * W / n, (r + 0.5) * H / n
                left = round(min(max(cx - rw / 2, 0), W - rw))
                top = round(min(max(cy - rh / 2, 0), H - rh))
                regions.append((f"{_ROWS[r]}{c + 1}", (left, top, left + round(rw), top + round(rh))))
        return regions

    def _ground_crop(self, instruction, image, box, size=None):
        """Ground on the crop `box` of `image`, resized to `size` (default: the full image size). Returns
        (core result, point mapped back to the full image or None)."""
        W, H = image.size
        crop = image.crop(box)
        res = self.core_model.ground_only_positive(instruction=instruction, image=crop.resize(size or (W, H), Image.LANCZOS))
        if res.get("point") is None:
            return res, None
        return res, [(box[0] + res["point"][0] * crop.width) / W, (box[1] + res["point"][1] * crop.height) / H]

    def _search(self, instruction, image):
        W, H = image.size
        cands = []
        for rid, box in self._regions(W, H):
            size = None
            if self.region_zoom:
                cw, ch = box[2] - box[0], box[3] - box[1]
                size = (max(1, round(cw * self.region_zoom)), max(1, round(ch * self.region_zoom)))
            res, point = self._ground_crop(instruction, image, box, size)
            cand = {"source": rid, "region_box": list(box), "point": point, "raw_response": res["raw_response"]}
            if point is not None:
                cand["judge"] = self._judge(instruction, image, point)
            cands.append(cand)
        return cands

    # ---------- main ----------
    # image is the path to the image file, or a PIL Image
    def ground_only_positive(self, instruction, image):
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        assert isinstance(image, Image.Image), "Invalid input image."
        try:
            return self._ground(instruction, image)
        except Exception as e:
            # A bug or bad output in one sample must not abort the whole run: fall back to plain zoom-in
            print(f"CascadeJudgeAgent failed, falling back to the zoom-in agent: {e!r}")
            fallback = self.zoom_agent.ground_only_positive(instruction=instruction, image=image)
            fallback["cascade_fallback"] = True
            fallback["cascade_error"] = repr(e)
            return fallback

    def _ground(self, instruction, image):
        W, H = image.size
        zoom = self.zoom_agent.ground_only_positive(instruction=instruction, image=image)
        zoom_cand = {"source": "zoom", "point": zoom["point"]}
        if zoom["point"] is not None:
            zoom_cand["judge"] = self._judge(instruction, image, zoom["point"])
        zoom_ok = zoom_cand.get("judge", {}).get("accepted", False)

        steps = zoom.get("steps") or []
        p1 = steps[0].get("point") if steps else None
        regions = self._search(instruction, image) if not zoom_ok else []
        if self.gate_on_reject and not zoom_ok and p1 is not None:
            for f in self.multiscale_gates:
                box = _crop_box(W, H, p1, f)
                res, point = self._ground_crop(instruction, image, box)
                gc = {"source": f"reject_f{f:g}", "point": point, "box": list(box), "raw_response": res.get("raw_response")}
                if point is not None:
                    gc["judge"] = self._judge(instruction, image, point)
                regions.append(gc)

        rescue_cand = None
        if self.describe_rescue and not zoom_ok and zoom["point"] is not None and zoom.get("crop_box"):
            box = tuple(zoom["crop_box"])
            zoomed = image.crop(box).resize((W, H), Image.LANCZOS)
            res = ground_describe(self.core_model, instruction, image, zoomed, box, W / (box[2] - box[0]),
                                  self.describe_overview_mp)
            rescue_cand = {"source": "describe", "point": None, "description": res.get("description"),
                           "raw_response": res.get("raw_response"), "box": list(box)}
            if res["point"] is not None:
                rescue_cand["point"] = [(box[0] + res["point"][0] * (box[2] - box[0])) / W,
                                        (box[1] + res["point"][1] * (box[3] - box[1])) / H]
                d = math.hypot((rescue_cand["point"][0] - zoom["point"][0]) * W,
                               (rescue_cand["point"][1] - zoom["point"][1]) * H) / math.hypot(W, H)
                rescue_cand["dist_to_zoom"] = d
                if d > 0.01:
                    rescue_cand["judge"] = self._judge(instruction, image, rescue_cand["point"])

        # The pass-1 click's region gets the tie-break right after the zoom answer
        pass1_rid = None
        if p1 is not None:
            px, py = p1
            pass1_rid = f"{_ROWS[min(max(int(py * self.grid), 0), self.grid - 1)]}" \
                        f"{min(max(int(px * self.grid), 0), self.grid - 1) + 1}"

        def pick(cands):
            accepted = [(i, c) for i, c in enumerate(cands)
                        if c["point"] is not None and c.get("judge", {}).get("accepted")]
            if not accepted:
                return None
            def key(ic):
                i, c = ic
                prio = 0 if c["source"] == "zoom" else 1 if c["source"] == pass1_rid else 2
                return (-(c["judge"]["confidence"] or 0.0), prio, i)
            return min(accepted, key=key)[1]

        chosen = zoom_cand if zoom_ok else pick([zoom_cand] + regions)
        if chosen is None:
            # Nothing accepted: keep the zoom answer (or, without one, the first region click)
            chosen = zoom_cand if zoom["point"] is not None else next(
                (c for c in regions if c["point"] is not None), zoom_cand)
            decision = "none_accepted"
        else:
            decision = "zoom_accepted" if zoom_ok else ("search_" + ("zoom" if chosen is zoom_cand else "region"))
        if rescue_cand is not None and rescue_cand.get("judge", {}).get("accepted"):
            chosen, decision = rescue_cand, "describe_rescue"

        ms_cands = []
        if self.multiscale_gates and zoom_ok and p1 is not None and chosen is zoom_cand:
            best_conf = (zoom_cand.get("judge", {}).get("confidence") or 0.0)
            for f in self.multiscale_gates:
                box = _crop_box(W, H, p1, f)
                res, point = self._ground_crop(instruction, image, box)
                ms_cand = {"source": f"zoom_f{f:g}", "point": point, "box": list(box), "raw_response": res.get("raw_response")}
                ms_cands.append(ms_cand)
                if point is None:
                    continue
                d = math.hypot(point[0] - zoom["point"][0], point[1] - zoom["point"][1])
                ms_cand["dist_to_zoom"] = d
                if d <= 0.01:
                    continue
                # reuse the verdict of an earlier gate answer at the same spot
                same = [c for c in ms_cands[:-1] if c.get("judge") and c.get("point") and
                        math.hypot(c["point"][0] - point[0], c["point"][1] - point[1]) <= 0.01]
                ms_cand["judge"] = dict(same[0]["judge"], reused=True) if same else self._judge(instruction, image, point)
                jm = ms_cand["judge"]
                if jm.get("accepted") and (jm.get("confidence") or 0.0) > best_conf:
                    chosen, decision, best_conf = ms_cand, "multiscale_gate", (jm.get("confidence") or 0.0)

        return {
            "result": "positive",
            "format": "x1y1x2y2",
            "raw_response": zoom["raw_response"] if chosen is zoom_cand else chosen.get("raw_response"),
            "bbox": None,
            "point": chosen["point"],
            "zoom_factor": self.zoom_factor,
            "cascade": {
                "grid": self.grid, "overlap": self.overlap, "region_zoom": self.region_zoom,
                "judge_zoom": self.judge_zoom, "decision": decision, "searched": not zoom_ok,
                "chosen": chosen["source"], "pass1_region": pass1_rid, "describe_rescue": self.describe_rescue,
            },
            "candidates": [zoom_cand] + regions + ([rescue_cand] if rescue_cand is not None else []) + ms_cands,
            "steps": steps,
        }

    def ground_allow_negative(self, instruction, image):
        raise NotImplementedError()


# ==============================================================================================================
# PairwiseJudge
# ==============================================================================================================
# Pairwise judge: the model compares two candidate clicks for one instruction (used by PairwiseRefineAgent and LeanAgent).
#
# compare(instruction, image, x) takes x = {"candidates": [{"source", "point", "judge"?}, ...]}; candidates[0] is the
# incumbent (the zoom / final answer). Modes:
#   pairwise         the incumbent vs the best other candidate (accepted by its logged judge -> confidence -> size of
#                    its cluster), as red circles labeled A / B on the screenshot plus a montage of labeled close-ups.
#                    Which one is A depends on a hash of the instruction, flipped by pair_swap.
#   pairwise_nomark  the same pair as two close-ups, each centered exactly on one candidate; nothing is drawn.
#   refine           re-ground on a (W, H) / refine_factor crop around candidates[0]; switch to the refined click only
#                    when both A / B orders of the marked comparison pick it.
#
# The core model must be Qwen3_5_VLLM_OAI_Model (the judge calls its endpoint directly). Each call sends
# 2 images: the vllm server needs --limit-mm-per-prompt.image >= 2.


_PAIR_TEXT = (
    "Image 1 is a GUI screenshot with two candidate click points, marked by red circles labeled A and B. "
    "Image 2 shows a close-up around each, labeled A and B.\n"
    "Instruction: \"{instruction}\"\n"
    "Which candidate, A or B, is on the UI element that carries out this instruction? Compare them carefully.\n"
    "After your reasoning, answer with only a JSON object {{\"choice\": \"A\" or \"B\"}}. Output nothing after it."
)

# pairwise without markers: two close-ups of the screenshot, each centered exactly on one candidate click
# (padded beyond the screen edge so the click stays at the center); nothing is drawn on the images.
_PAIR_NOMARK_TEXT = (
    "Image 1 and Image 2 are two close-up views of the same GUI screenshot. Each image is centered exactly on a "
    "candidate click point: the candidate is the UI element at the exact center of the image. Nothing is drawn on "
    "the images.\n"
    "Instruction: \"{instruction}\"\n"
    "Which candidate, 1 or 2, has the UI element that carries out this instruction at its center? Compare them "
    "carefully.\n"
    "After your reasoning, answer with only a JSON object {{\"choice\": \"1\" or \"2\"}}. Output nothing after it."
)


def _center_views(image, points, frac=1 / 3, scale=1.5):
    """One close-up per point: a (W*frac, H*frac) window centered exactly on the point (black outside the screen),
    enlarged by `scale`. No markers."""
    W, H = image.size
    cw, ch = W * frac, H * frac
    out = []
    for x, y in points:
        px, py = x * W, y * H
        box = (round(px - cw / 2), round(py - ch / 2), round(px + cw / 2), round(py + ch / 2))
        out.append(image.crop(box).resize((max(1, round(cw * scale)), max(1, round(ch * scale))), Image.LANCZOS))
    return out


def _font(size):
    try:
        return ImageFont.load_default(size=max(10, int(size)))
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _mark(draw, x, y, r, label=None):
    w = max(2, round(r / 5))
    draw.ellipse((x - r, y - r, x + r, y + r), outline=_MARK, width=w)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        draw.line((x + dx * r, y + dy * r, x + dx * 1.8 * r, y + dy * 1.8 * r), fill=_MARK, width=w)
    if label is not None:
        f = _font(2.2 * r)
        tx, ty = x + 1.3 * r, y - 3.2 * r
        box = draw.textbbox((tx, ty), str(label), font=f)
        draw.rectangle((box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3), fill=(255, 255, 255), outline=_MARK)
        draw.text((tx, ty), str(label), fill=_MARK, font=f)


def _numbered_views(image, points, labels):
    """Image 1: the screenshot with labeled markers. Image 2: a near-square montage of 2x close-ups, one tile
    per candidate, each with its marker and label; both are the size of the screenshot."""
    W, H = image.size
    full = image.copy()
    d = ImageDraw.Draw(full)
    r = max(6, 0.008 * min(W, H))
    for (x, y), lab in zip(points, labels):
        _mark(d, x * W, y * H, r, lab)
    k = len(points)
    cols = math.ceil(math.sqrt(k))
    rows = math.ceil(k / cols)
    tw, th = W // cols, H // rows
    montage = Image.new("RGB", (W, H), (40, 40, 40))
    md = ImageDraw.Draw(montage)
    for i, ((x, y), lab) in enumerate(zip(points, labels)):
        cw, ch = tw / 2, th / 2  # 2x close-up
        px, py = x * W, y * H
        left = min(max(px - cw / 2, 0), W - cw)
        top = min(max(py - ch / 2, 0), H - ch)
        tile = image.crop((round(left), round(top), round(left + cw), round(top + ch))).resize((tw - 4, th - 4), Image.LANCZOS)
        td = ImageDraw.Draw(tile)
        _mark(td, (px - left) * (tw - 4) / cw, (py - top) * (th - 4) / ch, max(6, 0.012 * min(W, H)))
        f = _font(0.06 * min(tw, th))
        td.rectangle((0, 0, 0.12 * min(tw, th) + 10, 0.08 * min(tw, th) + 10), fill=(255, 255, 255))
        td.text((5, 2), str(lab), fill=_MARK, font=f)
        ox, oy = (i % cols) * tw + 2, (i // cols) * th + 2
        montage.paste(tile, (ox, oy))
        md.rectangle((ox - 2, oy - 2, ox + tw - 2, oy + th - 2), outline=(255, 255, 255), width=2)
    return full, montage


class PairwiseJudge:
    def __init__(self, core_model, mode: str = "pairwise", max_tokens: int = 8192, dedup_frac: float = 0.01,
                 pair_swap: bool = False, refine_factor: float = 8.0):
        assert mode in ("pairwise", "pairwise_nomark", "refine"), f"unknown pairwise judge mode {mode}"
        self.core_model = core_model
        self.mode = mode
        self.max_tokens = max_tokens
        self.dedup_frac = dedup_frac
        self.pair_swap = bool(pair_swap)  # flip which candidate is labeled A (position-bias control)
        self.refine_factor = float(refine_factor)

    # ---------- model calls ----------
    def _call(self, images, text):
        messages = get_qwen3_5_prompt_msg(images[0], text)
        messages[0]["content"][0]["text"] = _JUDGE_SYSTEM_TEXT
        for im in images[1:]:
            messages[1]["content"].insert(len(messages[1]["content"]) - 1,
                                          {"type": "image_url", "image_url": {"url": _data_url(im)}})
        core = self.core_model
        kw = copy.deepcopy(core.generation_kwargs)
        kw["max_tokens"] = self.max_tokens
        res = call_llm(endpoint_url=core.endpoint_url, api_key=core.api_key,
                       served_model_name=core.served_model_name, messages=messages, payload_kwargs=kw,
                       retry_limit=core.retry_limit, sleep_between_retries=core.sleep_between_retries,
                       timeout=core.timeout)
        content = (res["choices"][0].get("message") or {}).get("content") or ""
        return content, res["choices"][0].get("finish_reason")

    def _answer_obj(self, content):
        think_end = content.rfind("</think>")
        if think_end < 0 and thinking_enabled(self.core_model):
            return None
        ans = content[think_end + len("</think>"):] if think_end >= 0 else content
        for m in reversed(list(_OBJ_RE.finditer(ans))):
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
        return None

    def _distinct(self, cands, W, H):
        """Cluster candidate points closer than dedup_frac of the diagonal; keep the first (incumbent first)."""
        r = self.dedup_frac * math.hypot(W, H)
        reps = []  # (index of representative, [member indices])
        for i, c in enumerate(cands):
            if c["point"] is None:
                continue
            for rep in reps:
                p, q = cands[rep[0]]["point"], c["point"]
                if math.hypot((p[0] - q[0]) * W, (p[1] - q[1]) * H) <= r:
                    rep[1].append(i)
                    break
            else:
                reps.append((i, [i]))
        return reps

    # ---------- selection ----------
    def compare(self, instruction, image, x):
        """Returns (point, index of the chosen candidate, log)."""
        W, H = image.size
        cands = x["candidates"]
        log = {"mode": self.mode}

        if self.mode == "refine":
            p0 = cands[0]["point"]
            if p0 is None:
                log["decision"] = "no_incumbent"
                return None, 0, log
            f = self.refine_factor
            cw, ch_ = W / f, H / f
            l = round(min(max(p0[0] * W - cw / 2, 0), W - cw)); t = round(min(max(p0[1] * H - ch_ / 2, 0), H - ch_))
            box = (l, t, l + round(cw), t + round(ch_))
            crop = image.crop(box)
            res = self.core_model.ground_only_positive(instruction=instruction, image=crop.resize((W, H), Image.LANCZOS))
            q = None
            if res.get("point") is not None:
                q = [(box[0] + res["point"][0] * crop.width) / W, (box[1] + res["point"][1] * crop.height) / H]
            log.update(refine_point=q, refine_box=list(box), refine_raw=res.get("raw_response"))
            if q is None:
                log["decision"] = "refine_none"
                return p0, 0, log
            if math.hypot((q[0] - p0[0]) * W, (q[1] - p0[1]) * H) <= self.dedup_frac * math.hypot(W, H):
                log["decision"] = "refine_same"
                return p0, 0, log
            picks = []
            for order in (0, 1):
                pts, lab = ([p0, q], ("inc", "ref")) if order == 0 else ([q, p0], ("ref", "inc"))
                full, montage = _numbered_views(image, pts, ["A", "B"])
                content, fr = self._call([full, montage], _PAIR_TEXT.format(instruction=instruction))
                c = str((self._answer_obj(content) or {}).get("choice", "")).strip().upper()[:1]
                picks.append(None if c not in ("A", "B") else lab[0] if c == "A" else lab[1])
            log["picks"] = picks
            if picks == ["ref", "ref"]:
                log["decision"] = "refined"
                return q, 0, log
            log["decision"] = "kept"
            return p0, 0, log

        # pairwise: incumbent vs best other candidate by its logged judge (accepted -> confidence), else most agreed-with
        reps = self._distinct(cands, W, H)
        log["distinct"] = [{"rep": i, "members": m} for i, m in reps]
        rep_of = {m: i for i, ms in reps for m in ms}
        others = [i for i in range(1, len(cands)) if cands[i]["point"] is not None and rep_of.get(i) != rep_of.get(0)]
        if cands[0]["point"] is None or not others:
            log["decision"] = "no_alternative"
            return cands[0]["point"], 0, log
        size = {i: len(ms) for i, ms in reps}
        lj = lambda i: cands[i].get("judge") or {}
        best = max(others, key=lambda i: (bool(lj(i).get("accepted")), lj(i).get("confidence") or 0.0,
                                          size.get(rep_of.get(i), 1), -i))
        seed = int(hashlib.md5(instruction.encode()).hexdigest(), 16)
        zoom_is_a = (seed % 2 == 0) != self.pair_swap
        pa, pb = (0, best) if zoom_is_a else (best, 0)
        if self.mode == "pairwise_nomark":
            va, vb = _center_views(image, [cands[pa]["point"], cands[pb]["point"]])
            content, fr = self._call([va, vb], _PAIR_NOMARK_TEXT.format(instruction=instruction))
            obj = self._answer_obj(content) or {}
            ch = {"1": "A", "2": "B"}.get(str(obj.get("choice", "")).strip()[:1], "")
        else:
            full, montage = _numbered_views(image, [cands[pa]["point"], cands[pb]["point"]], ["A", "B"])
            content, fr = self._call([full, montage], _PAIR_TEXT.format(instruction=instruction))
            obj = self._answer_obj(content) or {}
            ch = str(obj.get("choice", "")).strip().upper()[:1]
        log.update(raw_response=content, finish_reason=fr, a=pa, b=pb, region=best, choice=ch or None)
        if ch in ("A", "B"):
            pick = pa if ch == "A" else pb
            log["decision"] = "picked_" + ("zoom" if pick == 0 else "region")
            return cands[pick]["point"], pick, log
        log["decision"] = "unparsed"
        return cands[0]["point"], 0, log


# ==============================================================================================================
# PairwiseRefineAgent
# ==============================================================================================================
# Pairwise check + refine (PairwiseRefineAgent) on top of the cascade, for one sample in one pass.
#
#   1. cascade (CascadeJudgeAgent): pass 1 + zoom-in, the model judges its zoom answer; on reject a region search
#      and a describe rescue; on accept a factor-2 gate.
#   2. pairwise check: when the cascade decided "zoom_accepted" or "search_region" and has a distinct alternative,
#      the model compares the zoom answer with the best region answer (markers A / B), in both label orders.
#      The pick is used only when both orders pick the same candidate.
#   3. refine: re-ground on a (W, H) / refine_factor crop around the current click; switch to the refined click only
#      when both A / B orders of the same comparison prefer it.
#
# Stage 2's second call is skipped when the first one already rules the switch out; the result is the same.


_PAIRWISE_DECISIONS = ("search_region", "zoom_accepted")


class PairwiseRefineAgent:
    def __init__(self, core_model, cascade, max_tokens: int = 8192, refine_factor: float = 8.0):
        self.core_model = core_model
        self.cascade = cascade
        mk = lambda **kw: PairwiseJudge(core_model, max_tokens=max_tokens, **kw)
        self.pair = [mk(mode="pairwise", pair_swap=False), mk(mode="pairwise", pair_swap=True)]
        self.refine = mk(mode="refine", refine_factor=refine_factor)

    def set_generation_config(self, **kwargs):
        self.core_model.set_generation_config(**kwargs)

    def _pairwise(self, instruction, image, x):
        """Returns (point, log); point is None when the cascade answer stays."""
        log = {"used": False}
        if not x.get("candidates") or (x.get("cascade") or {}).get("decision") not in _PAIRWISE_DECISIONS:
            log["skipped"] = "not_eligible"
            return None, log
        runs = []
        for sel in self.pair:
            try:
                p, idx, lg = sel.compare(instruction, image, x)
            except Exception as e:
                runs.append({"error": repr(e)})
                break
            runs.append({"decision": lg.get("decision"), "chosen_index": idx, "a": lg.get("a"), "b": lg.get("b"),
                         "choice": lg.get("choice"), "raw_response": lg.get("raw_response")})
            if not str(lg.get("decision", "")).startswith("picked"):
                break
        log["orders"] = runs
        if len(runs) == 2 and all(str(r.get("decision", "")).startswith("picked") for r in runs) \
                and runs[0]["chosen_index"] == runs[1]["chosen_index"]:
            log["used"] = True
            return x["candidates"][runs[0]["chosen_index"]]["point"], log
        return None, log

    def _refine(self, instruction, image, p0):
        try:
            q, _, lg = self.refine.compare(instruction, image, {"candidates": [{"source": "final", "point": p0}]})
        except Exception as e:
            return p0, {"error": repr(e)}
        return q, {k: lg.get(k) for k in ("decision", "refine_point", "refine_box", "picks")}

    # image: path, or PIL image (from PrescaleAgent)
    def ground_only_positive(self, instruction, image):
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        x = self.cascade.ground_only_positive(instruction=instruction, image=image)
        cascade_point = x.get("point")
        p, pair_log = self._pairwise(instruction, image, x)
        point = p if pair_log["used"] else cascade_point
        refine_log = {"decision": "no_incumbent"}
        if point is not None:
            point, refine_log = self._refine(instruction, image, point)
        x["point"] = point
        x["tier4"] = {"cascade_point": cascade_point, "pairwise": pair_log, "refine": refine_log}
        return x

    def ground_allow_negative(self, instruction, image):
        raise NotImplementedError()


# ==============================================================================================================
# ViewVoteAgent
# ==============================================================================================================
# Conditional multi-view vote. Run the pipeline at the base prescale; when the agent itself is unsure (the cascade did
# not accept the zoom answer, or the judge accepted it with confidence < conf_t), run the same pipeline at the other
# prescales and take the plurality of the clicks (radius in normalized units; tie -> own answer).
# Uses only the agent's own outputs; never a score or ground truth.


def _zoom_conf(x):
    for c in x.get("candidates") or []:
        if c.get("source") == "zoom":
            j = c.get("judge") or {}
            if isinstance(j, str):
                j = json.loads(j)
            return float(j.get("confidence") or 0.0)
    return 0.0


class ViewVoteAgent:
    def __init__(self, base, inner, alt_prescales=(1.4, 1.6), max_mp=8.4, conf_t=0.9, radius=0.01):
        self.base = base
        self.alts = [PrescaleAgent(core_model=inner, prescale=s, max_mp=max_mp) for s in alt_prescales]
        self.alt_prescales = list(alt_prescales)
        self.conf_t, self.radius = float(conf_t), float(radius)

    def set_generation_config(self, **kwargs):
        self.base.set_generation_config(**kwargs)

    def ground_only_positive(self, instruction, image):
        x = self.base.ground_only_positive(instruction=instruction, image=image)
        dec = (x.get("cascade") or {}).get("decision")
        conf = _zoom_conf(x)
        trig = dec != "zoom_accepted" or conf < self.conf_t
        log = {"triggered": trig, "decision": dec, "zoom_conf": conf, "base_point": x.get("point")}
        if trig and x.get("point") is not None:
            pts = [x["point"]]
            for a in self.alts:
                try:
                    pts.append(a.ground_only_positive(instruction=instruction, image=image).get("point"))
                except Exception as e:  # a failed view just does not vote
                    print(f"ViewVoteAgent: view failed: {e!r}")
                    pts.append(None)
            valid = [(k, p) for k, p in enumerate(pts) if p is not None]
            sup = lambda p: sum(1 for _, q in valid if math.dist(p, q) <= self.radius)
            k, p = max(valid, key=lambda kp: (sup(kp[1]), -kp[0]))
            log.update(view_prescales=self.alt_prescales, view_points=pts, chosen_view=k)
            x["point"] = p
        x["viewvote"] = log
        return x

    def ground_allow_negative(self, instruction, image):
        raise NotImplementedError()


# ==============================================================================================================
# LeanAgent
# ==============================================================================================================
# Lean agent: resolve the disagreement between pass 1 and the zoom answer with a small pairwise judge panel; optionally
# a few extra cheap pass-1 clicks for recall.
#   1. the wrapped pipeline (PrescaleAgent(ZoominAgent), or ViewVoteAgent(PrescaleAgent(PairwiseRefineAgent)) in tier 4) gives
#      the answer to check ("zoom") and its pass-1 click.
#   2. optional extra pass-1 clicks on the full screenshot at other prescales (1 call each, no zoom).
#   3. candidates = zoom answer + pass-1 click + extra pass-1 clicks, clustered at `radius` of the diagonal.
#      If every candidate falls in the zoom answer's cluster: done.
#   4. otherwise the zoom answer meets each alternative cluster (largest support first, at most `max_alt`) in a
#      pairwise judge panel; the alternative wins only when >= `need` of the judges pick it.
#      Default panel: one marked judge (A / B circles) + one unmarked judge (two centered close-ups, labels in the
#      opposite order), need 2 = both agree. Decorrelates marker and position bias.
# Uses only the agent's own outputs; never a score or ground truth.


class LeanAgent:
    def __init__(self, base, core_model, prescale=1.5, max_mp=8.4, extra_prescales=(1.0, 2.0),
                 judges="pairwise:False,pairwise_nomark:True", need=0, radius=0.01, max_alt=2, max_tokens=8192):
        self.base = base                  # the wrapped pipeline
        self.core = core_model            # raw grounding model (extra pass-1 clicks)
        self.prescale, self.max_mp, self.radius = float(prescale), float(max_mp or 0), float(radius)
        self.extra = [float(s) for s in extra_prescales]
        self.max_alt = int(max_alt)
        self.judges = []
        for spec in judges.split(","):
            mode, swap = spec.split(":")
            self.judges.append((spec, PairwiseJudge(core_model=core_model, mode=mode, max_tokens=max_tokens,
                                                    pair_swap=swap.lower() in ("1", "true", "yes"))))
        self.need = int(need) if int(need or 0) > 0 else len(self.judges)

    def set_generation_config(self, **kwargs):
        self.base.set_generation_config(**kwargs)

    def _scale(self, w, h, s):
        return 1.0 if (self.max_mp and w * h / 1e6 >= self.max_mp) else s

    def ground_only_positive(self, instruction, image):
        out = self.base.ground_only_positive(instruction=instruction, image=image)
        z = out.get("point")
        log = {"calls": 2}
        if z is None:
            out["lean"] = dict(log, decision="no_zoom_point")
            return out
        img = Image.open(image).convert('RGB') if isinstance(image, str) else image
        W0, H0 = img.size
        s0 = self._scale(W0, H0, self.prescale)
        view = img.resize((round(W0 * s0), round(H0 * s0)), Image.LANCZOS) if s0 != 1 else img
        W, H = view.size
        steps = out.get("steps") or []
        p1 = steps[0].get("point") if steps and isinstance(steps[0], dict) else None
        cands = [("zoom", z)] + ([("pass1", p1)] if p1 is not None else [])
        done = {s0}
        for s in self.extra:
            se = self._scale(W0, H0, s)
            if se in done:
                continue
            done.add(se)
            im = img.resize((round(W0 * se), round(H0 * se)), Image.LANCZOS) if se != 1 else img
            try:
                r = self.core.ground_only_positive(instruction=instruction, image=im)
                log["calls"] += 1
                if r.get("point") is not None:
                    cands.append((f"pass1_ps{se:g}", r["point"]))
            except Exception as e:
                log.setdefault("errors", []).append(repr(e))
        rad = self.radius * math.hypot(W, H)
        dist = lambda p, q: math.hypot((p[0] - q[0]) * W, (p[1] - q[1]) * H)
        clusters = []  # [rep point, [sources]]
        for src, p in cands:
            for c in clusters:
                if dist(c[0], p) <= rad:
                    c[1].append(src)
                    break
            else:
                clusters.append([p, [src]])
        log["candidates"] = [{"source": s, "point": p} for s, p in cands]
        log["clusters"] = [{"point": c[0], "sources": c[1]} for c in clusters]
        alts = sorted(clusters[1:], key=lambda c: -len(c[1]))[:self.max_alt]
        if not alts:
            out["lean"] = dict(log, decision="agree")
            return out
        cur, rounds = z, []
        for alt in alts:
            pair = {"candidates": [{"source": "zoom", "point": cur},
                                   {"source": "alt", "point": alt[0], "judge": {"accepted": True, "confidence": 1.0}}]}
            votes = []
            for spec, sel in self.judges:
                try:
                    _, idx, lg = sel.compare(instruction, view, pair)
                    votes.append({"judge": spec, "idx": idx, "choice": lg.get("choice")})
                    log["calls"] += 1
                except Exception as e:
                    votes.append({"judge": spec, "idx": None, "error": repr(e)})
                n_alt = sum(v["idx"] == 1 for v in votes)
                if n_alt >= self.need or n_alt + (len(self.judges) - len(votes)) < self.need:
                    break  # decided early: skip the remaining judges
            switch = sum(v["idx"] == 1 for v in votes) >= self.need
            rounds.append({"alt": alt[0], "sources": alt[1], "votes": votes, "switch": switch})
            if switch:
                cur = alt[0]
        log.update(rounds=rounds, decision="switched" if cur is not z else "kept")
        out = dict(out, point=cur, zoom_point=z)
        out["lean"] = log
        return out

    def ground_allow_negative(self, instruction, image):
        raise NotImplementedError()


# ==============================================================================================================
# SelfVerifyAgent: the tier-4 entry point
# ==============================================================================================================

class SelfVerifyAgent:
    def __init__(self, core_model):
        cascade = CascadeJudgeAgent(core_model=core_model)
        checked = PairwiseRefineAgent(core_model=core_model, cascade=cascade)
        prescaled = PrescaleAgent(core_model=checked)
        voted = ViewVoteAgent(base=prescaled, inner=checked)
        self.core_model = core_model
        self.agent = LeanAgent(base=voted, core_model=core_model)

    def set_generation_config(self, **kwargs):
        self.core_model.set_generation_config(**kwargs)

    # image: path, or PIL image
    def ground_only_positive(self, instruction, image):
        return self.agent.ground_only_positive(instruction=instruction, image=image)

    def ground_allow_negative(self, instruction, image):
        raise NotImplementedError()
