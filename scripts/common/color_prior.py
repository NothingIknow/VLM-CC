#!/usr/bin/env python3
"""Color-prior support: prompt construction and response parsing.

Shared by training and inference so both sides use the exact same prompts:
  - scripts/train/extract_priors.py     (prior extraction over the training cache)
  - scripts/train/build_train_dataset.py --use_color_prior
  - scripts/eval/direction_iteration.py  --use_color_prior

The cast-direction prompt is identical to the no-prior baseline except for the
inserted **Color priors** block and one matching reasoning step, so the prior
information is the only variable between the two setups.
"""

import re

# ---------------- prior extraction (pretrained VLM, no adapter) ---------------- #

PRIOR_EXTRACTION_PROMPT = """**Task** Look at the attached photograph and list objects whose inherent colors under neutral light are reliable, to serve as color reference anchors.
**Rules**
1. Ignore any color cast in the image. Use real-world priors about what colors these objects should be under neutral light.
2. Only list objects you are confident about, based on facts or conventions (e.g., standard signage colors, common materials such as asphalt, foliage, sky, skin, paper).
3. Do NOT include any judgment about the current illumination or white balance of this image.
4. List 2 to 6 objects.
**Answer format** Reply with one line per object, exactly in this format, and nothing else:
- object: <name> | location: <where in the image> | expected color: <color under neutral light> | reason: <short factual reason>"""

_LINE_RE = re.compile(
    r"object\s*:\s*(?P<object>[^|]+?)\s*\|\s*location\s*:\s*(?P<location>[^|]+?)\s*\|\s*"
    r"expected color\s*:\s*(?P<color>[^|]+?)\s*\|\s*reason\s*:\s*(?P<reason>.+)",
    re.IGNORECASE,
)
# fallback 1: "- car: black | location: ... | expected color: ... | reason: ..."
_LINE_RE_FALLBACK = re.compile(
    r"^-\s*(?P<object>[^:|]+?)\s*:\s*[^|]*\|\s*location\s*:\s*(?P<location>[^|]+?)\s*\|\s*"
    r"expected color\s*:\s*(?P<color>[^|]+?)\s*\|\s*reason\s*:\s*(?P<reason>.+)",
    re.IGNORECASE,
)
# fallback 2: "- tree | location: ... | expected color: ... | reason: ..." (missing "object:")
_LINE_RE_FALLBACK2 = re.compile(
    r"^-\s*(?P<object>[^:|]+?)\s*\|\s*location\s*:\s*(?P<location>[^|]+?)\s*\|\s*"
    r"expected color\s*:\s*(?P<color>[^|]+?)\s*\|\s*reason\s*:\s*(?P<reason>.+)",
    re.IGNORECASE,
)
# fallback 3: "- statue: sitting | expected color: ... | reason: ..." (unkeyed location)
_LINE_RE_FALLBACK3 = re.compile(
    r"^-\s*(?P<object>[^:|]+?)\s*:\s*(?P<location>[^|]+?)\s*\|\s*"
    r"expected color\s*:\s*(?P<color>[^|]+?)\s*\|\s*reason\s*:\s*(?P<reason>.+)",
    re.IGNORECASE,
)


def parse_priors(text: str) -> list:
    priors = []
    for line in text.splitlines():
        line = line.strip()
        m = (_LINE_RE.search(line) or _LINE_RE_FALLBACK.search(line)
             or _LINE_RE_FALLBACK2.search(line) or _LINE_RE_FALLBACK3.search(line))
        if m:
            priors.append({
                "object": m.group("object").strip(),
                "location": m.group("location").strip(),
                "expected_color": m.group("color").strip(),
                "reason": m.group("reason").strip(),
            })
    return priors[:6]


# ---------------- cast-direction prompt with a prior block ---------------- #

PROMPT_HEADER = ("**Task** Look at the attached image and decide which primary colour "
                 "channel-Red, Green, or Blue-dominates the illuminant.")

PROMPT_TAIL = """**Private reasoning steps**
1. **Locate neutral references** Mentally pick up to three regions that should be colour-neutral (e.g., grey concrete, white clouds, metal railings). Avoid vividly coloured or saturated areas, deep shadows, and highlights.
2. **Check the color priors** Compare each listed object's current appearance with its expected color under neutral light; a consistent deviation across objects indicates the residual illuminant colour.
3. **Compare channel strengths** For each selected region, judge the average R, G, B intensities and note which channel appears strongest.
4. **Aggregate** Combine evidence across the chosen regions and the color priors to identify the single channel with the consistently highest relative intensity.
5. **Think silently** Keep all deliberation internal; do **not** reveal your reasoning.

**Answer format** Reply with exactly one of the tokens below (including the period) and nothing else:
- Red.
- Green.
- Blue."""

NO_PRIOR_LINE = "- (no reliable color priors identified in this scene)"


def format_prior_block(priors: list) -> str:
    if priors:
        lines = [f"- {p['object']} ({p['location']}): expected {p['expected_color']} — {p['reason']}"
                 for p in priors[:6]]
    else:
        lines = [NO_PRIOR_LINE]
    return ("**Color priors** These objects were previously identified in this scene; "
            "under neutral light they should have the listed colors:\n" + "\n".join(lines))


def build_prior_prompt(priors: list, with_image_token: bool = True) -> str:
    prompt = f"{PROMPT_HEADER}\n{format_prior_block(priors)}\n{PROMPT_TAIL}"
    return ("<image>\n" + prompt) if with_image_token else prompt
