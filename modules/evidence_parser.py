"""
B. EvidenceParser -- goal-directed extraction of structured KG from evidence.

Strategy:
  - Table evidence: pass PNG table images to the VLM. Official LaTeX/table
    source files are not used for prediction.
  - Figure evidence: pass PNG figure images to the VLM.

Design rationale:
For Task 2 (two images/files):
  Both evidence items are processed in a single VLM call with clearly separated
  sections per evidence ID.
"""
from __future__ import annotations

import re as _re
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from backend import VLMBackend
    from config import AgentConfig
    from .planner import Plan


# ── Focus-type specific instructions ──────────────────────────────────────────

_TABLE_FOCUS: dict[str, str] = {
    "comparison": (
        "Focus on: identifying the rows/columns for each entity being compared, "
        "reading their exact numerical values, and noting any \\textbf{} or "
        "\\mathbf{} markup that marks best results."
    ),
    "metric_value": (
        "Focus on: locating the specific metric columns mentioned in the claim "
        "and reading their exact cell values."
    ),
    "numeric_fact": (
        "Focus on: extracting all numerical values with their units "
        "(%, GB, times, fold, etc.) and their associated row/column labels."
    ),
    "ranking": (
        "Focus on: identifying which rows/methods achieve the best or worst "
        "values. Look for \\textbf{} or \\best{} markup indicating top results "
        "and establish a clear rank order."
    ),
    "trend": (
        "Focus on: identifying whether values increase or decrease across rows "
        "or columns, and the direction of that change."
    ),
    "descriptive": (
        "Extract the full table structure: all column headers, all row labels, "
        "and the main data cells most likely related to the claim."
    ),
}

_FIGURE_FOCUS: dict[str, str] = {
    "comparison": (
        "Focus on: comparing the heights/positions of bars or curves for the "
        "entities mentioned in the claim. IMPORTANT: before reading values, "
        "explicitly identify each legend item's visual properties (line color, "
        "line style, marker shape) and confirm which visual element belongs to "
        "which label. Do not assume the legend label order matches the visual order."
    ),
    "metric_value": (
        "Focus on: reading specific y-axis values for the data points or bars "
        "relevant to the claim. First identify each legend item by its visual "
        "properties (color/style), then read the corresponding values."
    ),
    "numeric_fact": (
        "Focus on: reading exact numerical values from axis labels, annotations, "
        "or data-point markers. Cross-check axis direction and units carefully."
    ),
    "ranking": (
        "Focus on: determining the relative ordering of curves/bars and "
        "identifying which is highest/lowest. IMPORTANT: explicitly map each "
        "legend label to its visual element (line color/style) before comparing "
        "positions -- do not rely solely on legend label order."
    ),
    "trend": (
        "Focus on: the overall direction (increasing/decreasing/stable) of "
        "curves and any inflection points. IMPORTANT: for each curve, first "
        "identify its visual properties (color, line style) and match to its "
        "legend label, then describe its trend."
    ),
    "descriptive": (
        "Describe the overall content: axis labels and ranges, legend entries, "
        "and the general patterns or shapes shown. Map each legend label to its "
        "visual element (line color/style/marker)."
    ),
}

_VISUAL_MAPPING_FOCUS = {
    "comparison",
    "metric_value",
    "numeric_fact",
    "ranking",
    "trend",
}

_FIGURE_SUBTYPE_GUIDANCE = """\

Figure subtype checks (apply only when the figure matches the subtype):
- Multi-panel figures: identify the exact named/implied panel or side before
  reading values; do not mix observations from other panels.
- Heatmaps/correlation plots: identify the exact row entity and column entity,
  read the color legend direction, state positive vs negative sign, and check
  significance markers if present.
- Confusion matrices: identify actual/predicted axes, locate the target class
  row/column, and distinguish correct classification from misclassification.
- Line plots: identify the target curve by legend/color/marker, then check the
  claimed x-axis interval and start/end or local values within that interval.
- Bar/ranking plots: verify category order, legend/group mapping, and whether
  highest/lowest or ranking claims use the correct metric.
- Box/scatter plots: verify the target group, axis variable, median/center or
  distribution pattern, outliers, and significance annotations if relevant.
"""


# ── Prompt templates: LaTeX (text-only, no image) ─────────────────────────────

_TABLE_LATEX_PROMPT = """\
You are a precise data extraction assistant. Extract structured information \
from this LaTeX table to help verify the following claim.

Claim: "{claim}"

Extraction instruction: {focus_instruction}

LaTeX source:
{latex_content}

Respond in exactly this format:
HEADERS: <column headers, comma-separated>
ROW_LABELS: <row/method names, comma-separated>
RELEVANT_VALUES: <key cells as "RowLabel | Column | Value", one per line>
BOLD_CELLS: <cells marked with \\textbf or \\mathbf (best results), or "none">
KEY_OBSERVATIONS: <up to 3 concise observations directly relevant to the claim>"""

_TABLE_LATEX_PROMPT_TASK2 = """\
You are a precise data extraction assistant. Two LaTeX tables are provided \
below. The first is evidence_id_1 and the second is evidence_id_2. \
Extract structured information from both to help determine which supports \
the claim.

Claim: "{claim}"

Extraction instruction: {focus_instruction}

--- EVIDENCE_ID_1 ---
{latex_content_1}

--- EVIDENCE_ID_2 ---
{latex_content_2}

Respond in exactly this format:
--- EVIDENCE_ID_1 ---
HEADERS: <column headers>
ROW_LABELS: <row labels>
RELEVANT_VALUES: <key cells as "RowLabel | Column | Value", one per line>
BOLD_CELLS: <\\textbf/\\mathbf cells or "none">
KEY_OBSERVATIONS: <up to 3 observations>

--- EVIDENCE_ID_2 ---
HEADERS: <column headers>
ROW_LABELS: <row labels>
RELEVANT_VALUES: <key cells as "RowLabel | Column | Value", one per line>
BOLD_CELLS: <\\textbf/\\mathbf cells or "none">
KEY_OBSERVATIONS: <up to 3 observations>"""


# ── Prompt templates: PNG image (figure, or table fallback) ───────────────────

_FIGURE_PROMPT = """\
You are a precise figure analysis assistant. Extract structured information \
from this figure image to help verify the following claim.

Claim: "{claim}"

Extraction instruction: {focus_instruction}

IMPORTANT: Figures may have swapped legends, flipped axes, or swapped curves. \
Always verify each legend item's actual visual properties before reading values.

Respond in exactly this format:
X_AXIS: <label and approximate range>
Y_AXIS: <label and approximate range>
LEGEND: <legend entries, comma-separated>
LEGEND_MAPPING: <for each legend entry, describe its visual properties: "EntryName → color/line-style/marker-shape", one per line>
VISUAL_MAPPING: <legend/category/panel to visual element mapping; max 6 concise lines>
CLAIM_ENTITY_BINDINGS: <claim entity to visual element binding; max 4 concise lines>
RELEVANT_DATAPOINTS: <key values or ranges relevant to the claim, one per line; always state which legend item each value belongs to>
CLAIM_CRITICAL_READINGS: <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 concise lines>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
KEY_OBSERVATIONS: <up to 3 concise observations directly relevant to the claim>"""

_FIGURE_CLAIM_SUMMARY_PROMPT = """\
You are a precise figure evidence description assistant. Describe the visual \
evidence in this figure that is relevant to checking the following claim.

Claim: "{claim}"

Extraction instruction: {focus_instruction}

Use the caption and the visible figure content. Do not decide Supported or \
Refuted. Do not infer facts from the claim itself. If a value, trend, legend \
mapping, or comparison is unclear, explicitly say it is unclear.

Write a natural-language evidence note with these parts:
VISUAL_MAPPING: <legend/category/panel to visual element mapping; max 6 concise lines>
CLAIM_ENTITY_BINDINGS: <claim entity to visual element binding; max 4 concise lines>
Relevant visual elements: <entities, curves, bars, axes, legends, panels, or metrics relevant to the claim>
Observed evidence: <what the figure visibly shows about those elements, including directions, comparisons, trends, approximate values, and scope>
CLAIM_CRITICAL_READINGS: <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 concise lines>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
Unclear or missing evidence: <anything needed by the claim that is not visible or not clear>"""

_FIGURE_CLAIM_QA_PROMPT = """\
You are a precise figure question-answering assistant. First turn the claim \
into visual evidence questions, then answer those questions from the figure.

Claim: "{claim}"

Extraction instruction: {focus_instruction}

Use the caption and the visible figure content. Ask only questions whose \
answers should be visible in the figure. Focus on entities, metrics, trend \
direction, ranking, comparison direction, scope, and approximate values. Do \
not decide Supported or Refuted. Do not infer facts from the claim itself. If \
the figure does not clearly answer a question, say so.

Do not write long reasoning. Keep every answer to at most 2 short sentences.
If legend/category/panel mapping is unclear, write UNCLEAR_MAPPING rather than
guessing.

Before answering, identify the claim target. For multi-panel figures, use only
the panel/subfigure named or implied by the claim/caption. For heatmaps or
correlation plots, read the target row and target columns and state the sign
(positive/negative), color, and significance marker. For line/bar/box/scatter
plots, state the mapped entity, axis/metric, approximate value or direction,
and any significance marker needed by the claim.

Respond exactly in this structured format:
CLAIM_TARGET:
- panel/subfigure: <named panel/side/position, or "not specified">
- chart_type: <line/bar/box/scatter/heatmap/pie/radar/multi-panel/other>
- entities: <claim entities that must be located>
- metric_or_axis: <claim metric, y-axis, x-axis, or visual variable>
- required_relation: <comparison/trend/ranking/value/significance/scope required by the claim>
VISUAL_MAPPING:
- <legend label/category/panel -> visible color, line style, marker, bar group, position, or content; max 6 bullets>
CLAIM_ENTITY_BINDINGS:
- <claim entity -> visual element; max 4 bullets>
TARGET_VISUAL_READINGS:
- <claim-critical entity/metric/panel -> observed value, sign, direction, ranking, or significance; max 6 bullets>
QUESTION_1: <claim-focused visual evidence question>
ANSWER_1: <answer from the figure, with visible evidence and uncertainty>
QUESTION_2: <optional second question, or "none">
ANSWER_2: <answer, or "none">
QUESTION_3: <optional third question, or "none">
ANSWER_3: <answer, or "none">
CLAIM_CRITICAL_READINGS:
- <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 bullets>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
EVIDENCE_SUMMARY: <concise synthesis of the answers without a final label>"""

_FIGURE_PROMPT_TASK2 = """\
You are a precise figure analysis assistant. Two figure images are provided. \
The first is evidence_id_1 and the second is evidence_id_2. \
Extract structured information from both to help determine which supports \
the claim.

Claim: "{claim}"

Extraction instruction: {focus_instruction}

IMPORTANT: Figures may have swapped legends, flipped axes, or swapped curves. \
Always verify each legend item's actual visual properties before reading values.

Respond in exactly this format:
--- EVIDENCE_ID_1 ---
X_AXIS: <label and range>
Y_AXIS: <label and range>
LEGEND: <legend entries>
LEGEND_MAPPING: <for each legend entry: "EntryName → color/line-style/marker", one per line>
VISUAL_MAPPING: <legend/category/panel to visual element mapping; max 6 concise lines>
CLAIM_ENTITY_BINDINGS: <claim entity to visual element binding; max 4 concise lines>
RELEVANT_DATAPOINTS: <key values or ranges>
CLAIM_CRITICAL_READINGS: <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 concise lines>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
KEY_OBSERVATIONS: <up to 3 observations>

--- EVIDENCE_ID_2 ---
X_AXIS: <label and range>
Y_AXIS: <label and range>
LEGEND: <legend entries>
LEGEND_MAPPING: <for each legend entry: "EntryName → color/line-style/marker", one per line>
VISUAL_MAPPING: <legend/category/panel to visual element mapping; max 6 concise lines>
CLAIM_ENTITY_BINDINGS: <claim entity to visual element binding; max 4 concise lines>
RELEVANT_DATAPOINTS: <key values or ranges>
CLAIM_CRITICAL_READINGS: <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 concise lines>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
KEY_OBSERVATIONS: <up to 3 observations>"""

_FIGURE_CLAIM_SUMMARY_PROMPT_TASK2 = """\
You are a precise figure evidence description assistant. Two figure images \
are provided. The first is evidence_id_1 and the second is evidence_id_2. \
For each image, describe the visual evidence relevant to checking the claim.

Claim: "{claim}"

Extraction instruction: {focus_instruction}

Use the caption and visible figure content. Do not decide which evidence item \
supports the claim. Do not infer facts from the claim itself. If a value, \
trend, legend mapping, or comparison is unclear, explicitly say it is unclear.

Respond in natural language with this format:
--- EVIDENCE_ID_1 ---
VISUAL_MAPPING: <legend/category/panel to visual element mapping; max 6 concise lines>
CLAIM_ENTITY_BINDINGS: <claim entity to visual element binding; max 4 concise lines>
Relevant visual elements: <entities, curves, bars, axes, legends, panels, or metrics>
Observed evidence: <visible directions, comparisons, trends, approximate values, and scope>
CLAIM_CRITICAL_READINGS: <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 concise lines>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
Unclear or missing evidence: <anything needed by the claim that is not visible or not clear>

--- EVIDENCE_ID_2 ---
VISUAL_MAPPING: <legend/category/panel to visual element mapping; max 6 concise lines>
CLAIM_ENTITY_BINDINGS: <claim entity to visual element binding; max 4 concise lines>
Relevant visual elements: <entities, curves, bars, axes, legends, panels, or metrics>
Observed evidence: <visible directions, comparisons, trends, approximate values, and scope>
CLAIM_CRITICAL_READINGS: <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 concise lines>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
Unclear or missing evidence: <anything needed by the claim that is not visible or not clear>"""

_FIGURE_CLAIM_QA_PROMPT_TASK2 = """\
You are a precise figure question-answering assistant. Two figure images are \
provided. The first is evidence_id_1 and the second is evidence_id_2. For each \
image, turn the claim into visual evidence questions, then answer them from \
that image.

Claim: "{claim}"

Extraction instruction: {focus_instruction}

Use the caption and visible figure content. Ask only questions whose answers \
should be visible in the figure. Focus on entities, metrics, trend direction, \
ranking, comparison direction, scope, and approximate values. Do not decide \
which evidence item supports the claim. Do not infer facts from the claim \
itself. If the figure does not clearly answer a question, say so.

Do not write long reasoning. Keep every answer to at most 2 short sentences.
If legend/category/panel mapping is unclear, write UNCLEAR_MAPPING rather than
guessing.

Before answering each image, identify the claim target. For multi-panel
figures, use only the panel/subfigure named or implied by the claim/caption.
For heatmaps or correlation plots, read the target row and target columns and
state the sign (positive/negative), color, and significance marker. For
line/bar/box/scatter plots, state the mapped entity, axis/metric, approximate
value or direction, and any significance marker needed by the claim.

Respond exactly in this structured format:
--- EVIDENCE_ID_1 ---
CLAIM_TARGET:
- panel/subfigure: <named panel/side/position, or "not specified">
- chart_type: <line/bar/box/scatter/heatmap/pie/radar/multi-panel/other>
- entities: <claim entities that must be located>
- metric_or_axis: <claim metric, y-axis, x-axis, or visual variable>
- required_relation: <comparison/trend/ranking/value/significance/scope required by the claim>
VISUAL_MAPPING:
- <legend label/category/panel -> visible color, line style, marker, bar group, position, or content; max 6 bullets>
CLAIM_ENTITY_BINDINGS:
- <claim entity -> visual element; max 4 bullets>
TARGET_VISUAL_READINGS:
- <claim-critical entity/metric/panel -> observed value, sign, direction, ranking, or significance; max 6 bullets>
QUESTION_1: <claim-focused visual evidence question>
ANSWER_1: <answer from evidence_id_1>
QUESTION_2: <optional second question, or "none">
ANSWER_2: <answer, or "none">
QUESTION_3: <optional third question, or "none">
ANSWER_3: <answer, or "none">
CLAIM_CRITICAL_READINGS:
- <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 bullets>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
EVIDENCE_SUMMARY: <concise synthesis without a final label>

--- EVIDENCE_ID_2 ---
CLAIM_TARGET:
- panel/subfigure: <named panel/side/position, or "not specified">
- chart_type: <line/bar/box/scatter/heatmap/pie/radar/multi-panel/other>
- entities: <claim entities that must be located>
- metric_or_axis: <claim metric, y-axis, x-axis, or visual variable>
- required_relation: <comparison/trend/ranking/value/significance/scope required by the claim>
VISUAL_MAPPING:
- <legend label/category/panel -> visible color, line style, marker, bar group, position, or content; max 6 bullets>
CLAIM_ENTITY_BINDINGS:
- <claim entity -> visual element; max 4 bullets>
TARGET_VISUAL_READINGS:
- <claim-critical entity/metric/panel -> observed value, sign, direction, ranking, or significance; max 6 bullets>
QUESTION_1: <claim-focused visual evidence question>
ANSWER_1: <answer from evidence_id_2>
QUESTION_2: <optional second question, or "none">
ANSWER_2: <answer, or "none">
QUESTION_3: <optional third question, or "none">
ANSWER_3: <answer, or "none">
CLAIM_CRITICAL_READINGS:
- <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 bullets>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
EVIDENCE_SUMMARY: <concise synthesis without a final label>"""

_FIGURE_VISUAL_MAPPING_RETRY_PROMPT = """\
Your previous figure extraction did not include the required visual mapping.
Extract only the compact claim-critical visual mapping. Do not decide Supported
or Refuted. Do not write long reasoning.

Claim: "{claim}"
Extraction instruction: {focus_instruction}

Respond exactly in this format:
CLAIM_TARGET:
- panel/subfigure: <named panel/side/position, or "not specified">
- chart_type: <line/bar/box/scatter/heatmap/pie/radar/multi-panel/other>
- entities: <claim entities that must be located>
- metric_or_axis: <claim metric, y-axis, x-axis, or visual variable>
- required_relation: <comparison/trend/ranking/value/significance/scope required by the claim>
VISUAL_MAPPING:
- <legend label/category/panel -> visible color, line style, marker, bar group, position, or content; max 6 bullets>
CLAIM_ENTITY_BINDINGS:
- <claim entity -> visual element; max 4 bullets>
TARGET_VISUAL_READINGS:
- <claim-critical entity/metric/panel -> observed value, sign, direction, ranking, or significance; max 6 bullets>
CLAIM_CRITICAL_READINGS:
- <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 bullets>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
KEY_OBSERVATIONS: <up to 2 concise observations without a final label>"""

_FIGURE_VISUAL_MAPPING_RETRY_PROMPT_TASK2 = """\
Your previous figure extraction did not include the required visual mapping.
Extract only the compact claim-critical visual mapping for both evidence
items. Do not decide which evidence supports the claim. Do not write long
reasoning.

Claim: "{claim}"
Extraction instruction: {focus_instruction}

Respond exactly in this format:
--- EVIDENCE_ID_1 ---
CLAIM_TARGET:
- panel/subfigure: <named panel/side/position, or "not specified">
- chart_type: <line/bar/box/scatter/heatmap/pie/radar/multi-panel/other>
- entities: <claim entities that must be located>
- metric_or_axis: <claim metric, y-axis, x-axis, or visual variable>
- required_relation: <comparison/trend/ranking/value/significance/scope required by the claim>
VISUAL_MAPPING:
- <legend label/category/panel -> visible color, line style, marker, bar group, position, or content; max 6 bullets>
CLAIM_ENTITY_BINDINGS:
- <claim entity -> visual element; max 4 bullets>
TARGET_VISUAL_READINGS:
- <claim-critical entity/metric/panel -> observed value, sign, direction, ranking, or significance; max 6 bullets>
CLAIM_CRITICAL_READINGS:
- <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 bullets>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
KEY_OBSERVATIONS: <up to 2 concise observations>

--- EVIDENCE_ID_2 ---
CLAIM_TARGET:
- panel/subfigure: <named panel/side/position, or "not specified">
- chart_type: <line/bar/box/scatter/heatmap/pie/radar/multi-panel/other>
- entities: <claim entities that must be located>
- metric_or_axis: <claim metric, y-axis, x-axis, or visual variable>
- required_relation: <comparison/trend/ranking/value/significance/scope required by the claim>
VISUAL_MAPPING:
- <legend label/category/panel -> visible color, line style, marker, bar group, position, or content; max 6 bullets>
CLAIM_ENTITY_BINDINGS:
- <claim entity -> visual element; max 4 bullets>
TARGET_VISUAL_READINGS:
- <claim-critical entity/metric/panel -> observed value, sign, direction, ranking, or significance; max 6 bullets>
CLAIM_CRITICAL_READINGS:
- <entity/metric/value/trend/ranking/direction relevant to the claim; max 4 bullets>
UNCLEAR_MAPPING: <none, or what mapping/value/category is unclear>
KEY_OBSERVATIONS: <up to 2 concise observations>"""

# Fallback: table PNG (used when LaTeX file is not found)
_TABLE_PNG_PROMPT = """\
You are a precise data extraction assistant. Extract structured information \
from this table image to help verify the following claim.

Claim: "{claim}"

Extraction instruction: {focus_instruction}

Respond in exactly this format:
HEADERS: <column headers, comma-separated>
ROW_LABELS: <row/method names, comma-separated>
RELEVANT_VALUES: <key cells as "RowLabel | Column | Value", one per line>
BOLD_CELLS: <any bold or highlighted cells indicating best results, or "none">
KEY_OBSERVATIONS: <up to 3 concise observations directly relevant to the claim>"""

_TABLE_PNG_PROMPT_TASK2 = """\
You are a precise data extraction assistant. Two table images are provided. \
The first is evidence_id_1 and the second is evidence_id_2. \
Extract structured information from both to help determine which supports \
the claim.

Claim: "{claim}"

Extraction instruction: {focus_instruction}

Respond in exactly this format:
--- EVIDENCE_ID_1 ---
HEADERS: <column headers>
ROW_LABELS: <row labels>
RELEVANT_VALUES: <key cells as "RowLabel | Column | Value", one per line>
BOLD_CELLS: <bold/highlighted cells or "none">
KEY_OBSERVATIONS: <up to 3 observations>

--- EVIDENCE_ID_2 ---
HEADERS: <column headers>
ROW_LABELS: <row labels>
RELEVANT_VALUES: <key cells as "RowLabel | Column | Value", one per line>
BOLD_CELLS: <bold/highlighted cells or "none">
KEY_OBSERVATIONS: <up to 3 observations>"""


# ── Token-budget truncation helpers ───────────────────────────────────────────

# Approximate char limits to keep prompts within the model's 8192-token window.
# Fixed prompt overhead (~400 tokens) + claim/caption (~200 tokens) leaves
# ~7500 tokens for variable content.  At ~4 chars/token that is ~30 000 chars,
# but we reserve headroom for the output (parser_max_tokens=3072) and images,
# so we budget conservatively.
_MAX_LATEX_CHARS_TASK1  = 12_000   # single-table LaTeX
_MAX_LATEX_CHARS_TASK2  =  5_000   # per-evidence LaTeX when two tables present


def _truncate(text: str, max_chars: int) -> str:
    """Truncate text to max_chars, appending a notice if truncated."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... [truncated to fit context window]"


def _needs_visual_mapping_retry(plan: "Plan", kg_text: str, is_task2: bool) -> bool:
    if getattr(plan, "focus_type", "") not in _VISUAL_MAPPING_FOCUS:
        return False
    text = (kg_text or "").upper()
    required = (
        "CLAIM_TARGET:",
        "VISUAL_MAPPING:",
        "CLAIM_ENTITY_BINDINGS:",
        "TARGET_VISUAL_READINGS:",
        "CLAIM_CRITICAL_READINGS:",
    )
    if is_task2:
        parts = _re.split(r"---?\s*EVIDENCE_?ID_?([12])\s*---?", kg_text or "", flags=_re.I)
        sections = {}
        for i in range(1, len(parts) - 1, 2):
            sections[parts[i].strip()] = parts[i + 1].upper()
        if "1" not in sections or "2" not in sections:
            return True
        return any(not all(field in sections[eid] for field in required) for eid in ("1", "2"))
    return not all(field in text for field in required)


# ── EvidenceParser ─────────────────────────────────────────────────────────────

class EvidenceParser:
    """
    Converts evidence into a structured KG string focused on the claim.

    Table evidence  → reads LaTeX source file (no OCR noise), text-only prompt.
    Figure evidence → passes PNG image to VLM.

    Falls back to PNG if the LaTeX file is not found.
    Temperature = 0.0 for deterministic, reproducible extraction.
    """

    def parse(
        self,
        backend: "VLMBackend",
        image_paths: List[str],
        claim: str,
        plan: "Plan",
        config: "AgentConfig",
        tex_paths: Optional[List[str]] = None,
        caption: str = "",
    ) -> str:
        """
        Returns a structured KG string, or empty string on failure.

        Args:
            image_paths: PNG path(s) -- always provided as fallback.
            tex_paths:   Ignored for table prediction; retained only for
                         backward-compatible call signatures.
            caption:     Table/figure caption -- injected into prompts to help
                         the parser understand table conventions (bold = best, ↑ = higher is better).
        """
        is_task2 = len(image_paths) > 1

        try:
            if plan.parse_strategy == "table":
                kg = self._parse_table(backend, image_paths, tex_paths, claim, plan, config, is_task2, caption)
                # KG quality check: if legacy callers passed table-source paths and
                # no numeric values were extracted, retry with image-only parsing.
                if tex_paths and kg and not self._has_numeric_content(kg):
                    print("\n  [WARN] EvidenceParser: KG has no numeric values, retrying with PNG")
                    kg = self._parse_table(backend, image_paths, None, claim, plan, config, is_task2, caption)
                return kg
            else:
                return self._parse_figure(backend, image_paths, claim, plan, config, is_task2, caption)
        except Exception as exc:
            print(f"\n  [WARN] EvidenceParser: {exc}")
            return ""

    # ── Table parsing (LaTeX preferred, PNG fallback) ──────────────────────────

    @staticmethod
    def _has_numeric_content(kg_text: str) -> bool:
        """Check if KG contains any numeric values -- basic quality gate."""
        import re
        return bool(re.search(r"\d+\.?\d*", kg_text))

    def _parse_table(
        self,
        backend: "VLMBackend",
        image_paths: List[str],
        tex_paths: Optional[List[str]],
        claim: str,
        plan: "Plan",
        config: "AgentConfig",
        is_task2: bool,
        caption: str = "",
    ) -> str:
        focus = _TABLE_FOCUS.get(plan.focus_type, _TABLE_FOCUS["descriptive"])
        # Prepend caption so the parser knows table conventions (bold=best, ↑=higher is better)
        caption_prefix = f'Caption: "{caption}"\n\n' if caption else ""

        # Image-only table parsing for challenge compliance: table evidence must
        # be read from PNG images. tex_paths is accepted for backward-compatible
        # call signatures but intentionally ignored.
        if is_task2:
            prompt = caption_prefix + _TABLE_PNG_PROMPT_TASK2.format(claim=claim, focus_instruction=focus)
        else:
            prompt = caption_prefix + _TABLE_PNG_PROMPT.format(claim=claim, focus_instruction=focus)
        messages = backend.build_messages(prompt, image_paths)

        responses = backend.chat(
            messages,
            temperature=0.0,
            max_tokens=config.parser_max_tokens,
            n=1,
            enable_thinking=False,
        )
        return responses[0] if responses else ""

    # ── Figure parsing (PNG only) ──────────────────────────────────────────────

    def _parse_figure(
        self,
        backend: "VLMBackend",
        image_paths: List[str],
        claim: str,
        plan: "Plan",
        config: "AgentConfig",
        is_task2: bool,
        caption: str = "",
    ) -> str:
        focus = (
            _FIGURE_FOCUS.get(plan.focus_type, _FIGURE_FOCUS["descriptive"])
            + _FIGURE_SUBTYPE_GUIDANCE
        )
        caption_prefix = f'Caption: "{caption}"\n\n' if caption else ""
        figure_mode = getattr(config, "figure_parser_mode", "baseline")
        if figure_mode == "claim_summary":
            template = _FIGURE_CLAIM_SUMMARY_PROMPT_TASK2 if is_task2 else _FIGURE_CLAIM_SUMMARY_PROMPT
        elif figure_mode == "claim_qa":
            template = _FIGURE_CLAIM_QA_PROMPT_TASK2 if is_task2 else _FIGURE_CLAIM_QA_PROMPT
        else:
            template = _FIGURE_PROMPT_TASK2 if is_task2 else _FIGURE_PROMPT
        prompt = caption_prefix + template.format(claim=claim, focus_instruction=focus)
        messages = backend.build_messages(prompt, image_paths)
        responses = backend.chat(
            messages,
            temperature=0.0,
            max_tokens=config.parser_max_tokens,
            n=1,
            enable_thinking=False,
        )
        kg = responses[0] if responses else ""

        if (
            getattr(config, "enable_visual_mapping_retry", True)
            and _needs_visual_mapping_retry(plan, kg, is_task2)
        ):
            try:
                retry_template = (
                    _FIGURE_VISUAL_MAPPING_RETRY_PROMPT_TASK2
                    if is_task2
                    else _FIGURE_VISUAL_MAPPING_RETRY_PROMPT
                )
                retry_prompt = caption_prefix + retry_template.format(
                    claim=claim,
                    focus_instruction=focus,
                )
                retry_messages = backend.build_messages(retry_prompt, image_paths)
                retry_responses = backend.chat(
                    retry_messages,
                    temperature=0.0,
                    max_tokens=getattr(config, "visual_mapping_retry_max_tokens", 1536),
                    n=1,
                    enable_thinking=False,
                )
                retry_kg = retry_responses[0] if retry_responses else ""
                if retry_kg:
                    return retry_kg
            except Exception as exc:
                print(f"\n  [WARN] EvidenceParser visual mapping retry: {exc}")

        return kg

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _read_latex(tex_path: Optional[str]) -> str:
        """Read a LaTeX file and return its content, or empty string if unavailable."""
        if not tex_path:
            return ""
        path = Path(tex_path)
        if not path.exists():
            return ""
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return ""

    @staticmethod
    def png_to_latex_path(png_rel_path: str) -> str:
        """
        Derive the LaTeX file path from a table PNG relative path.
        e.g. "tables_png/dev/val_tab_0001.png" -> "tables/dev/val_tab_0001.tex"
        """
        return png_rel_path.replace("tables_png/", "tables/").replace(".png", ".tex")
