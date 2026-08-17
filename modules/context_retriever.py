"""
C. ContextRetriever -- enhanced BM25 retrieval with caption-proximity boosting.

Replaces the original PaperBM25Retriever with two enhancements:
  1. Handles use_context=yes by prepending the given context field.
  2. Caption-proximity boost: paragraphs that share vocabulary with the
     caption receive a score bonus, helping retrieve "result discussion"
     paragraphs that directly interpret the figure/table.

Design rationale:
  Papers often discuss a figure/table in a dedicated paragraph that contains
  the figure/table label and key method names -- the same terms used in the
  caption.  Boosting paragraphs with high caption-vocabulary overlap biases
  retrieval toward these "result interpretation" paragraphs rather than
  introduction paragraphs that happen to match claim keywords.

Cache: BM25 index is cached per paper_path to avoid re-indexing when
multiple samples share the same paper.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from .planner import Plan

if False:  # type-checking without importing at runtime
    from backend import VLMBackend
    from config import AgentConfig


_STOPWORDS = {
    "the", "a", "an", "of", "in", "and", "or", "is", "are", "for",
    "to", "with", "on", "at", "by", "from", "as", "be", "we", "our",
}

_MAX_CONTEXT_DISTILL_CHARS = 7000

_CONTEXT_DISTILL_PROMPT = """\
You are preparing neutral context notes for scientific claim verification.

You must use ONLY the input information below. Do not guess. Do not add facts
from outside the input. Do not infer support or refutation of the claim. If the
input does not provide a definition, setting, alias, or referenced visual
caption, write "not specified".

Claim: "{claim}"
Evidence caption: "{caption}"
Evidence type: {evi_type}

[Raw retrieved/task-provided context]
{raw_context}

[Referenced table/figure captions from paper JSON]
{referenced_visuals}

Extract only neutral, non-conclusion context that may help interpret or locate
the visual evidence. Keep definitions, aliases, dataset/task settings, metric
direction, group names, cited table/figure names, panel names, and referenced
captions. Do not turn prose conclusions into evidence.

Move all author-result conclusions to "Do not use as evidence", including
sentences or clauses like "our method outperforms", "results show",
"we observe", "this confirms", "significantly improves", "is associated with",
or any statement that directly supports/refutes the claim. Keep such statements
out of Definitions, Experimental setting, Entity aliases, and Referenced visual
captions unless only a neutral name or setting is needed.

Respond exactly in this format:
[Distilled neutral context]
Definitions: <terminology, abbreviations, metrics, or "not specified">
Experimental setting: <datasets, methods, conditions, metric direction, or "not specified">
Entity aliases: <names/aliases used for methods, groups, panels, rows, curves, or "not specified">
Referenced visual captions: <table/figure names and captions from the input only, or "not specified">
Evidence-location hints: <cited paper/table/figure/panel/section pointers that help locate evidence, or "not specified">
Do not use as evidence: <all conclusion-like statements from the input that should not override the visual/table evidence, or "not specified">"""


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def _truncate(text: str, max_chars: int) -> str:
    if not text:
        return ""
    return text if len(text) <= max_chars else text[:max_chars] + "\n... [truncated]"


class ContextRetriever:
    """
    Retrieves textual context for a sample.

    Strategy:
      - If need_context (use_context=yes): prepend the given context field.
      - Always attempt BM25 retrieval from paper_path (supplementary context).
        BM25 scores are boosted by caption-vocabulary overlap.
    """

    def __init__(self) -> None:
        self._cache: Dict[str, Tuple[List[str], Optional[BM25Okapi]]] = {}

    def retrieve(
        self,
        sample: dict,
        data_dir: Path,
        plan: Plan,
        top_k: int = 3,
        policy: str = "baseline",
        config: "AgentConfig" | None = None,
    ) -> str:
        if plan.need_paper:
            top_k = max(top_k, getattr(config, "other_sources_top_k", 6))

        if policy == "use_context_field":
            return self._retrieve_from_use_context_field(sample, data_dir, top_k)

        parts: List[str] = []

        # 1. Given context (use_context == "yes")
        if plan.need_context and sample.get("context"):
            parts.append(f"[Given context]\n{sample['context']}")

        # 2. Other-sources samples need targeted retrieval from citations,
        # referenced visuals, and referenced sections. Include the task context
        # as a neutral pointer, then distillation can remove conclusion-like text.
        if plan.need_paper:
            if sample.get("context"):
                parts.append(
                    "[Task-provided context]\n"
                    "Use this context to identify cited papers, referenced "
                    "tables or figures, referenced sections, and paper setting.\n"
                    f"{sample['context']}"
                )
            paper_text = self._retrieve_other_sources(sample, data_dir, top_k)
            if paper_text:
                parts.append(paper_text)

        # Fix 5: only retrieve generic paper context when context is actually needed.
        # use_context=no means the sample is designed to be verified from evidence alone;
        # injecting BM25 paragraphs may add noise rather than signal.
        elif plan.need_context:
            paper_text = self._retrieve_from_paper(
                sample.get("paper_path", ""),
                data_dir,
                sample.get("claim", ""),
                sample.get("caption", ""),
                top_k,
            )
            if paper_text:
                parts.append(f"[Paper context]\n{paper_text}")

        return "\n\n".join(parts)

    def distill_neutral(
        self,
        backend: "VLMBackend",
        sample: dict,
        data_dir: Path,
        raw_context: str,
        config: "AgentConfig",
    ) -> str:
        if not raw_context.strip():
            return ""

        referenced_visuals = self.retrieve_referenced_visual_captions(sample, data_dir)
        prompt = _CONTEXT_DISTILL_PROMPT.format(
            claim=sample.get("claim", ""),
            caption=sample.get("caption", ""),
            evi_type=sample.get("evi_type", ""),
            raw_context=_truncate(raw_context.strip() or "(none)", _MAX_CONTEXT_DISTILL_CHARS),
            referenced_visuals=_truncate(referenced_visuals.strip() or "(none)", 2500),
        )
        messages = backend.build_messages(prompt, [])
        responses = backend.chat(
            messages,
            temperature=0.0,
            max_tokens=getattr(config, "context_distill_max_tokens", 512),
            n=1,
            enable_thinking=False,
        )
        return responses[0] if responses else ""

    def retrieve_referenced_visual_captions(self, sample: dict, data_dir: Path) -> str:
        paper = self._load_paper(sample.get("paper_path", ""), data_dir)
        if not paper:
            return ""
        query_text = " ".join(
            part for part in [
                sample.get("claim", ""),
                sample.get("context", ""),
            ] if part
        )
        visuals = self._find_referenced_visuals(paper, query_text)
        if not visuals:
            return ""
        return "[Referenced table/figure captions]\n" + "\n\n".join(visuals)

    # ── Internal helpers ────────────────────────────────────────────────────────

    def _load(
        self, paper_path: str, data_dir: Path
    ) -> Tuple[List[str], Optional[BM25Okapi]]:
        if paper_path in self._cache:
            return self._cache[paper_path]

        full_path = data_dir / paper_path
        if not full_path.exists():
            self._cache[paper_path] = ([], None)
            return [], None

        try:
            with open(full_path, encoding="utf-8") as f:
                paper = json.load(f)
        except (json.JSONDecodeError, OSError):
            self._cache[paper_path] = ([], None)
            return [], None

        corpus: List[str] = []
        for section in paper.get("full_text", []):
            for para in section.get("paragraphs", []):
                if para.strip():
                    corpus.append(para.strip())

        if not corpus:
            self._cache[paper_path] = ([], None)
            return [], None

        bm25 = BM25Okapi([_tokenize(doc) for doc in corpus])
        self._cache[paper_path] = (corpus, bm25)
        return corpus, bm25

    def _retrieve_from_paper(
        self,
        paper_path: str,
        data_dir: Path,
        claim: str,
        caption: str,
        top_k: int,
    ) -> str:
        corpus, bm25 = self._load(paper_path, data_dir)
        if not corpus or bm25 is None:
            return ""

        # BM25 scores on claim text
        claim_scores = bm25.get_scores(_tokenize(claim))

        # Caption-proximity boost: overlap with caption vocabulary
        caption_words = set(_tokenize(caption)) - _STOPWORDS
        proximity_boost = []
        for doc in corpus:
            doc_words = set(_tokenize(doc))
            overlap = len(caption_words & doc_words)
            proximity_boost.append(overlap * 0.5)

        combined = [c + p for c, p in zip(claim_scores, proximity_boost)]
        top_indices = sorted(
            range(len(combined)), key=lambda i: combined[i], reverse=True
        )[:top_k]
        paragraphs = [corpus[i] for i in top_indices if combined[i] > 0]
        return "\n\n".join(paragraphs)

    def _load_paper(self, paper_path: str, data_dir: Path) -> dict[str, Any]:
        full_path = data_dir / paper_path
        if not paper_path or not full_path.exists():
            return {}
        try:
            with open(full_path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}

    def _retrieve_from_use_context_field(
        self,
        sample: dict,
        data_dir: Path,
        top_k: int,
    ) -> str:
        use_context = (sample.get("use_context") or "no").lower().strip()
        given_context = (sample.get("context") or "").strip()

        if use_context == "yes":
            if not given_context:
                return ""
            return (
                "[Required interpretation context]\n"
                "Use this task-provided context to interpret the claim, caption, "
                "methods, settings, definitions, and referenced entities. The "
                "final label must be based on whether the table/figure image, "
                "structured evidence extraction, caption, and this context "
                "together support or contradict the claim.\n"
                f"{given_context}"
            )

        if use_context == "no":
            if not given_context:
                return ""
            return (
                "[Supplementary context]\n"
                "This task-provided context is background information only. Do "
                "not let it override the table/figure image, structured evidence "
                "extraction, or caption. Use it only to clarify terminology or "
                "paper setting when needed.\n"
                f"{given_context}"
            )

        if use_context == "other sources":
            other_sources = self._retrieve_other_sources(sample, data_dir, top_k)
            parts = []
            if given_context:
                parts.append(
                    "[Task-provided context]\n"
                    "Use this context to identify the cited papers, referenced "
                    "tables or figures, referenced sections, and paper setting.\n"
                    f"{given_context}"
                )
            if other_sources:
                parts.append(other_sources)
            return "\n\n".join(parts)

        return ""

    def _retrieve_other_sources(self, sample: dict, data_dir: Path, top_k: int) -> str:
        paper = self._load_paper(sample.get("paper_path", ""), data_dir)
        if not paper:
            return ""

        query_text = " ".join(
            part for part in [
                sample.get("context", ""),
                sample.get("caption", ""),
                sample.get("claim", ""),
            ] if part
        )
        blocks: List[str] = []

        citation_paragraphs = self._find_citation_paragraphs(paper, query_text, top_k)
        if citation_paragraphs:
            blocks.append("[Paragraphs containing cited papers]\n" + "\n\n".join(citation_paragraphs))

        referenced_visuals = self._find_referenced_visuals(paper, query_text)
        if referenced_visuals:
            blocks.append("[Referenced tables and figures]\n" + "\n\n".join(referenced_visuals))

        referenced_sections = self._find_referenced_sections(paper, query_text, top_k)
        if referenced_sections:
            blocks.append("[Referenced sections]\n" + "\n\n".join(referenced_sections))

        if blocks:
            return "\n\n".join(blocks)

        fallback = self._retrieve_from_paper(
            sample.get("paper_path", ""),
            data_dir,
            sample.get("claim", ""),
            sample.get("caption", ""),
            top_k,
        )
        if fallback:
            return "[Fallback paper context]\n" + fallback
        return ""

    def _find_citation_paragraphs(self, paper: dict[str, Any], text: str, top_k: int) -> List[str]:
        citation_nums: List[str] = []
        for bracket in re.findall(r"\[\s*([0-9,\s]+)\s*\]", text):
            citation_nums.extend(re.findall(r"\d+", bracket))
        if not citation_nums:
            return []

        seen = set()
        paragraphs: List[str] = []
        patterns = [
            re.compile(r"\[\s*(?:\d+\s*,\s*)*" + re.escape(num) + r"(?:\s*,\s*\d+)*\s*\]")
            for num in citation_nums
        ]
        for section in paper.get("full_text", []):
            section_name = section.get("section_name", "")
            for para in section.get("paragraphs", []):
                if not para or para in seen:
                    continue
                if any(pattern.search(para) for pattern in patterns):
                    prefix = f"Section: {section_name}\n" if section_name else ""
                    paragraphs.append(prefix + para.strip())
                    seen.add(para)
                    if len(paragraphs) >= top_k:
                        return paragraphs
        return paragraphs

    def _find_referenced_visuals(self, paper: dict[str, Any], text: str) -> List[str]:
        refs = []
        for _, number in re.findall(r"\b(Tab\.|Table)\s*([0-9]+[A-Za-z]?)", text, re.I):
            refs.append(("tables", "table_name", "table", number))
        for _, number in re.findall(r"\b(Fig\.|Figure)\s*([0-9]+[A-Za-z]?)", text, re.I):
            refs.append(("figures", "figure_name", "figure", number))

        blocks: List[str] = []
        seen = set()
        for collection, name_key, label, number in refs:
            short = "tab" if label == "table" else "fig"
            target_re = re.compile(
                rf"\b(?:{label}|{short}\.?)\s*{re.escape(number)}\b",
                re.I,
            )
            for item in paper.get(collection, []):
                name = str(item.get(name_key, ""))
                caption = str(item.get("caption", ""))
                if not (target_re.search(name) or target_re.search(caption)):
                    continue
                key = (collection, name, caption)
                if key in seen:
                    continue
                seen.add(key)
                title = name or f"{label.title()} {number}"
                blocks.append(
                    f"{title}\n"
                    f"Caption: {caption}"
                )
        return blocks

    def _find_referenced_sections(self, paper: dict[str, Any], text: str, top_k: int) -> List[str]:
        candidates = []
        for match in re.findall(r"\b(?:Sec\.|Section)\s+([A-Za-z][A-Za-z0-9 \-/]{2,60})", text, re.I):
            cleaned = re.split(r"[.;,)]", match, maxsplit=1)[0].strip()
            if cleaned:
                candidates.append(cleaned.lower())

        blocks: List[str] = []
        seen = set()
        if candidates:
            for section in paper.get("full_text", []):
                section_name = str(section.get("section_name", ""))
                section_norm = section_name.lower()
                if not section_name or section_name in seen:
                    continue
                if not any(candidate in section_norm or section_norm in candidate for candidate in candidates):
                    continue
                paragraphs = [p.strip() for p in section.get("paragraphs", []) if p.strip()]
                if not paragraphs:
                    continue
                seen.add(section_name)
                blocks.append(f"Section: {section_name}\n" + "\n\n".join(paragraphs[:3]))
            if blocks:
                return blocks

        section_hits = self._retrieve_section_paragraphs_by_bm25(paper, text, top_k)
        if section_hits:
            return section_hits
        return blocks

    def _retrieve_section_paragraphs_by_bm25(
        self,
        paper: dict[str, Any],
        query_text: str,
        top_k: int,
    ) -> List[str]:
        docs: List[tuple[str, str]] = []
        for section in paper.get("full_text", []):
            section_name = str(section.get("section_name", ""))
            for para in section.get("paragraphs", []):
                para = para.strip()
                if para:
                    docs.append((section_name, para))
        if not docs:
            return []

        bm25 = BM25Okapi([_tokenize(para) for _, para in docs])
        query_tokens = _tokenize(query_text)
        if not query_tokens:
            return []
        scores = bm25.get_scores(query_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        hits = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            section_name, para = docs[idx]
            prefix = f"Section: {section_name}\n" if section_name else ""
            hits.append(prefix + para)
        return hits
