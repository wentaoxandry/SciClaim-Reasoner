"""
SciClaimEval agent modules package.

Public API:
  Planner              -- A. rule-based task planning
  EvidenceParser       -- B. goal-directed image → KG extraction
  ContextRetriever     -- C. BM25 + caption-proximity context retrieval
  TableReasoner        -- C2. symbolic numeric verification for table claims (Task 1)
  Verifier             -- D. core reasoning (Steps 1-3 + self-correction)
  PairLLMAdjudicator   -- Optional same-claim evidence re-check without label leakage
"""
from .planner              import Planner, Plan
from .evidence_parser      import EvidenceParser
from .evidence_comparator  import EvidenceComparator
from .context_retriever    import ContextRetriever
from .table_reasoner       import TableReasoner
from .verifier             import Verifier
from .pair_adjudicator     import PairLLMAdjudicator

__all__ = [
    "Planner",
    "Plan",
    "EvidenceParser",
    "EvidenceComparator",
    "ContextRetriever",
    "TableReasoner",
    "Verifier",
    "PairLLMAdjudicator",
]
