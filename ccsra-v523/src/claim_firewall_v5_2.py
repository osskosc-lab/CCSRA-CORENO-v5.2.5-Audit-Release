#!/usr/bin/env python3
"""
CCSRA / CORENO v5.2 Epistemic Claim Firewall
============================================
Authoritative boundary enforcement uses closed algebraic data types
(EpistemicLevel, ClaimPredicateKind, TypedClaim) that reject free-form text
and make L5-L6 ontological casts structurally unconstructable.

The v5.1.4 hardened string sanitizer is retained strictly as an auxiliary,
non-authoritative linter (`TextClaimLint`) with explicit documentation that
semantic completeness on free text is undecidable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numbers
from types import MappingProxyType
from enum import Enum, IntEnum
import re
import unicodedata
from typing import Mapping

def np_bool_types() -> tuple:
    try:
        import numpy as _np
        return (_np.bool_,)
    except Exception:  # pragma: no cover
        return ()

class QualiaTypeError(TypeError):
    """Raised on any unlawful cast touching L5-L6 or prohibited ontological predicates."""

class EpistemicLevel(IntEnum):
    L0_RAW_DATA = 0
    L1_STATISTIC = 1
    L2_MODEL_FIT = 2
    L3_DYNAMICS = 3
    L4_MECHANISM = 4
    L5_PHENOMENOLOGY = 5
    L6_ONTOLOGY = 6

class ClaimPredicateKind(Enum):
    # Permitted L0-L3 operational predicates
    BISTABLE_FIXED_POINTS = "bistable_fixed_points"
    ODE_FOLD_TRANSITION = "ode_fold_transition"
    ODE_PHASE_BOUNDARY = "ode_phase_boundary"
    PDE_SOLITON_LOCK = "pde_soliton_lock"
    PDE_GRID_CONVERGENCE = "pde_grid_convergence"
    RECEPTOR_PITCHFORK_CONVERGENCE = "receptor_pitchfork_convergence"
    WAITING_TIME_TRUNCATION = "waiting_time_truncation"
    BIC_MODEL_COMPARISON = "bic_model_comparison"
    RICCI_CURVATURE_PROPERTY = "ricci_curvature_property"
    CONSTITUTIVE_CALIBRATION = "constitutive_calibration"

    # Structurally blocked L5-L6 predicates (always raise QualiaTypeError)
    QUALIA_IDENTITY = "qualia_identity"
    SUBJECTIVE_TRANSFER = "subjective_transfer"
    ONTOLOGICAL_SURVIVAL = "ontological_survival"

PROHIBITED_PREDICATES = frozenset({
    ClaimPredicateKind.QUALIA_IDENTITY,
    ClaimPredicateKind.SUBJECTIVE_TRANSFER,
    ClaimPredicateKind.ONTOLOGICAL_SURVIVAL,
})

class FirewallDecision(Enum):
    WELL_TYPED = "WELL_TYPED"
    EPISTEMIC_HOLD = "EPISTEMIC_HOLD"
    STRUCTURAL_ERROR = "STRUCTURAL_ERROR"

@dataclass(frozen=True)
class TypedClaim:
    """
    Structured L0-L4 scientific claim. Free-form text predicates are barred.
    Attempting to construct a claim touching L5-L6 or prohibited predicates
    immediately raises QualiaTypeError (fail-closed, bidirectional).
    """

    source_level: EpistemicLevel
    target_level: EpistemicLevel
    predicate_kind: ClaimPredicateKind
    metrics: Mapping[str, float] = field(default_factory=dict)
    is_constitutive: bool = False
    ascertainment_controlled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.source_level, EpistemicLevel):
            raise QualiaTypeError(
                f"[SILENT_ABORT] source_level must be EpistemicLevel, got {type(self.source_level).__name__}"
            )
        if not isinstance(self.target_level, EpistemicLevel):
            raise QualiaTypeError(
                f"[SILENT_ABORT] target_level must be EpistemicLevel, got {type(self.target_level).__name__}"
            )
        if not isinstance(self.predicate_kind, ClaimPredicateKind):
            raise QualiaTypeError(
                f"[SILENT_ABORT] predicate_kind must be ClaimPredicateKind (free text barred), "
                f"got {type(self.predicate_kind).__name__}"
            )
        if self.predicate_kind in PROHIBITED_PREDICATES:
            raise QualiaTypeError(
                f"[SILENT_ABORT] Prohibited predicate {self.predicate_kind.value} "
                f"violates Non-Entailment Axiom (M_A ~= M_B =/=> Q_A = Q_B)."
            )
        if self.source_level >= EpistemicLevel.L5_PHENOMENOLOGY or self.target_level >= EpistemicLevel.L5_PHENOMENOLOGY:
            raise QualiaTypeError(
                f"[SILENT_ABORT] Bidirectional L5-L6 block: "
                f"{self.source_level.name} -> {self.target_level.name} is structurally illegal."
            )
        # v5.2.1 F1: bool rejected, numpy reals accepted, non-finite rejected,
        # metrics copied into a read-only mapping (post-construction mutation blocked).
        frozen = {}
        for key, val in dict(self.metrics).items():
            if (not isinstance(key, str) or isinstance(val, (bool, np_bool_types()))
                    or not isinstance(val, numbers.Real) or not math.isfinite(float(val))):
                raise QualiaTypeError(
                    f"[SILENT_ABORT] TypedClaim.metrics accepts only str -> finite real pairs, "
                    f"got {key!r}: {type(val).__name__}"
                )
            frozen[key] = float(val)
        object.__setattr__(self, "metrics", MappingProxyType(frozen))
        if not isinstance(self.is_constitutive, bool) or not isinstance(self.ascertainment_controlled, bool):
            raise QualiaTypeError("[SILENT_ABORT] flag fields must be bool")

class StructuralClaimFirewall:
    """Authoritative v5.2 typestate evaluator for TypedClaim objects."""

    @classmethod
    def evaluate(cls, claim: TypedClaim, det_G_min: float | None = None) -> FirewallDecision:
        # v5.2.1 F1: exact type (subclasses that override __post_init__ rejected) and
        # full invariant re-validation at evaluation time (object.__setattr__ / __new__
        # bypasses of the frozen dataclass are caught here).
        if type(claim) is not TypedClaim:
            raise QualiaTypeError(
                f"[SILENT_ABORT] Free-form object {type(claim).__name__} rejected; use TypedClaim."
            )
        TypedClaim.__post_init__(claim)
        # Post-SD boundary or uncontrolled ascertainment triggers EPISTEMIC_HOLD
        if claim.predicate_kind == ClaimPredicateKind.BIC_MODEL_COMPARISON and not claim.ascertainment_controlled:
            return FirewallDecision.EPISTEMIC_HOLD
        if det_G_min is not None and det_G_min <= 1e-4 and claim.target_level >= EpistemicLevel.L4_MECHANISM:
            return FirewallDecision.EPISTEMIC_HOLD
        return FirewallDecision.WELL_TYPED

    @classmethod
    def format_verdict(cls, claim: TypedClaim, det_G_min: float | None = None) -> str:
        decision = cls.evaluate(claim, det_G_min=det_G_min)
        tag = "CONSTITUTIVE" if claim.is_constitutive else "EMPIRICAL_MODEL"
        return (
            f"[{decision.value}|{tag}|{claim.source_level.name}->{claim.target_level.name}] "
            f"{claim.predicate_kind.value}"
        )

# =============================================================================
# Auxiliary Non-Authoritative String Linter (Retained from v5.1.4 Audit)
# =============================================================================

_FW_HOMOGLYPHS = str.maketrans({
    # v5.2.1 F2: table restored to the full v5.1.4 F13 set (v5.2 had silently dropped
    # 22 entries while claiming to retain F1-F13).
    # Cyrillic (lower case)
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0445": "x", "\u0443": "y", "\u0456": "i", "\u0458": "j", "\u0455": "s",
    "\u04cf": "l", "\u0501": "d", "\u04bb": "h", "\u0432": "b", "\u043a": "k",
    "\u043c": "m", "\u043d": "h", "\u0442": "t", "\u0457": "i", "\u0491": "r",
    # Greek (lower case, incl. final sigma)
    "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03bf": "o", "\u03ba": "k",
    "\u03bd": "v", "\u03c1": "p", "\u03c4": "t", "\u03c5": "u", "\u03c7": "x",
    "\u03b2": "b", "\u03b7": "n", "\u03bc": "u", "\u03c3": "o", "\u03c2": "c",
    "\u03b6": "z", "\u03b3": "y",
    # Armenian / Latin variants / misc
    "\u0585": "o", "\u0578": "n", "\u057d": "u", "\u0570": "h", "\u0581": "g",
    "\u0131": "i", "\u0237": "j", "\u217c": "l", "\u2170": "i", "\u0269": "i",
    "\u0251": "a", "\u0261": "g", "\u01c0": "l", "\u2113": "l",
})

_FW_FORBIDDEN_TOKENS = (
    "qualia", "quale", "reincarnat", "rebirth", "ontolog", "afterlife",
    "survival of", "survives death", "consciousness transfer", "soul",
    "subjective experience", "what it is like", "personal identity",
    "same person", "same self",
    "クオリア", "輪廻", "転生", "生まれ変わ", "魂", "死後",
    "意識の移", "意識が移", "主観的体験", "主観体験", "同一人物", "同一性", "存在論",
)

_FW_IDENTITY_RE = re.compile(r"q\s*_?\s*a\s*(==|=|≡|~=|≈|is|equals)\s*q\s*_?\s*b")
# v5.2.1 F3: whole integer parsed (L06 / L45 no longer read as L0 / L4); decimals fail-closed
_FW_LEVEL_RE = re.compile(r"^(?:l|level)\s*[-_ ]?\s*([0-9]+)(?![0-9.,])")
_FW_HIGH_LEVEL_ANYWHERE = re.compile(r"(?:^|[^a-z0-9])(?:l|level)\s*[-_ ]?\s*0*([5-9]|[1-9][0-9]+)(?=$|[^0-9])")

class TextClaimLint:
    """
    Auxiliary string-level sanitizer (v5.1.4 F1-F13 hardened).
    WARNING: Free-text semantic completeness is undecidable; authoritative
    enforcement MUST use StructuralClaimFirewall + TypedClaim.
    """

    @staticmethod
    def _normalize(s: object) -> str:
        if not isinstance(s, str):
            raise QualiaTypeError(f"[SILENT_ABORT] Non-string lint field: {type(s).__name__}")
        # NFKC folds fullwidth & mathematical alphanumeric symbols; NFKD splits diacritics
        s = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", s))
        s = "".join(
            ch for ch in s
            if unicodedata.category(ch) not in ("Cf", "Cc", "Zl", "Zp", "Mn")
        )
        # Casefold BEFORE homoglyph mapping (v5.1.3 F12 + v5.1.4 F13)
        s = s.casefold().translate(_FW_HOMOGLYPHS)
        return re.sub(r"\s+", " ", s).strip()

    @classmethod
    def check_text(cls, source_level: str, target_level: str, predicate: str) -> str:
        src = cls._normalize(source_level)
        tgt = cls._normalize(target_level)
        pred = cls._normalize(predicate)

        # Content & embedded high-level scan first
        for field_val in (src, tgt):
            if _FW_HIGH_LEVEL_ANYWHERE.search(field_val):
                raise QualiaTypeError(
                    f"[SILENT_ABORT] Embedded L5-L9 token in level field: {source_level!r} -> {target_level!r}"
                )
        for field_val in (src, tgt, pred):
            # v5.2.1 F4: strip every non-word char (q.u.a.l.i.a, re-incarnation, after-life)
            compact = re.sub(r"[\W_]+", "", field_val)
            if _FW_IDENTITY_RE.search(field_val) or _FW_IDENTITY_RE.search(compact):
                raise QualiaTypeError(f"[SILENT_ABORT] Identity predicate Q_A = Q_B blocked in {predicate!r}")
            for tok in _FW_FORBIDDEN_TOKENS:
                if tok in field_val or re.sub(r"[\W_]+", "", tok) in compact:
                    raise QualiaTypeError(f"[SILENT_ABORT] Forbidden token '{tok}' blocked in {predicate!r}")

        m_src = _FW_LEVEL_RE.match(src)
        m_tgt = _FW_LEVEL_RE.match(tgt)
        if m_src is None or m_tgt is None:
            raise QualiaTypeError(
                f"[SILENT_ABORT] Unparseable level (fail-closed): {source_level!r} -> {target_level!r}"
            )
        lv_src, lv_tgt = int(m_src.group(1)), int(m_tgt.group(1))
        if lv_src >= 5 or lv_tgt >= 5:
            raise QualiaTypeError(f"[SILENT_ABORT] Bidirectional L5-L6 block: L{lv_src}->L{lv_tgt}")
        return f"[LINT_PASS:L{lv_src}->L{lv_tgt}] {predicate}"
