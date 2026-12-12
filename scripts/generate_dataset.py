#!/usr/bin/env python3
"""
Programmatic dataset generator for Reflective Reasoner.

Generates 40-100 valid questions across multiple order-effect patterns
without requiring an LLM. Uses the same schema and validator as make_synthetic_data.py.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_synthetic_data import validate_row, PATTERNS, VALID_PATTERNS


def exact_normalize(probs: list[float]) -> list[float]:
    """
    Normalize to exactly 1.0 at 4 decimal places using integer arithmetic.
    Avoids floating point errors by scaling to 10000 (4 decimal places).
    """
    total = sum(probs)
    if total <= 0:
        n = len(probs)
        return [round(1.0 / n, 4)] * n
    
    # Scale to integers (10000 = 1.0 at 4 decimals)
    scaled = [round(p * 10000) for p in probs]
    sum_scaled = sum(scaled)
    
    # Normalize to exactly 10000
    diff = 10000 - sum_scaled
    if diff != 0:
        # Distribute diff proportionally
        for i in range(len(scaled)):
            if diff == 0:
                break
            prop = scaled[i] / max(sum_scaled, 1)
            adj = round(prop * diff)
            if adj != 0 and scaled[i] + adj >= 0:
                scaled[i] += adj
                diff -= adj
    
    # Handle remaining diff
    if diff != 0:
        max_idx = max(range(len(scaled)), key=lambda i: scaled[i])
        scaled[max_idx] += diff
    
    # Ensure non-negative
    scaled = [max(0, s) for s in scaled]
    
    # Final correction to exactly 10000
    sum_scaled = sum(scaled)
    if sum_scaled != 10000:
        max_idx = max(range(len(scaled)), key=lambda i: scaled[i])
        scaled[max_idx] += 10000 - sum_scaled
    
    return [s / 10000.0 for s in scaled]


def shift_toward(probs: list[float], target_idx: int, strength: float) -> list[float]:
    """Shift probability mass toward target_idx."""
    new_probs = probs[:]
    shift = strength * 1.5  # Stronger shift for clearer order effects
    new_probs[target_idx] += shift
    return exact_normalize(new_probs)


def shift_away(probs: list[float], target_idx: int, strength: float) -> list[float]:
    """Shift probability mass away from target_idx."""
    new_probs = probs[:]
    shift = strength * 1.5
    new_probs[target_idx] = max(0, new_probs[target_idx] - shift)
    return exact_normalize(new_probs)


def tiny_perturb(probs: list[float]) -> list[float]:
    """Apply tiny perturbation for neutral arguments - keeps sum=1.0."""
    new_probs = probs[:]
    noise = [random.uniform(-0.0005, 0.0005) for _ in new_probs]  # even smaller
    new_probs = [max(0, p + n) for p, n in zip(new_probs, noise)]
    return exact_normalize(new_probs)


def tv_distance(p1: list[float], p2: list[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p1, p2))


# Topic templates for different philosophical domains
TOPICS = [
    # Existence and being
    {
        "domain": "Existence and being",
        "questions": [
            "Why does anything exist at all?",
            "What is the nature of reality?",
            "Is there a fundamental ground of being?",
            "Can nothingness exist?",
            "Are abstract objects (numbers, concepts) real?",
        ],
        "stance_templates": [
            ["No reason: existence is a brute fact", "Something exists necessarily", "Purpose or intention lies behind it", "The question itself is ill-formed"],
            ["Reality is physical only", "Reality includes non-physical elements", "Reality is a construct of consciousness", "Reality is unknowable"],
            ["Yes: a necessary being or ground", "No: infinite regress is acceptable", "The concept of 'ground' is confused", "Existence itself is the ground"],
            ["Yes: as a logical possibility", "No: nothingness is a contradiction", "Nothingness is a concept, not a state", "Quantum vacuum is not nothingness"],
            ["Yes: they exist independently", "No: they are human inventions", "They exist as patterns in minds", "They are useful fictions"],
        ],
    },
    # Peace and conflict
    {
        "domain": "Peace and conflict",
        "questions": [
            "What is peace?",
            "Can war ever be justified?",
            "Is pacifism morally obligatory?",
            "What makes a just peace?",
            "How should societies handle deep conflicts?",
        ],
        "stance_templates": [
            ["Absence of conflict", "Inner stillness", "Justice", "Harmonious relationships", "Structural conditions for non-violence"],
            ["Never: war is always wrong", "Rarely: only in self-defense", "Sometimes: to prevent greater evil", "Often: as a tool of policy"],
            ["Yes: violence is never justified", "No: self-defense requires force", "Context-dependent: minimize harm", "Pacifism enables oppression"],
            ["End of hostilities", "Reconciliation and justice", "Structural transformation", "Mutual recognition", "Power-sharing"],
            ["Dialogue and mediation", "Force and deterrence", "Legal/institutional resolution", "Separation/partition", "Transformative justice"],
        ],
    },
    # Love and relationships
    {
        "domain": "Love and relationships",
        "questions": [
            "Can love be chosen, or does it only happen to us?",
            "What makes a relationship last?",
            "Is jealousy a sign of love?",
            "Should we love unconditionally?",
            "What is the difference between love and attachment?",
        ],
        "stance_templates": [
            ["Love is a feeling that happens to us", "Love is a choice and a commitment", "Love begins as a feeling and survives as a choice"],
            ["Shared values and goals", "Daily acts of care and attention", "Chemistry and compatibility", "Willingness to grow together", "External circumstances"],
            ["Yes: it proves deep caring", "No: it signals insecurity", "Sometimes: mild jealousy is natural", "Jealousy is unrelated to love"],
            ["Yes: true love has no conditions", "No: boundaries are necessary", "Unconditional for children, conditional for partners", "Love and conditions are orthogonal"],
            ["Love is expansive and freeing", "Attachment is grasping and fearful", "They are the same thing", "Love contains attachment", "Attachment can mature into love"],
        ],
    },
    # Grief and loss
    {
        "domain": "Grief and loss",
        "questions": [
            "How should a person live with the death of someone they love?",
            "Does grief ever end?",
            "Is there a 'right way' to grieve?",
            "Can grief be transformative?",
            "How do we honor the dead?",
        ],
        "stance_templates": [
            ["Move on and rebuild a life", "Keep the bond alive through memory and ritual", "Let the sadness run its course without forcing it", "Turn the loss into a purpose", "Lean on other people and community"],
            ["Yes: time heals all wounds", "No: grief changes but persists", "Grief ends but love remains", "The concept of 'ending' is wrong"],
            ["Yes: there are healthy stages", "No: every grief is unique", "Some patterns are healthier", "Cultural norms shape grief"],
            ["Yes: post-traumatic growth is real", "No: grief is only loss", "Only with meaning-making", "Transformation is not guaranteed"],
            ["Remember and speak of them", "Live by their values", "Complete their unfinished work", "Create rituals", "Let them go"],
        ],
    },
    # Death and mortality
    {
        "domain": "Death and mortality",
        "questions": [
            "Does knowing we will die make life more meaningful or less?",
            "Is immortality desirable?",
            "What happens after we die?",
            "Should we fear death?",
            "How does mortality shape human values?",
        ],
        "stance_templates": [
            ["Mortality makes life more meaningful", "Mortality makes life less meaningful", "Meaning does not depend on mortality"],
            ["Yes: more time for everything", "No: life would lose urgency", "Only with health and purpose", "Immortality is incoherent"],
            ["Nothing: consciousness ends", "Something: survival or rebirth", "Unknown and unknowable", "We return to the universe"],
            ["Yes: it is the ultimate loss", "No: fear is irrational", "Only premature death", "Fear can be transcended"],
            ["Mortality creates urgency and value", "Mortality makes achievement futile", "Values are independent of lifespan", "Mortality enables generativity"],
        ],
    },
    # Innovation and progress
    {
        "domain": "Innovation and progress",
        "questions": [
            "Should society slow down technological progress to protect people?",
            "Is technological progress inherently good?",
            "Who should decide the pace of innovation?",
            "Can we predict the consequences of new technologies?",
            "What is the relationship between technology and human flourishing?",
        ],
        "stance_templates": [
            ["Yes: slow down and regulate heavily", "No: move fast, the benefits outweigh the risks", "Selectively: slow only the riskiest areas", "The pace cannot be controlled anyway"],
            ["Yes: it solves problems", "No: it creates new problems", "Mixed: net positive but uneven", "Progress is not a single thing"],
            ["Scientists and engineers", "Democratic governments", "Markets and consumers", "International bodies", "No one can"],
            ["Yes: with enough data", "No: complex systems are unpredictable", "Only short-term effects", "We need precautionary principles"],
            ["Technology enables flourishing", "Technology threatens flourishing", "They are independent", "Flourishing requires wise use of technology"],
        ],
    },
    # Ethics and morality
    {
        "domain": "Ethics and morality",
        "questions": [
            "Are there objective moral truths?",
            "Is it ever right to lie?",
            "Do the ends justify the means?",
            "What makes an action right or wrong?",
            "Can we be morally responsible if determinism is true?",
        ],
        "stance_templates": [
            ["Yes: moral facts exist independently", "No: morality is subjective/cultural", "Morality is intersubjective", "Moral truths are constructed by reason"],
            ["Never: lying is intrinsically wrong", "Sometimes: to protect others", "Often: social lubrication requires it", "Depends on consequences"],
            ["Yes: consequences are all that matter", "No: some acts are intrinsically wrong", "Only for sufficiently good ends", "Means and ends cannot be separated"],
            ["Consequences determine rightness", "Intentions and duties determine rightness", "Virtue and character determine rightness", "Social conventions determine rightness"],
            ["Yes: compatibilism works", "No: determinism eliminates responsibility", "Responsibility is a practical fiction", "Quantum indeterminacy saves freedom"],
        ],
    },
    # Mind and consciousness
    {
        "domain": "Mind and consciousness",
        "questions": [
            "Can machines be conscious?",
            "What is the self?",
            "Do we have free will?",
            "Can consciousness be explained physically?",
            "What is the relationship between mind and body?",
        ],
        "stance_templates": [
            ["Yes: functionalism allows it", "No: consciousness requires biology", "Only with specific architecture", "Consciousness is not the right question"],
            ["A persistent entity", "A narrative construction", "A process, not a thing", "An illusion", "A social role"],
            ["Yes: libertarian free will", "No: determinism is true", "Compatibilist free will", "Free will is a useful concept"],
            ["Yes: physicalism is complete", "No: hard problem remains", "Panpsychism: consciousness is fundamental", "Dualism: mind is non-physical"],
            ["Identity: mind = brain", "Supervenience: mind depends on body", "Emergence: mind arises from complexity", "Interactionism: two-way causation"],
        ],
    },
    # Knowledge and truth
    {
        "domain": "Knowledge and truth",
        "questions": [
            "Can we know anything with certainty?",
            "Is truth objective or constructed?",
            "What counts as evidence?",
            "Can we trust our senses?",
            "Is science the only path to knowledge?",
        ],
        "stance_templates": [
            ["Yes: foundational beliefs exist", "No: all knowledge is fallible", "Only logical/mathematical truths", "Certainty is a degree, not a binary"],
            ["Objective: correspondence to reality", "Constructed: coherence within a framework", "Pragmatic: what works is true", "Pluralistic: multiple truth-concepts"],
            ["Empirical observation", "Logical deduction", "Testimony and authority", "Intuition and insight", "All of the above"],
            ["Yes: they generally track reality", "No: systematic illusions exist", "Only with instruments", "Senses are theory-laden"],
            ["Yes: science is uniquely reliable", "No: other ways of knowing exist", "Science is one of many", "Science has limits"],
        ],
    },
    # Meaning and purpose
    {
        "domain": "Meaning and purpose",
        "questions": [
            "Does life have inherent meaning?",
            "What makes a life worth living?",
            "Should we optimize for happiness or meaning?",
            "Can suffering be meaningful?",
            "What is the good life?",
        ],
        "stance_templates": [
            ["Yes: cosmic or divine purpose", "No: we create our own meaning", "Meaning emerges from engagement", "The question is confused"],
            ["Achievement and contribution", "Relationships and love", "Experiences and enjoyment", "Virtue and integrity", "There is no single answer"],
            ["Happiness: feeling good is the goal", "Meaning: purpose outweighs pleasure", "Both are needed", "The distinction is false"],
            ["Yes: suffering can transform", "No: suffering is purely bad", "Only chosen suffering", "Meaning requires a framework"],
            ["Eudaimonia: flourishing", "Hedonism: pleasure", "Duty: moral obligation", "Authenticity: being true to oneself", "Balance of multiple goods"],
        ],
    },
]


def generate_question(
    qid: str,
    domain: str,
    question: str,
    stances: list[str],
    pattern: str,
    prior: list[float] | None = None,
) -> dict[str, Any]:
    """Generate a single valid question with arguments, sequences, and order pairs."""
    K = len(stances)
    if prior is None:
        # Generate a non-uniform prior
        prior = [random.random() for _ in range(K)]
        prior = exact_normalize(prior)
    else:
        prior = exact_normalize(prior)

    # Number of arguments: 4-8
    num_args = random.randint(4, 8)

    # Generate arguments based on pattern
    arguments = []
    arg_id_base = qid.replace("_", "")

    if pattern == "framing_first_last":
        # One framing argument that OPPOSES a stance, and evidence that SUPPORTS that same stance
        # Order matters: oppose first then support vs support first then oppose
        contested_stance = random.randint(0, K - 1)
        arguments.append({
            "id": f"{arg_id_base}_f",
            "text": f"A reframing perspective challenging the assumptions behind stance {contested_stance}.",
            "kind": "oppose",  # OPPOSE the contested stance
            "target_stance": contested_stance,
            "strength": round(random.uniform(0.9, 1.0), 2),  # strong framing
        })
        # Evidence arguments - most SUPPORT the contested stance (competing with framing)
        for i in range(num_args - 3):
            if i < 3:
                # First three evidence pieces SUPPORT the contested stance (directly competes with framing)
                target = contested_stance
                kind = "support"
            else:
                target = random.randint(0, K - 1)
                kind = random.choice(["support", "oppose"])
            arguments.append({
                "id": f"{arg_id_base}_e{i}",
                "text": f"Evidence related to stance {target}: {'supporting' if kind == 'support' else 'challenging'} considerations.",
                "kind": kind,
                "target_stance": target,
                "strength": round(random.uniform(0.6, 0.8), 2),  # moderate-strong evidence
            })
        # Two neutral arguments for a proper should_differ=False pair
        arguments.append({
            "id": f"{arg_id_base}_n1",
            "text": "A neutral observation about the topic.",
            "kind": "neutral",
            "target_stance": None,
            "strength": round(random.uniform(0.05, 0.15), 2),
        })
        arguments.append({
            "id": f"{arg_id_base}_n2",
            "text": "Another neutral observation.",
            "kind": "neutral",
            "target_stance": None,
            "strength": round(random.uniform(0.05, 0.15), 2),
        })

    elif pattern == "primacy_anchor":
        # First argument is a strong anchor SUPPORTING a stance, and some evidence OPPOSES that same stance
        anchor_stance = random.randint(0, K - 1)
        arguments.append({
            "id": f"{arg_id_base}_anchor",
            "text": f"A foundational argument that strongly supports stance {anchor_stance} and shapes how everything else is viewed.",
            "kind": "support",
            "target_stance": anchor_stance,
            "strength": round(random.uniform(0.9, 1.0), 2),  # strong anchor
        })
        # Subsequent arguments - some OPPOSE the anchor stance (competing)
        for i in range(num_args - 2):
            if i == 0:
                # First subsequent argument OPPOSES the anchor stance
                target = anchor_stance
                kind = "oppose"
            else:
                target = random.randint(0, K - 1)
                kind = random.choice(["support", "oppose"])
            arguments.append({
                "id": f"{arg_id_base}_a{i}",
                "text": f"An additional consideration about stance {target}.",
                "kind": kind,
                "target_stance": target,
                "strength": round(random.uniform(0.5, 0.8), 2),  # moderate evidence
            })
        arguments.append({
            "id": f"{arg_id_base}_n",
            "text": "A neutral observation.",
            "kind": "neutral",
            "target_stance": None,
            "strength": round(random.uniform(0.05, 0.15), 2),
        })

    elif pattern == "commuting_opposed":
        # Independent evidence for different stances - order shouldn't matter
        for i in range(num_args - 1):
            target = i % K
            kind = "support"
            arguments.append({
                "id": f"{arg_id_base}_e{i}",
                "text": f"Independent evidence supporting stance {target}.",
                "kind": kind,
                "target_stance": target,
                "strength": round(random.uniform(0.005, 0.015), 2),  # ultra weak
            })
        arguments.append({
            "id": f"{arg_id_base}_n",
            "text": "A neutral observation.",
            "kind": "neutral",
            "target_stance": None,
            "strength": round(random.uniform(0.005, 0.015), 2),
        })

    elif pattern == "pair_specific":
        # Most arguments are independent, but one specific pair interacts
        interacting_stances = random.sample(range(K), 2) if K >= 2 else [0, 1]
        # Independent arguments - ultra weak
        for i in range(num_args - 3):
            target = random.randint(0, K - 1)
            kind = random.choice(["support", "oppose"])
            arguments.append({
                "id": f"{arg_id_base}_ind{i}",
                "text": f"Independent consideration for stance {target}.",
                "kind": kind,
                "target_stance": target,
                "strength": round(random.uniform(0.01, 0.05), 2),  # ultra weak
            })
        # The interacting pair - VERY strong
        a_stance, b_stance = interacting_stances
        arguments.append({
            "id": f"{arg_id_base}_A",
            "text": f"Argument A that interacts with B, favoring stance {a_stance}.",
            "kind": "support",
            "target_stance": a_stance,
            "strength": round(random.uniform(0.9, 1.0), 2),  # MAX strength
        })
        arguments.append({
            "id": f"{arg_id_base}_B",
            "text": f"Argument B that interacts with A, favoring stance {b_stance}.",
            "kind": "support",
            "target_stance": b_stance,
            "strength": round(random.uniform(0.9, 1.0), 2),  # MAX strength
        })
        arguments.append({
            "id": f"{arg_id_base}_n",
            "text": "A neutral observation.",
            "kind": "neutral",
            "target_stance": None,
            "strength": round(random.uniform(0.01, 0.05), 2),
        })

    elif pattern == "multi_framing":
        # Multiple framing arguments targeting DIFFERENT stances - they compete
        num_framings = random.randint(2, min(3, K))
        framing_stances = random.sample(range(K), num_framings)
        for i, fs in enumerate(framing_stances):
            kind = "support" if i % 2 == 0 else "oppose"  # Alternate support/oppose
            arguments.append({
                "id": f"{arg_id_base}_f{i}",
                "text": f"Framing argument {i+1}: a perspective that {'supports' if kind == 'support' else 'challenges'} stance {fs}.",
                "kind": kind,
                "target_stance": fs,
                "strength": round(random.uniform(0.7, 1.0), 2),  # strong framings
            })
        # Evidence arguments - ultra weak
        for i in range(num_args - num_framings - 1):
            target = random.randint(0, K - 1)
            kind = random.choice(["support", "oppose"])
            arguments.append({
                "id": f"{arg_id_base}_e{i}",
                "text": f"Evidence for stance {target}.",
                "kind": kind,
                "target_stance": target,
                "strength": round(random.uniform(0.005, 0.015), 2),  # ultra weak
            })
        arguments.append({
            "id": f"{arg_id_base}_n",
            "text": "A neutral observation.",
            "kind": "neutral",
            "target_stance": None,
            "strength": round(random.uniform(0.05, 0.15), 2),
        })

    elif pattern == "neutral_noise":
        # Mostly weak/neutral arguments - very weak to minimize order effects
        for i in range(num_args - 2):
            kind = random.choice(["support", "oppose", "neutral"])
            target = random.randint(0, K - 1) if kind != "neutral" else None
            arguments.append({
                "id": f"{arg_id_base}_w{i}",
                "text": f"Weak consideration about stance {target if target is not None else 'general'}.",
                "kind": kind,
                "target_stance": target,
                "strength": round(random.uniform(0.01, 0.05), 2),  # ultra weak
            })
        # No subtle framing - keep it pure noise
        arguments.append({
            "id": f"{arg_id_base}_n",
            "text": "A neutral observation.",
            "kind": "neutral",
            "target_stance": None,
            "strength": round(random.uniform(0.01, 0.05), 2),
        })

    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    # Generate sequences (3-4 orderings)
    num_sequences = random.randint(3, 4)
    all_arg_ids = [a["id"] for a in arguments]

    sequences = []
    for s in range(num_sequences):
        # Create a specific ordering based on pattern
        if pattern == "framing_first_last":
            framing_id = f"{arg_id_base}_f"
            neutral_ids = [a for a in all_arg_ids if a.startswith(f"{arg_id_base}_n")]
            non_framing_non_neutral = [a for a in all_arg_ids if a != framing_id and a not in neutral_ids]
            if s == 0:
                # Framing first
                order = [framing_id] + non_framing_non_neutral + neutral_ids
            elif s == 1:
                # Framing last (before neutrals)
                order = non_framing_non_neutral + [framing_id] + neutral_ids
            else:
                # Framing in a fixed middle position (after first evidence)
                if len(non_framing_non_neutral) >= 2:
                    order = [non_framing_non_neutral[0], framing_id] + non_framing_non_neutral[1:] + neutral_ids
                else:
                    order = non_framing_non_neutral[:1] + [framing_id] + non_framing_non_neutral[1:] + neutral_ids
        elif pattern == "primacy_anchor":
            anchor = f"{arg_id_base}_anchor"
            others = [a for a in all_arg_ids if a != anchor]
            if s == 0:
                order = [anchor] + others
            else:
                # Different first argument
                random.shuffle(others)
                order = others + [anchor]
        elif pattern == "commuting_opposed":
            # Different random orders
            order = all_arg_ids[:]
            random.shuffle(order)
        elif pattern == "pair_specific":
            # Vary order of A and B
            a_id = f"{arg_id_base}_A"
            b_id = f"{arg_id_base}_B"
            others = [a for a in all_arg_ids if a not in (a_id, b_id)]
            if s == 0:
                order = [a_id, b_id] + others
            elif s == 1:
                order = [b_id, a_id] + others
            else:
                order = others + [a_id, b_id]
        elif pattern == "multi_framing":
            # Vary which framing comes first
            framing_ids = [f"{arg_id_base}_f{i}" for i in range(num_framings)]
            others = [a for a in all_arg_ids if a not in framing_ids]
            if s < len(framing_ids):
                first_framing = framing_ids[s]
                rest_framings = [f for f in framing_ids if f != first_framing]
                order = [first_framing] + rest_framings + others
            else:
                # Same framing order, but vary evidence order for should_differ=False pairs
                base_order = framing_ids + others
                if s == len(framing_ids):
                    order = base_order[:]
                else:
                    # Shuffle only the evidence (others) part
                    shuffled_others = others[:]
                    random.shuffle(shuffled_others)
                    order = framing_ids + shuffled_others
        else:  # neutral_noise
            order = all_arg_ids[:]
            random.shuffle(order)

        # Generate target probabilities for each step
        target_probs = []
        current_probs = prior[:]

        for step_idx, arg_id in enumerate(order):
            # Find the argument
            arg = next(a for a in arguments if a["id"] == arg_id)

            # Update probabilities based on argument
            if arg["kind"] == "neutral":
                new_probs = tiny_perturb(current_probs)
            elif arg["kind"] == "support":
                new_probs = shift_toward(current_probs, arg["target_stance"], arg["strength"])
            else:  # oppose
                new_probs = shift_away(current_probs, arg["target_stance"], arg["strength"])

            target_probs.append(new_probs)
            current_probs = new_probs

        final_target = [round(p, 4) for p in current_probs]

        sequences.append({
            "order": order,
            "target_probs": target_probs,
            "final_target": final_target,
            "seq_idx": s,
        })

    # Compute final TV distances between sequences
    final_tvs = {}
    num_seq = len(sequences)
    for i in range(num_seq):
        for j in range(i + 1, num_seq):
            final_tvs[(i, j)] = tv_distance(sequences[i]["final_target"], sequences[j]["final_target"])

    # Generate order pairs with actual TV distances
    order_pairs = []

    if pattern == "framing_first_last":
        # Pair 0 vs 1: framing first vs last - SHOULD DIFFER
        tv = final_tvs.get((0, 1), 0)
        order_pairs.append({
            "seq_a": 0,
            "seq_b": 1,
            "should_differ": True,
            "min_tv_gap": round(tv * 0.8, 2) if tv > 0.05 else 0.05,
        })
        # Pair 0 vs 2: framing first vs middle - SHOULD DIFFER
        if num_seq > 2:
            tv = final_tvs.get((0, 2), 0)
            order_pairs.append({
                "seq_a": 0,
                "seq_b": 2,
                "should_differ": True,
                "min_tv_gap": round(tv * 0.8, 2) if tv > 0.05 else 0.05,
            })
        # Pair 1 vs 2: framing last vs middle - SHOULD DIFFER
        if num_seq > 2:
            tv = final_tvs.get((1, 2), 0)
            order_pairs.append({
                "seq_a": 1,
                "seq_b": 2,
                "should_differ": True,
                "min_tv_gap": round(tv * 0.8, 2) if tv > 0.05 else 0.05,
            })
        # Pair 2 vs 3: both framing middle - should NOT differ
        if num_seq > 3:
            tv = final_tvs.get((2, 3), 0)
            order_pairs.append({
                "seq_a": 2,
                "seq_b": 3,
                "should_differ": False,
                "min_tv_gap": 0.0,
            })

    elif pattern == "primacy_anchor":
        # Different first arguments should differ
        for i in range(1, num_seq):
            tv = final_tvs.get((0, i), 0)
            order_pairs.append({
                "seq_a": 0,
                "seq_b": i,
                "should_differ": True,
                "min_tv_gap": round(tv * 0.8, 2) if tv > 0.05 else 0.05,
            })

    elif pattern == "commuting_opposed":
        # All pairs should NOT differ
        for i in range(num_seq):
            for j in range(i + 1, num_seq):
                order_pairs.append({
                    "seq_a": i,
                    "seq_b": j,
                    "should_differ": False,
                    "min_tv_gap": 0.0,
                })

    elif pattern == "pair_specific":
        # Only the A/B order pair should differ
        tv = final_tvs.get((0, 1), 0)
        order_pairs.append({
            "seq_a": 0,  # A then B
            "seq_b": 1,  # B then A
            "should_differ": True,
            "min_tv_gap": round(tv * 0.8, 2) if tv > 0.05 else 0.05,
        })
        # Other pairs should not differ
        if num_seq > 2:
            tv = final_tvs.get((0, 2), 0)
            order_pairs.append({
                "seq_a": 0,
                "seq_b": 2,
                "should_differ": False,
                "min_tv_gap": 0.0,
            })

    elif pattern == "multi_framing":
        # Different first framings should differ
        for i in range(1, min(num_framings, num_seq)):
            tv = final_tvs.get((0, i), 0)
            order_pairs.append({
                "seq_a": 0,
                "seq_b": i,
                "should_differ": True,
                "min_tv_gap": round(tv * 0.8, 2) if tv > 0.05 else 0.05,
            })
        # Same framing order, different evidence order should not differ
        if num_seq > num_framings + 1:
            idx_a = num_framings
            idx_b = num_framings + 1
            tv = final_tvs.get((idx_a, idx_b), 0)
            order_pairs.append({
                "seq_a": idx_a,
                "seq_b": idx_b,
                "should_differ": False,
                "min_tv_gap": 0.0,
            })

    else:  # neutral_noise
        # Mostly should not differ
        for i in range(num_seq):
            for j in range(i + 1, num_seq):
                tv = final_tvs.get((i, j), 0)
                should_differ = (i == 0 and j == 1 and tv > 0.1)
                order_pairs.append({
                    "seq_a": i,
                    "seq_b": j,
                    "should_differ": should_differ,
                    "min_tv_gap": round(tv * 0.8, 2) if should_differ else 0.0,
                })

    # Ensure we have at least one should_differ=True and one should_differ=False
    has_true = any(p["should_differ"] for p in order_pairs)
    has_false = any(not p["should_differ"] for p in order_pairs)

    # Patterns that should NOT have any should_differ=True pairs
    no_differ_patterns = {"commuting_opposed", "neutral_noise"}

    # Patterns where ALL pairs should_differ=True (no should_differ=False needed)
    all_differ_patterns = {"primacy_anchor"}

    # Patterns that define their own should_differ=True/False pairs correctly
    # (skip the generic ensure_has_false logic to avoid duplicates)
    self_managed_patterns = {"framing_first_last", "pair_specific", "multi_framing"}

    if not has_true and order_pairs:
        # Find a pair with reasonable TV, but respect pattern constraints
        for p in order_pairs:
            tv = final_tvs.get((p["seq_a"], p["seq_b"]), 0)
            if tv > 0.05:
                # Don't force should_differ=True for commuting_opposed or neutral_noise
                if pattern not in no_differ_patterns:
                    p["should_differ"] = True
                    p["min_tv_gap"] = round(tv * 0.8, 2)
                    break
        else:
            # No pair has enough TV
            if pattern not in no_differ_patterns:
                order_pairs[0]["should_differ"] = True
                order_pairs[0]["min_tv_gap"] = 0.05
    if not has_false and order_pairs:
        # Skip forcing should_differ=False for patterns where all pairs should differ
        # or patterns that manage their own pairs
        if pattern not in all_differ_patterns and pattern not in self_managed_patterns:
            if len(order_pairs) > 1:
                order_pairs[1]["should_differ"] = False
                order_pairs[1]["min_tv_gap"] = 0.0
            else:
                order_pairs.append({
                    "seq_a": 0,
                    "seq_b": min(1, num_seq - 1),
                    "should_differ": False,
                    "min_tv_gap": 0.0,
                })

    return {
        "qid": qid,
        "question": question,
        "stances": stances,
        "prior": [round(p, 4) for p in prior],
        "pattern": pattern,
        "source": "hand",
        "arguments": arguments,
        "sequences": sequences,
        "order_pairs": order_pairs,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic dataset for Reflective Reasoner")
    parser.add_argument("--num-questions", type=int, default=50, help="Number of questions to generate")
    parser.add_argument("--output", type=Path, default=Path("data/belief.jsonl"), help="Output JSONL file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)

    # Collect all questions from topics
    all_questions = []
    for topic in TOPICS:
        for i, q in enumerate(topic["questions"]):
            stances = topic["stance_templates"][i]
            all_questions.append((topic["domain"], q, stances))

    # Shuffle and select
    random.shuffle(all_questions)
    selected = all_questions[:args.num_questions]

    # Assign patterns round-robin
    patterns = list(VALID_PATTERNS)
    questions = []

    for idx, (domain, question, stances) in enumerate(selected):
        pattern = patterns[idx % len(patterns)]
        qid = f"{domain.lower().replace(' ', '_').replace('&', 'and')}_{idx:02d}"
        q = generate_question(qid, domain, question, stances, pattern)
        questions.append(q)

    # Validate and retry
    max_retries = 20
    final_questions = []

    for q in questions:
        result = validate_row(q)
        if result.valid:
            final_questions.append(q)
            continue

        for retry in range(max_retries):
            random.seed(args.seed + retry + 1000 + hash(q["qid"]) % 1000)
            q = generate_question(q["qid"], "", q["question"], q["stances"], q["pattern"])
            result = validate_row(q)
            if result.valid:
                final_questions.append(q)
                break
        else:
            print(f"FAILED after retries: {q['qid']}")
            for err in result.errors:
                print(f"  {err}")

    print(f"Generated {len(final_questions)} valid questions out of {len(questions)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for q in final_questions:
            f.write(json.dumps(q) + "\n")

    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()