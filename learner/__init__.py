"""
The EL learner: Algorithm 1 of ExactLearner (Duarte et al., see the README), which
learns an EL terminology from a teacher, here also from an unreliable one (an LLM).

Reading order
-------------
1. ``el_types``          core EL data structures (``ELConcept``, ``GCI``) and pure
                         structural algebra (conjunction, structural subsumption)
2. ``oracles/base``      the teacher's interface (``Oracle``: MQ, EQ, and what the
                         repair step uses)
3. ``el_algorithm``      Algorithm 1: ``learn_el_terminology`` and ``_learn``
                         (Phase 1, then the main refinement loop)
4. ``loop_control``      ``LoopControl`` (EQ budget, failed-EQ tolerance, progress
                         guards, repair hooks, ``RoundEvent`` emission), plus
                         ``LearnerSettings`` and ``LearningResult``
5. ``essentials``        Lines 4–9: normalisation, right and left O-essentials, and
                         concept-tree rewriting helpers (``desaturate``, ``in_tree_below``)
6. ``hypothesis``        H, the reasoner kept in step with it, and ``Hypothesis.minimise``
7. ``repair``            hypothesis repair for unreliable teachers (not in the paper)
8. ``oracles/reasoner_oracle``, ``oracles/llm_oracle``
                         the two teachers: ELK over O, and a local LLM
9. ``prompts/llm_prompts``, ``prompts/counterexample_parser``
                         what the LLM teacher is asked, and how its counterexample
                         replies are extracted and repaired

Around it, ``utils/`` holds EL as text and OWL files, Java and ELK, LLM inference,
and the experiment harness (``utils/__init__.py``).

Glossary
--------
O         the target terminology; the teacher knows it, the learner never sees it
H         the hypothesis: the GCIs learned so far
Σ         the signature: O's concept names (and roles), given to the learner upfront
MQ        membership query: does O entail this GCI?  (``Oracle.MQ``)
EQ        equivalence query: does H equal O?  If not, the teacher gives a
          counterexample, a GCI that O entails and H does not (``Oracle.EQ``, which
          answers an ``EQAnswer``; in a run with repair it can also answer that a
          repair during the EQ changed H)
H_MQ      does H entail this GCI?  Asked of the reasoner over H, never of the teacher
MQ_without_H
          the teacher's answer to a GCI on its own, without what it knows about H: the
          repair step's question (``Oracle.MQ_without_H``)
α         the O-essential that a round adds to H (Lines 5–10)
Phase 1   Line 1: an MQ for every ordered pair of concept names, whose yes answers go
          into H (``LearnerSettings.phase1``)
proposal  π: what an LLM teacher names at an EQ, before its own check (an MQ) accepts
          it as the counterexample.  A proposal that already follows from H goes to the
          repair step (``learner/repair.py``)
refuted   ρ: a statement the repair step found the teacher denies when asked on its own;
          later MQs answer no to every GCI that implies one.  𝑅 is the list of them
          (``Oracle.refuted``)
o_reasoner  ELK over O (and over reviewed references), used only to score H after a
            run (``run.py``); never asked during learning
"""
