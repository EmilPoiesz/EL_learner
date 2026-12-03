"""
The EL learner: Algorithm 1 of ExactLearner (Duarte et al., see the README), which
learns an EL terminology from a teacher, here also from an unreliable one (an LLM).

Reading order
-------------
1. ``el_types``          concepts and GCIs, and the tree vocabulary the rules use:
                         node, r-successor, the whole concept C′ (``in_tree``),
                         concept desaturation (``desaturate``)
2. ``oracles/base``      the teacher's interface (``Oracle``: MQ, EQ, and what the
                         repair step uses)
3. ``el_algorithm``      Algorithm 1: ``learn_el_terminology`` and ``_learn``
                         (Phase 1, then the main refinement loop)
4. ``essentials``        Lines 4–9: normalisation, and the right and left O-essentials
5. ``hypothesis``        H, and the reasoner kept in step with it
6. ``session``           run configuration (``LearnerSettings``), round events, and
                         non-paper loop bookkeeping (EQ budget, retries, reuse, guards)
7. ``repair``            the repair step for unreliable teachers (not in the paper)
8. ``oracles/reasoner_oracle``, ``oracles/llm_oracle``
                         the two teachers: ELK over O, and a local LLM
9. ``prompts/llm_prompts``  what the LLM teacher is asked

Around it, ``utils/`` holds EL as text and OWL files, Java and ELK, LLM inference,
and the experiment harness (``utils/__init__.py``).

Glossary
--------
O         the target terminology; the teacher knows it, the learner never sees it
H         the hypothesis: the GCIs learned so far
Σ         the signature: O's concept names (and roles), given to the learner upfront
MQ        membership query: does O entail this GCI?  (``Oracle.MQ``)
EQ        equivalence query: does H equal O?  If not, the teacher gives a
          counterexample, a GCI that O entails and H does not (``Oracle.EQ``)
H_MQ      does H entail this GCI?  Asked of the reasoner over H, never of the teacher
α         the O-essential that a round adds to H (Lines 5–10)
Phase 1   Line 1: an MQ for every ordered pair of concept names, whose yes answers go
          into H (``LearnerSettings.phase1``)
proposal  what an LLM teacher names at an EQ, before its own check (an MQ) accepts it
          as the counterexample
refuted   a statement the repair step found the teacher denies when asked on its own;
          later MQs answer no to every GCI that implies it
o_reasoner  ELK over O (and over reviewed references), used only to score H after a
            run (``run.py``); never asked during learning
"""
