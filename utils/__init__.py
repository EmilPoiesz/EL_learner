"""
Everything around the learner, by role:

  el/          EL concepts and GCIs as text (Manchester syntax) and OWL ontology files
  reasoning/   Java and the ELK reasoner (``ELKReasoner``), reached over py4j
  llm/         local LLM inference (vLLM / HuggingFace), cached query client, and cache
  experiment/  CLI flags, JSON configs, scoring, console reporting, and JSON persistence

el/ and reasoning/ need only ``learner.el_types``, llm/ nothing from the learner; the
teachers in ``learner/oracles`` use these three.  experiment/ runs on top of the
learner (``run.py`` and the scripts use it).

These ``__init__`` files import nothing: ``python -m utils.experiment.config_schema``
runs on cluster login nodes whose python3 is old.
"""
