import logging
import subprocess

from py4j.java_gateway import JavaGateway, GatewayParameters

from learner.el_types import GCI
from utils.reasoning.java_utils import (
    OntologyInfo,
    encode,
    find_java,
    load_ontology as _load_ontology,
    start_gateway,
)

logger = logging.getLogger(__name__)


class ELKReasoner:
    """
    An ELK reasoner in its own Java process (OWLGateway, reached over py4j).

    It reasons over the GCIs given to it (``add``, ``reset``) or over an ontology
    file (``load_ontology``), and answers ``entails(gci)``.  It serves as:
      - the H-reasoner: an oracle hands one to the learner (``Oracle.h_reasoner``),
        whose ``Hypothesis`` keeps it in step with H and asks it.  The oracle may
        ask it too (the LLM oracle's MQs skip what H already implies);
      - the ELK teacher's O-reasoner over the target file (``ReasonerOracle``);
      - the O-reasoner over O and reviewed references when scoring (``run.py``, ``utils.experiment.evaluation``).
    """

    def __init__(self, classpath: str):
        self._java_proc = subprocess.Popen(
            [find_java(), "-cp", classpath, "OWLGateway", "0"],  # "0" → OS assigns a free port
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        # From here on a Java process runs: if connecting to it fails, stop it.
        try:
            port = start_gateway(self._java_proc)
            self._gw = JavaGateway(
                gateway_parameters=GatewayParameters(port=port, eager_load=True),
                callback_server_parameters=None,
            )
        except BaseException:
            self.close()
            raise
        self._owl = self._gw.entry_point
        # Positive-only cache: EL entailment is monotone, so a GCI entailed by H
        # remains entailed after any further axiom is added — cached True values
        # never go stale.
        self._entailed_cache: set[GCI] = set()

    def load_ontology(self, path: str) -> OntologyInfo:
        """Reason over the ontology file at *path* (read by the OWL API) instead of H."""
        self._entailed_cache.clear()
        return _load_ontology(self._owl, path)

    def add(self, gci: GCI) -> None:
        self._owl.add_gci(encode(gci.lhs), encode(gci.rhs))

    def reset(self, axioms) -> None:
        """Replace the reasoner's ontology with *axioms* (no new JVM).  For the learner's
        ``Hypothesis``: at the start of a run, and for the repair step, which weakens H
        and checks subsets of it."""
        self._owl.clear()
        self._entailed_cache.clear()
        for g in axioms:
            self.add(g)

    def entails(self, gci: GCI) -> bool:
        if gci in self._entailed_cache:
            return True
        result = self._owl.entails(encode(gci.lhs), encode(gci.rhs))
        if result:
            self._entailed_cache.add(gci)
        return result

    def __call__(self, gci: GCI) -> bool:
        return self.entails(gci)

    def close(self) -> None:
        """Stop the gateway and its Java process (also after a failed start)."""
        try:
            if hasattr(self, "_gw"):
                self._gw.close()
        except Exception:
            logger.debug("Error closing py4j gateway", exc_info=True)
        try:
            self._java_proc.terminate()
            try:
                self._java_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._java_proc.kill()
                self._java_proc.wait(timeout=2)
        except Exception:
            logger.debug("Error terminating Java process", exc_info=True)

    def __enter__(self) -> "ELKReasoner":
        return self

    def __exit__(self, *args) -> None:
        self.close()