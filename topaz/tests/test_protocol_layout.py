"""The protocols keep their methods inside their classes.

A reformat once left every method of ProtTopazBase, TopazProtTraining and TopazProtPicking at column 0: the module
still compiled, but the classes had no _defineParams nor steps (and picking also lost TopazStreamingBase). These
check what the protocols must have, so such a change fails here first.
"""
import ast
import os
import unittest

import topaz.protocols as protocols
from topaz.protocols.protocol_streaming_base import TopazStreamingBase

FOLDER = os.path.dirname(protocols.__file__)
FILES = ("protocol_base.py", "protocol_topaz_picking.py", "protocol_topaz_training.py", "protocol_topaz_import.py")


class TestProtocolLayout(unittest.TestCase):

    def testNoMethodLeftOutsideItsClass(self):
        for name in FILES:
            with open(os.path.join(FOLDER, name)) as source:
                tree = ast.parse(source.read())
            loose = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.args.args and node.args.args[0].arg in ("self", "cls")]
            self.assertEqual(loose, [], "%s has methods outside their class: %s" % (name, loose))

    def testTheProtocolsHaveTheirSteps(self):
        for protocol in (protocols.TopazProtPicking, protocols.TopazProtTraining):
            for method in ("_defineParams", "_insertAllSteps"):
                self.assertTrue(hasattr(protocol, method), "%s lacks %s" % (protocol.__name__, method))
        self.assertIn(TopazStreamingBase, protocols.TopazProtPicking.__mro__)

    def testTrainingHasTheStreamingHelpersItCalls(self):
        # Training's convertInputStep calls _streamingMustStop while it waits for coordinates: without
        # TopazStreamingBase it failed with "'TopazProtTraining' object has no attribute '_streamingMustStop'".
        self.assertIn(TopazStreamingBase, protocols.TopazProtTraining.__mro__)
