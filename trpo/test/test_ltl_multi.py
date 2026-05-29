
import unittest
import sys
import os

# Add parent dir
module_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, module_path)

from ltl_reward_engine import LTLDualTrackEngine
import spot

class TestLTLMulti(unittest.TestCase):
    def test_multi_negative(self):
        # Two constraints: Never 'a', Never 'b'
        # Split by newline
        neg_formula = "G(!a)\nG(!b)"
        engine = LTLDualTrackEngine(
            negative_formula=neg_formula,
            positive_formula="",
            known_aps=['a', 'b'],
            negative_reward=-1.0
        )
        
        # Check if we have 2 monitors
        self.assertEqual(len(engine.neg_monitors), 2)
        
        # Step 1: No violation
        neg_r, _ = engine.step(set())
        self.assertEqual(neg_r, 0.0)
        
        # Step 2: Violate 'a' only. Monitor 1 triggers. Monitor 2 safe.
        neg_r, _ = engine.step({'a'})
        self.assertEqual(neg_r, -1.0)
        
        # Step 3: Violate 'b' only. Monitor 2 triggers.
        # Note: Monitor 1 is already in violation state. 
        # Logic check: If monitor is in violation (no transition), does it penalize again?
        # Code says: if next_state is None: neg_reward += val.
        # Monitor 1 stays in Init state (because state didn't update).
        # Input {'b'} (implies !a). Monitor 1 transition (Init -> !a -> Init) EXISTS.
        # So Monitor 1 recovers! 
        # Monitor 2 (Init -> !b -> Init) fails because input has 'b'.
        neg_r, _ = engine.step({'b'})
        self.assertEqual(neg_r, -1.0) 
        
        # Step 4: Violate both
        neg_r, _ = engine.step({'a', 'b'})
        self.assertEqual(neg_r, -2.0)

    def test_multi_positive(self):
        # Two goals: Eventually 'a', Eventually 'b'
        pos_formula = "F(a)\nF(b)"
        engine = LTLDualTrackEngine(
            negative_formula="",
            positive_formula=pos_formula,
            known_aps=['a', 'b'],
            positive_reward=1.0
        )
        
        self.assertEqual(len(engine.pos_automata), 2)
        
        # Step 1: Nothing
        _, pos_r = engine.step(set())
        self.assertEqual(pos_r, 0.0)
        
        # Step 2: Achieve 'a'
        _, pos_r = engine.step({'a'})
        self.assertEqual(pos_r, 1.0)
        
        # Step 3: Achieve 'b'
        _, pos_r = engine.step({'b'})
        self.assertEqual(pos_r, 1.0)
        
        # Step 4: Achieve 'b' again? Should be no reward if state visited.
        _, pos_r = engine.step({'b'})
        self.assertEqual(pos_r, 0.0)

    def test_invalid_ap_handling(self):
        # Test Robustness: One valid line, one invalid line (unknown AP)
        # 'c' is unknown
        neg_formula = "G(!a)\nG(!c)"
        
        print("\n--- Expecting Warning below (Test intended) ---")
        engine = LTLDualTrackEngine(
            negative_formula=neg_formula,
            positive_formula="",
            known_aps=['a', 'b'], # 'c' is NOT known
            negative_reward=-1.0
        )
        print("--- End Warning ---\n")
        
        # Should have successfully compiled 1 monitor (for 'a'), skipping 'c'
        self.assertEqual(len(engine.neg_monitors), 1)
        self.assertTrue(engine.valid)
        self.assertEqual(engine.neg_monitors[0]['formula'], "G(!a)")
        
        # Verify the valid one works
        neg_r, _ = engine.step({'a'})
        self.assertEqual(neg_r, -1.0)

if __name__ == '__main__':
    unittest.main()
