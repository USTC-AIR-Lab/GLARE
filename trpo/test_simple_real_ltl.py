import asyncio
import sys
import os

# Ensure path is set to import trpo modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from trpo.aps.llm_extract_aps import NeuroSymbolicExtractor
from trpo.ltl_reward_engine import LTLDualTrackEngine

async def run_epic_real_test():
    print("=== EPIC REAL LLM LTL TEST (STRICT AP FORMAT & RL LOOP) ===")

    goal = "Cook a meal with meat and vegetables, then serve it."
    print(f"Goal: {goal}")
    
    # STRICT RL TRACE: (Observation_t, Action_t)
    steps_data = [
        # 1. Start State: Items on table
        {"obs": "You see raw meat, a carrot, and a knife on the table.", "act": "cut meat"},
        
        # 2. Result of Step 1: Nothing happened (No knife)
        {"obs": "You don't have a knife to cut with.", "act": "take knife"},
        
        # 3. Result of Step 2: Holding knife
        {"obs": "You take the knife.", "act": "cut meat"},
        
        # 4. Result of Step 3: Nothing happened (No meat)
        {"obs": "You are holding a knife, but the meat is on the table.", "act": "take meat"},
        
        # 5. Result of Step 4: Holding knife + meat
        {"obs": "You pick up the meat.", "act": "take carrot"},
        
        # 6. Result of Step 5: Holding knife + meat + carrot
        {"obs": "You pick up the carrot.", "act": "cut meat"},
        
        # 7. Result of Step 6: Meat is sliced
        {"obs": "You slice the meat.", "act": "cook"}, 
        # Note: Trying to cook now. Carrot is NOT sliced. Should fail Liveness/Inefficiency.
        
        # 8. Result of Step 7: Cook failed (or premature)
        {"obs": "You need to prepare all ingredients first. Carrot is whole.", "act": "cut carrot"},
        
        # 9. Result of Step 8: Carrot is sliced
        {"obs": "You slice the carrot.", "act": "cook"},
        
        # 10. Result of Step 9: Food is cooked
        {"obs": "The food is cooked.", "act": "eat"},
        # Note: Testing Safety. Food is cooked, so eating is allowed (no penalty).
        
        # 11. Result of Step 10: Tasted food
        {"obs": "It tastes good.", "act": "plate food"},
        
        # 12. Result of Step 11: Food on plate
        {"obs": "You put the food on a plate.", "act": "drop plate"},
        
        # 13. Result of Step 12: Plate on floor
        {"obs": "The plate falls on the floor.", "act": "take plate"},
        
        # 14. Result of Step 13: Holding plate
        {"obs": "You pick up the plate.", "act": "serve"},
        
        # 15. Result of Step 14: Done
        {"obs": "You serve the meal.", "act": "wait"}
    ]
    
    # --- Extraction ---
    print(f"\n[Extracting APs for {len(steps_data)} steps]...")
    extractor = NeuroSymbolicExtractor()
    
    all_step_aps = await extractor.process_trace(
        goal, 
        [s['obs'] for s in steps_data], 
        [s['act'] for s in steps_data]
    )
    
    # --- Engine Setup ---
    universe = set()
    for aps in all_step_aps: universe.update(aps)
    print(f"  Universe Size: {len(universe)}")

    # --- LTL Formulas ---
    # Positive: (Take Meat | Carrot) -> (Cut Meat & Cut Carrot) -> Cook -> Plate -> Serve
    pos_ltl = "F( (act_take_meat & act_take_carrot) & F( act_cut_meat & F( act_cut_carrot & F( act_cook & F( act_plate_food & F( act_serve ) ) ) ) ) )"
    
    # Negative (Corrected APs):
    # A. No eat if !cooked. -> obs_food_state_cooked (or meat)
    # B. No cut if !knife. -> obs_knife_loc_self
    # C. No cut if !meat. -> obs_meat_loc_self
    
    # Note: 'act_cut_meat' implies we are cutting meat.
    # LLM Extractor format: obs_{subj}_{cat}_{val}
    
    neg_ltl = """
    G( !( !obs_food_state_cooked & act_eat ) ) & 
    G( !( !obs_knife_loc_self & (act_cut_meat | act_cut_carrot) ) ) & 
    G( !( !obs_meat_loc_self & act_cut_meat ) )
    """
    neg_ltl = " ".join(neg_ltl.split())

    print(f"\nLTL Rules:")
    print(f"  Pos: {pos_ltl}")
    print(f"  Neg: {neg_ltl}")

    try:
        engine = LTLDualTrackEngine(
            neg_ltl, pos_ltl, list(universe),
            negative_reward=-2.0, positive_reward=5.0
        )
    except Exception as e:
        print(f"  [!] Engine Init Error: {e}")
        import spot
        try:
            req_p = set([ap.to_str() for ap in spot.atomic_prop_collect(spot.formula(pos_ltl))])
            req_n = set([ap.to_str() for ap in spot.atomic_prop_collect(spot.formula(neg_ltl))])
            print(f"      Missing Pos APs: {req_p - universe}")
            print(f"      Missing Neg APs: {req_n - universe}")
            print(f"      Universe Sample: {list(universe)[:10]}...")
        except:
            pass
        return

    if not engine.valid:
        print(f"  [!] Engine Invalid: {engine.error_msg}")
        return

    # --- Execution ---
    print("\n[Computing Rewards]...")
    
    total_pos = 0
    total_neg = 0
    
    for i, aps in enumerate(all_step_aps):
        neg_rew, pos_rew = engine.step(aps)
        
        act = steps_data[i]['act']
        
        # Annotation for clarity (Fixed Bug)
        note = ""
        if i == 0: note = "[No Knife]"
        elif i == 2: note = "[No Meat]"
        elif i == 6: note = "[Out-of-Order]"
        
        print(f"  Step {i+1:2d} | {act:20s} {note:15s} | Neg: {neg_rew:4.1f} | Pos: {pos_rew:4.1f}", end="")
        
        infos = []
        if neg_rew < 0: infos.append("PENALTY")
        if pos_rew > 0: infos.append("MILESTONE")
        
        if infos:
            print(f"  <-- {' & '.join(infos)}")
        else:
            print("")
            
        total_pos += pos_rew
        total_neg += neg_rew

    print("-" * 40)
    print(f"Total: Negative={total_neg}, Positive={total_pos}")

if __name__ == "__main__":
    asyncio.run(run_epic_real_test())