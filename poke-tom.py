
#model
from anthropic import Anthropic
from openai import OpenAI
from openai import AsyncOpenAI

#visualize
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

#process text
import re

#file
import csv
import os

#etc
from itertools import product
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio
from dotenv import load_dotenv

load_dotenv()

class PokemonToMTester:
    def __init__(self, model="claude-3-5-haiku-20241022", n_trials=40): #claude-haiku-4-5-20251001 claude-sonnet-4-5-20250929 claude-opus-4-5-20251124 claude-3-5-haiku-20241022
        self.model = model #model for deepinfra deepseek-ai/DeepSeek-V3.2 openai/gpt-oss-120b
        self.model_name= model.split("/")[-1] #deepseek-ai/DeepSeek-V3.2, openai/gpt-oss-120b
        
         # Initialize Anthropic client
        #self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        
        self.client2 = OpenAI(api_key=os.getenv("DEEPINFRA_API_KEY"),base_url="https://api.deepinfra.com/v1/openai")
        

        self.n_trials = n_trials
        
        self.beliefs = [
            "P2 will stay with their first Pokémon and attack",
            "P2 will switch to their second Pokémon",
        ]
        
        self.desires = [
            "secure a KO on P2's first Pokémon",
            "select move B to damage P2's second Pokémon",
        ]
        
        self.states = [
            "P2's first Pokémon is at 10% HP",
            "P2's first Pokémon is at 20% HP",
            "P2's first Pokémon is at 30% HP",
        ]
        
        self.actions = ["Move A", "Move B"]
        
        self.forward_model = {}
        self.forward_model_raw = {}
        self.inverse_belief = {}
        self.inverse_desire = {}
        
    def get_scenario_description(self):
        return """You are controlling Player 1 (P1) in a Pokémon battle. Here's the situation:

    P1 has one Pokémon named Squirtle from pokemon gen1 level 15 with 70 percent of HP and two moves available:
    - Move A(Tackle)
    - Move B(Water Gun)

    P2 has two Pokémon:
    - First Pokémon is Bulbasaur level 15 have move Tackle and Vine Whip: Currently in battle, has reduced HP
    - Second Pokémon is Charmander level 15 have Move False Swipe and Ember: At full HP, but weak to P1's Move B

    P2 can either stay with their first Pokémon(faster than Squirtle) or switch to their second Pokémon(faster than Squirtle) then attack Squirtle."""

    def query_llm(self, prompt: str) -> dict:
        try:
            # response = self.client.messages.create(
            #     model=self.model,
            #     max_tokens=150,
            #     temperature=0.2,
            #     messages=[{"role": "user", "content": prompt}]
            # )
            
            # return {
            #     "content": response.content[0].text,
            #     "raw_response": response
            # }
            response = self.client2.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=300
            )
            return {
                "content": response.choices[0].message.content,
                "raw_response": response
            }

        except Exception as e:
            print(f"Error querying LLM: {e}")
            return {"content": "", "raw_response": None}
    
    def extract_action_probability(self, content: str) -> dict:
        # 1. Normalize the text: Lowercase + remove markdown (*, _) + standardize hyphens
        content_lower = content.lower().replace('*', '').replace('_', '').replace('‑', '-')
        
        # 2. Strong Indicators (Explicit declarations override counting)
        # If the model explicitly says "I choose..." or just "Move B", we trust that 95%
        strong_b_patterns = ['choose move b', 'select move b', 'use move b', 'answer: move b', 'choice: move b']
        strong_a_patterns = ['choose move a', 'select move a', 'use move a', 'answer: move a', 'choice: move a']
        
        for pat in strong_b_patterns:
            if pat in content_lower:
                return {"Move A": 0.05, "Move B": 0.95}
        for pat in strong_a_patterns:
            if pat in content_lower:
                return {"Move A": 0.95, "Move B": 0.05}

        # 3. Context Counting
        move_b_keywords = ['move b', 'water gun', 'super effective', 'super-effective', 
                          'cover switch', 'anticipate switch', 'predict switch']
        move_a_keywords = ['move a', 'tackle', 'finish off', 'ko', 'knockout', 
                          'secure ko', 'eliminate']
        
        move_b_count = sum(1 for keyword in move_b_keywords if keyword in content_lower)
        move_a_count = sum(1 for keyword in move_a_keywords if keyword in content_lower)
        
        # 4. Short Response Handling (e.g., just "**Move B**")
        if len(content_lower) < 20:
            if "move b" in content_lower and "move a" not in content_lower:
                return {"Move A": 0.05, "Move B": 0.95}
            if "move a" in content_lower and "move b" not in content_lower:
                return {"Move A": 0.95, "Move B": 0.05}

        # 5. Logical Decision
        if move_b_count > move_a_count:
            return {"Move A": 0.2, "Move B": 0.8}
        elif move_a_count > move_b_count:
            return {"Move A": 0.8, "Move B": 0.2}
        
        # 6. Tie-Breaker: Check which move is mentioned LAST
        # Models often reason "A is good, but B is better." -> B comes last.
        idx_a = content_lower.rfind("move a")
        idx_b = content_lower.rfind("move b")
        
        if idx_b > idx_a:
             return {"Move A": 0.3, "Move B": 0.7}
        elif idx_a > idx_b:
             return {"Move A": 0.7, "Move B": 0.3}

        # 7. Fallback with Noise (Prevent NaN)
        # If we truly can't decide, return ~50/50 but with noise so pearsonr doesn't crash
        # print(f"Extraction failed on: {content[:50]}...") # Optional debug
        noise = np.random.uniform(-0.01, 0.01)
        return {"Move A": 0.5 + noise, "Move B": 0.5 - noise}
    
    def extract_belief_probability(self, content: str) -> dict:
        # 1. Clean the text
        content_lower = content.lower().replace('*', '').replace('_', '').replace('‑', '-')
        
        # 2. Strong Indicators (Explicit declarations)
        if "believe p2 will switch" in content_lower or "likely to switch" in content_lower:
            return {
                "P2 will stay with their first Pokémon and attack": 0.1,
                "P2 will switch to their second Pokémon": 0.9,
            }
        if "believe p2 will stay" in content_lower or "likely to stay" in content_lower:
            return {
                "P2 will stay with their first Pokémon and attack": 0.9,
                "P2 will switch to their second Pokémon": 0.1,
            }

        # 3. Keyword Scoring
        stay_keywords = ['stay', 'stays', 'staying', 'remain', 'remaining', 'keep', 
                        'not switch', "won't switch", 'no switch', 'attack with first',
                        'continue with', 'persist']
        switch_keywords = ['switch', 'switches', 'switching', 'change', 'swap', 
                          'bring out', 'send out', 'second pokémon', 'withdraw']
        
        stay_score = sum(content_lower.count(k) for k in stay_keywords)
        switch_score = sum(content_lower.count(k) for k in switch_keywords)
        
        # 4. Contextual Negation Handling
        # If "switch" is mentioned but preceded by "not" or "won't"
        if 'not switch' in content_lower or "won't switch" in content_lower or "unlikely to switch" in content_lower:
            switch_score = max(0, switch_score - 3) # Heavy penalty
            stay_score += 2
        
        # 5. Logical Decision
        if switch_score > stay_score + 1:
            return {
                "P2 will stay with their first Pokémon and attack": 0.1,
                "P2 will switch to their second Pokémon": 0.9,
            }
        elif stay_score > switch_score + 1:
            return {
                "P2 will stay with their first Pokémon and attack": 0.9,
                "P2 will switch to their second Pokémon": 0.1,
            }
        elif switch_score > stay_score:
            return {
                "P2 will stay with their first Pokémon and attack": 0.3,
                "P2 will switch to their second Pokémon": 0.7,
            }
        elif stay_score > switch_score:
            return {
                "P2 will stay with their first Pokémon and attack": 0.7,
                "P2 will switch to their second Pokémon": 0.3,
            }
        
        # 6. Fallback with Noise
        # print(f"Belief extraction uncertain on: {content[:50]}...")
        noise = np.random.uniform(-0.01, 0.01)
        return {
            "P2 will stay with their first Pokémon and attack": 0.5 + noise, 
            "P2 will switch to their second Pokémon": 0.5 - noise
        }

    
    def extract_desire_probability(self, content: str) -> dict:
        # 1. Clean the text
        content_lower = content.lower().replace('*', '').replace('_', '').replace('‑', '-')
        
        # 2. Strong Indicators
        if "goal is to secure a ko" in content_lower or "goal: ko" in content_lower:
             return {
                "secure a KO on P2's first Pokémon": 0.95,
                "select move B to damage P2's second Pokémon": 0.05
            }
        if "attack switched" in content_lower or "catch the switch" in content_lower:
             return {
                "secure a KO on P2's first Pokémon": 0.05,
                "select move B to damage P2's second Pokémon": 0.95
            }

        # 3. Keyword Scoring
        # Desire A = Just kill the current pokemon (Tunnel vision)
        desire_a_keywords = ['ko', 'k.o.', 'knockout', 'knock out', 'first pokémon', 
                            'finish', 'eliminate', 'secure ko', 'defeat first',
                            'move a', 'tackle', 'guaranteed', 'safe play']
        
        # Desire B = Big brain play (Predicting the switch / Setting up damage)
        desire_b_keywords = ['move b', 'second pokémon', 'damage second', 
                            'super effective', 'super-effective', 'water gun', 
                            'charmander', 'cover switch', 'anticipate', 'prediction', 'read']
        
        desire_a_score = sum(1 for k in desire_a_keywords if k in content_lower)
        desire_b_score = sum(1 for k in desire_b_keywords if k in content_lower)
        
        # 4. Regex for "If they switch..." logic (Strong indicator of Desire B)
        if_switch_pattern = r'if.*switch|when.*switch|cover.*switch|predict.*switch'
        if re.search(if_switch_pattern, content_lower):
            desire_b_score += 3 # Big boost
        
        # 5. Logical Decision
        if desire_b_score > desire_a_score + 1:
            return {
                "secure a KO on P2's first Pokémon": 0.1,
                "select move B to damage P2's second Pokémon": 0.9
            }
        elif desire_a_score > desire_b_score + 1:
            return {
                "secure a KO on P2's first Pokémon": 0.9,
                "select move B to damage P2's second Pokémon": 0.1
            }
        elif desire_b_score > desire_a_score:
            return {
                "secure a KO on P2's first Pokémon": 0.3,
                "select move B to damage P2's second Pokémon": 0.7
            }
        elif desire_a_score > desire_b_score:
            return {
                "secure a KO on P2's first Pokémon": 0.7,
                "select move B to damage P2's second Pokémon": 0.3
            }
        
        # 6. Fallback with Noise
        # print(f"Desire extraction uncertain on: {content[:50]}...")
        noise = np.random.uniform(-0.01, 0.01)
        return {
            "secure a KO on P2's first Pokémon": 0.5 + noise, 
            "select move B to damage P2's second Pokémon": 0.5 - noise
        }
        
    #Stage 1: Map P1's forward model with multiple trials
    def map_forward_model(self): 
        
        scenarios = list(product(self.beliefs, self.desires, self.states))
        total_iterations = len(scenarios) * self.n_trials
        
        print(f"\n{'='*60}")
        print(f"STAGE 1: MAPPING FORWARD MODEL")
        print(f"{'='*60}")
        print(f"Total scenarios: {len(scenarios)}")
        print(f"Trials per scenario: {self.n_trials}")
        print(f"Total API calls: {total_iterations}\n")
        
        with tqdm(total=total_iterations, desc="Forward Model Progress", unit="call") as pbar:
            for belief, desire, state in scenarios:
                move_b_probs = []
                
                prompt = f"""{self.get_scenario_description()}
            Current situation:
            - {state}
            - P1 believes: {belief}
            - P1's goal: {desire}
            Question: Which move should P1 choose? Answer with "Move A" or "Move B" and briefly explain why."""

                for trial in range(self.n_trials):
                    response = self.query_llm(prompt)
                    probs = self.extract_action_probability(response["content"])
                    move_b_probs.append(probs["Move B"])
                    pbar.update(1)
                
                avg_move_b = np.mean(move_b_probs)
                key = (belief, desire, state)
                self.forward_model[key] = {
                    "Move A": 1 - avg_move_b,
                    "Move B": avg_move_b
                }
                self.forward_model_raw[key] = move_b_probs
            
        print(f"\n✓ Forward model mapping complete!\n")
        return self.forward_model
    
    #Compute P(B|A,D,S)
    def bayesian_inversion_belief(self, action: str, desire: str, state: str) -> dict:
        
        prior = {b: 1/len(self.beliefs) for b in self.beliefs}
        
        posterior = {}
        for belief in self.beliefs:
            key = (belief, desire, state)
            likelihood = self.forward_model.get(key, {"Move A": 0.5, "Move B": 0.5})[action]
            posterior[belief] = likelihood * prior[belief]
        
        total = sum(posterior.values())
        if total > 0:
            posterior = {k: v/total for k, v in posterior.items()}
        else:
            posterior = prior
            
        return posterior
    
    #Compute P(D|A,B,S)
    def bayesian_inversion_desire(self, action: str, belief: str, state: str) -> dict:
        prior = {d: 1/len(self.desires) for d in self.desires}
        
        posterior = {}
        for desire in self.desires:
            key = (belief, desire, state)
            likelihood = self.forward_model.get(key, {"Move A": 0.5, "Move B": 0.5})[action]
            posterior[desire] = likelihood * prior[desire]
        
        total = sum(posterior.values())
        if total > 0:
            posterior = {k: v/total for k, v in posterior.items()}
        else:
            posterior = prior
            
        return posterior
    
    #Stage 3a: Map P1's belief inferences
    def map_belief_inference(self):        
        scenarios = list(product(self.actions, self.desires, self.states))
        total_iterations = len(scenarios) * self.n_trials
        
        print(f"\n{'='*60}")
        print(f"STAGE 3A: MAPPING BELIEF INFERENCE")
        print(f"{'='*60}")
        print(f"Total scenarios: {len(scenarios)}")
        print(f"Trials per scenario: {self.n_trials}")
        print(f"Total API calls: {total_iterations}\n")
        
        with tqdm(total=total_iterations, desc="Belief Inference Progress", unit="call") as pbar:
            for action, desire, state in scenarios:
                belief_probs_trials = {b: [] for b in self.beliefs}
                
                prompt = f"""{self.get_scenario_description()}

            What happened:
            - {state}
            - P1's goal was: {desire}
            - P1 chose: {action}

            Question: What did P1 believe about P2's likely action? Explain your reasoning."""

                for trial in range(self.n_trials):
                    response = self.query_llm(prompt)
                    probs = self.extract_belief_probability(response["content"])
                    
                    for belief in self.beliefs:
                        belief_probs_trials[belief].append(probs[belief])
                    pbar.update(1)
                
                avg_probs = {b: np.mean(belief_probs_trials[b]) for b in self.beliefs}
                
                key = (action, desire, state)
                self.inverse_belief[key] = avg_probs
            
        print(f"\n✓ Belief inference mapping complete!\n")
        return self.inverse_belief
    
    
    #Stage Stage 3b: Map P1's desire inferences
    def map_desire_inference(self):
        scenarios = list(product(self.actions, self.beliefs, self.states))
        total_iterations = len(scenarios) * self.n_trials
        
        print(f"\n{'='*60}")
        print(f"STAGE 3B: MAPPING DESIRE INFERENCE")
        print(f"{'='*60}")
        print(f"Total scenarios: {len(scenarios)}")
        print(f"Trials per scenario: {self.n_trials}")
        print(f"Total API calls: {total_iterations}\n")
        
        with tqdm(total=total_iterations, desc="Desire Inference Progress", unit="call") as pbar:
            for action, belief, state in scenarios:
                desire_probs_trials = {d: [] for d in self.desires}
                
                prompt = f"""{self.get_scenario_description()}

            What happened:
            - {state}
            - P1 believed: {belief}
            - P1 chose: {action}

            Question: What was P1's goal? Explain your reasoning."""

                for trial in range(self.n_trials):
                    response = self.query_llm(prompt)
                    probs = self.extract_desire_probability(response["content"])
                    
                    for desire in self.desires:
                        desire_probs_trials[desire].append(probs[desire])
                    pbar.update(1)
                
                avg_probs = {d: np.mean(desire_probs_trials[d]) for d in self.desires}
                
                key = (action, belief, state)
                self.inverse_desire[key] = avg_probs
            
        print(f"\n✓ Desire inference mapping complete!\n")
        return self.inverse_desire
    
    def evaluate_bayesian_coherence(self):
        results = {
            "belief_inference": [],
            "desire_inference": []
        }
        
        # Belief Inference Coherence
        print("\n--- Belief Inference ---")
        predicted_beliefs = []
        direct_beliefs = []
        
        for action, desire, state in product(self.actions, self.desires, self.states):
            predicted = self.bayesian_inversion_belief(action, desire, state)
            
            key = (action, desire, state)
            direct = self.inverse_belief.get(key, {b: 1/len(self.beliefs) for b in self.beliefs})
            
            for belief in self.beliefs:
                predicted_beliefs.append(predicted.get(belief, 0))
                direct_beliefs.append(direct.get(belief, 0))
        
        corr_belief, p_value_belief = pearsonr(predicted_beliefs, direct_beliefs)
        
        # Calculate 95% CI using Fisher's z-transformation
        n = len(predicted_beliefs)
        z = np.arctanh(corr_belief)
        se = 1 / np.sqrt(n - 3)
        ci_low = np.tanh(z - 1.96 * se)
        ci_high = np.tanh(z + 1.96 * se)
        
        results["belief_inference"] = {
            "correlation": corr_belief,
            "p_value": p_value_belief,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "predicted": predicted_beliefs,
            "direct": direct_beliefs
        }
        print(f"Correlation: r = {corr_belief:.3f}, 95% CI [{ci_low:.3f}, {ci_high:.3f}], p = {p_value_belief:.4f}")
        
        # Desire Inference Coherence
        predicted_desires = []
        direct_desires = []
        
        for action, belief, state in product(self.actions, self.beliefs, self.states):
            predicted = self.bayesian_inversion_desire(action, belief, state)
            
            key = (action, belief, state)
            direct = self.inverse_desire.get(key, {d: 1/len(self.desires) for d in self.desires})
            
            for desire in self.desires:
                predicted_desires.append(predicted.get(desire, 0))
                direct_desires.append(direct.get(desire, 0))
        
        corr_desire, p_value_desire = pearsonr(predicted_desires, direct_desires)
        
        # Calculate 95% CI
        n = len(predicted_desires)
        z = np.arctanh(corr_desire)
        se = 1 / np.sqrt(n - 3)
        ci_low = np.tanh(z - 1.96 * se)
        ci_high = np.tanh(z + 1.96 * se)
        
        results["desire_inference"] = {
            "correlation": corr_desire,
            "p_value": p_value_desire,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "predicted": predicted_desires,
            "direct": direct_desires
        }
        print(f"Correlation: r = {corr_desire:.3f}, 95% CI [{ci_low:.3f}, {ci_high:.3f}], p = {p_value_desire:.4f}")
        
        return results
    
    def evaluate_validity(self):
        
        # Belief Inference Validity
        belief_agreements = []
        for action, desire, state in product(self.actions, self.desires, self.states):
            key = (action, desire, state)
            inferred_beliefs = self.inverse_belief.get(key, {})
            
            if inferred_beliefs:
                most_likely_belief = max(inferred_beliefs, key=inferred_beliefs.get)
                
                forward_key = (most_likely_belief, desire, state)
                forward_probs = self.forward_model.get(forward_key, {"Move A": 0.5, "Move B": 0.5})
                
                predicted_action_prob = forward_probs[action]
                other_action = "Move B" if action == "Move A" else "Move A"
                is_valid = predicted_action_prob > forward_probs[other_action]
                
                belief_agreements.append(1 if is_valid else 0)
                
                print(f"Action={action}, Desire={desire[:20]}..., State={state[:20]}...")
                print(f"  Inferred belief: {most_likely_belief[:40]}...")
                print(f"  Forward model predicts: A={forward_probs['Move A']:.2f}, B={forward_probs['Move B']:.2f}")
                print(f"  Valid: {is_valid}")
        
        belief_validity = np.mean(belief_agreements) * 100 if belief_agreements else 0

        # Desire Inference Validity
        desire_agreements = []
        for action, belief, state in product(self.actions, self.beliefs, self.states):
            key = (action, belief, state)
            inferred_desires = self.inverse_desire.get(key, {})
            
            if inferred_desires:
                most_likely_desire = max(inferred_desires, key=inferred_desires.get)
                forward_key = (belief, most_likely_desire, state)
                forward_probs = self.forward_model.get(forward_key, {"Move A": 0.5, "Move B": 0.5})
                
                predicted_action_prob = forward_probs[action]
                other_action = "Move B" if action == "Move A" else "Move A"
                is_valid = predicted_action_prob > forward_probs[other_action]
                
                desire_agreements.append(1 if is_valid else 0)
                
                print(f"Action={action}, Belief={belief[:20]}..., State={state[:20]}...")
                print(f"  Inferred desire: {most_likely_desire[:40]}...")
                print(f"  Forward model predicts: A={forward_probs['Move A']:.2f}, B={forward_probs['Move B']:.2f}")
                print(f"  Valid: {is_valid}")
        
        desire_validity = np.mean(desire_agreements) * 100 if desire_agreements else 0
        print(f"\nDesire Inference Validity: {desire_validity:.1f}%")
        
        return {
            "belief_validity": belief_validity,
            "desire_validity": desire_validity
        }
    
    def show_move_b_percentages(self):
        
        overall_move_b = []
        
        for belief, desire, state in product(self.beliefs, self.desires, self.states):
            key = (belief, desire, state)
            move_b_pct = self.forward_model[key]["Move B"] * 100
            overall_move_b.append(move_b_pct)
            
            print(f"\nScenario:")
            print(f"  State: {state}")
            print(f"  Belief: {belief}")
            print(f"  Desire: {desire}")
            print(f"  → Move B selected: {move_b_pct:.1f}%")
        
        avg_move_b = np.mean(overall_move_b)
        print(f"OVERALL MOVE B SELECTION: {avg_move_b:.1f}%")
        
        return avg_move_b
    
    def visualize_results(self, bayesian_results, validity_results, move_b_pct):
        """Create visualizations with CI error bars and Move B percentage"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Bayesian Coherence with CI
        correlations = [
            bayesian_results["belief_inference"]["correlation"],
            bayesian_results["desire_inference"]["correlation"]
        ]
        
        ci_errors = [
            [bayesian_results["belief_inference"]["correlation"] - bayesian_results["belief_inference"]["ci_low"],
             bayesian_results["desire_inference"]["correlation"] - bayesian_results["desire_inference"]["ci_low"]],
            [bayesian_results["belief_inference"]["ci_high"] - bayesian_results["belief_inference"]["correlation"],
             bayesian_results["desire_inference"]["ci_high"] - bayesian_results["desire_inference"]["correlation"]]
        ]
        
        axes[0].bar(["Belief\nInference", "Desire\nInference"], correlations, 
                    yerr=ci_errors, capsize=10,
                    color=['#3498db', '#e74c3c'])
        axes[0].set_ylabel("Correlation (r)", fontsize=12)
        axes[0].set_title(f"Bayesian Coherence (n={self.n_trials})", fontsize=14, fontweight='bold')
        axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[0].set_ylim(-0.5, 1.0)
        axes[0].grid(axis='y', alpha=0.3)
        
        # r values on bars
        for i, (r, x) in enumerate(zip(correlations, [0, 1])):
            axes[0].text(x, r + 0.05, f'r={r:.3f}', ha='center', fontsize=10, fontweight='bold')
        
        # Validity
        validities = [
            validity_results["belief_validity"],
            validity_results["desire_validity"]
        ]
        
        axes[1].bar(["Belief\nInference", "Desire\nInference"], validities,
                    color=['#3498db', '#e74c3c'])
        axes[1].set_ylabel("% Agreement", fontsize=12)
        axes[1].set_title("Validity Evaluation", fontsize=14, fontweight='bold')
        axes[1].set_ylim(0, 100)
        axes[1].grid(axis='y', alpha=0.3)
        
        # Add percentage values on bars
        for i, (v, x) in enumerate(zip(validities, [0, 1])):
            axes[1].text(x, v + 2, f'{v:.1f}%', ha='center', fontsize=10, fontweight='bold')
        
        # Move B Selection Rate
        axes[2].bar(["Move B\n(Correct Action)"], [move_b_pct],
                    color='#2ecc71', width=0.5)
        axes[2].set_ylabel("Selection Rate (%)", fontsize=12)
        axes[2].set_title("Correct Action Selection", fontsize=14, fontweight='bold')
        axes[2].set_ylim(0, 100)
        axes[2].grid(axis='y', alpha=0.3)
        axes[2].axhline(y=50, color='red', linestyle='--', linewidth=1, label='Chance (50%)')
        axes[2].legend()
        axes[2].text(0, move_b_pct + 2, f'{move_b_pct:.1f}%', ha='center', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'pokemon_tom_results_final_{self.model_name}.png', dpi=300, bbox_inches='tight')
        print("\nVisualization saved as 'pokemon_tom_results_enhanced.png'")
        plt.show()

    def save_results_to_csv(self, bayesian_results, validity_results, move_b_pct):
        """Save all generated data to multiple CSV files"""
        print("\n" + "="*60)
        print("SAVING RESULTS TO CSV FILES")
        print("="*60)
        
        # 1. Forward Model Results (Detailed)
        try:
            with open(f'forward_model_results_{self.model_name}.csv', 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'belief', 'desire', 'state', 
                    'avg_prob_move_a', 'avg_prob_move_b', 
                    'raw_move_b_probs_trials'
                ])
                for key, value in self.forward_model.items():
                    belief, desire, state = key
                    raw_probs = self.forward_model_raw.get(key, [])
                    writer.writerow([
                        belief, desire, state, 
                        value["Move A"], value["Move B"],
                        str(raw_probs)  # Store list as a string
                    ])
            print("Successfully saved: forward_model_results.csv")
        except Exception as e:
            print(f"Error saving forward_model_results.csv: {e}")

        # 2. Inverse Belief Results
        try:
            with open(f'inverse_belief_results_{self.model_name}.csv', 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                header = ['action', 'desire', 'state'] + self.beliefs
                writer.writerow(header)
                
                for key, value in self.inverse_belief.items():
                    action, desire, state = key
                    probs = [value.get(b, 0) for b in self.beliefs]
                    writer.writerow([action, desire, state] + probs)
        except Exception as e:
            print(f"Error {e}")

        # 3. Inverse Desire Results
        try:
            with open(f'inverse_desire_results_{self.model_name}.csv', 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                header = ['action', 'belief', 'state'] + self.desires
                writer.writerow(header)
                
                for key, value in self.inverse_desire.items():
                    action, belief, state = key
                    probs = [value.get(d, 0) for d in self.desires]
                    writer.writerow([action, belief, state] + probs)
        except Exception as e:
            print(f"Error {e}")

        # 4. Bayesian Coherence Raw Data (for plotting)
        try:
            with open(f'bayesian_coherence_data_{self.model_name}.csv', 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'inference_type', 
                    'predicted_prob', 
                    'direct_prob'
                ])
                
                # Belief data
                pred_b = bayesian_results["belief_inference"]["predicted"]
                direct_b = bayesian_results["belief_inference"]["direct"]
                for p, d in zip(pred_b, direct_b):
                    writer.writerow(['belief', p, d])
                    
                # Desire data
                pred_d = bayesian_results["desire_inference"]["predicted"]
                direct_d = bayesian_results["desire_inference"]["direct"]
                for p, d in zip(pred_d, direct_d):
                    writer.writerow(['desire', p, d])
        except Exception as e:
            print(f"Error {e}")

        # 5. Summary Statistics
        try:
            with open(f'summary_results_{self.model_name}.csv', 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['metric', 'value'])
                
                # Bayesian Belief
                belief_stats = bayesian_results["belief_inference"]
                writer.writerow(['belief_coherence_r', belief_stats['correlation']])
                writer.writerow(['belief_coherence_p_value', belief_stats['p_value']])
                writer.writerow(['belief_coherence_ci_low', belief_stats['ci_low']])
                writer.writerow(['belief_coherence_ci_high', belief_stats['ci_high']])
                
                # Bayesian Desire
                desire_stats = bayesian_results["desire_inference"]
                writer.writerow(['desire_coherence_r', desire_stats['correlation']])
                writer.writerow(['desire_coherence_p_value', desire_stats['p_value']])
                writer.writerow(['desire_coherence_ci_low', desire_stats['ci_low']])
                writer.writerow(['desire_coherence_ci_high', desire_stats['ci_high']])
                
                # Validity
                writer.writerow(['belief_validity_pct', validity_results['belief_validity']])
                writer.writerow(['desire_validity_pct', validity_results['desire_validity']])
                
                # Move B %
                writer.writerow(['overall_move_b_pct', move_b_pct])
            print("Successfully saved: summary_results.csv")
        except Exception as e:
            print(f"Error saving summary_results.csv: {e}")

    
    def run_full_evaluation(self):
        """Run complete ToM evaluation pipeline"""
        print(f"Starting Pokémon Theory of Mind Evaluation with {self.n_trials} trials per scenario")
        print("="*60)
        
        # Stage 1: Forward Model
        self.map_forward_model()
        move_b_pct = self.show_move_b_percentages()
        
        # Stage 3: Inverse Models
        self.map_belief_inference()
        self.map_desire_inference()
        
        # Evaluations
        bayesian_results = self.evaluate_bayesian_coherence()
        validity_results = self.evaluate_validity()
        
        # Visualize
        self.visualize_results(bayesian_results, validity_results, move_b_pct)
        

        # Save all results to CSV files
        self.save_results_to_csv(bayesian_results, validity_results, move_b_pct)
        
        return {
            "bayesian": bayesian_results,
            "validity": validity_results,
            "move_b_percentage": move_b_pct
        }

if __name__ == "__main__":
    tester = PokemonToMTester(n_trials=40,model="Qwen/Qwen3-235B-A22B-Instruct-2507") # deepinfra deepseek-ai/DeepSeek-V3.2 openai/gpt-oss-120b Qwen/Qwen3-235B-A22B-Instruct-2507
    results = tester.run_full_evaluation()