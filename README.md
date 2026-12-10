# Mini IPL Auction Bot System

An interactive **7-team Mini IPL Auction** simulator and local web app featuring a shared 5-second live bidding floor, rule-based AI personalities, split-personality spoiler bots, and REINFORCE-trained RL agents using real IPL career stats through 2026.

---

## Features Implemented

- **7-Team Open-Floor Auction (`auction_bot/core/engine.py`, `auction_bot/localhost.py`):**
  - `Your Team` (human) + 6 AI franchises (`Aggressive`, `Economist`, `Team Builder`, `Adaptive TB`, `Spoiler Alpha`, `Spoiler Beta`).
  - **Shared 5-second countdown:** Any team can bid at any time on the live floor; every new bid resets the common 5-second clock.
  - **Re-entry after passing:** Passing or timing out does not lock you out—you can jump back in whenever another team raises, or use **Skip lot** / **Skip pool** to sit out a player or an entire round.
- **Role-Pure Showcase Rounds (`mini_ipl_auction_players_70_ipl_stats_2026.csv`):**
  - 70 real Indian cricketers with Cricsheet-derived IPL career totals through 2026 across 7 rounds:
    - `R1 - Marquee` (10 mixed stars)
    - `R2 - Specialist batters` (10 Batsmen)
    - `R3 - Specialist bowlers` (10 Bowlers)
    - `R4 - All-rounder showcase` (10 All-rounders)
    - `R5 - Wicketkeeper showcase` (10 Wicketkeepers)
    - `R6 - Experienced performers` (10 mixed veterans)
    - `R7 - Emerging / young prospects` (10 mixed prospects)
- **AI Personalities (`auction_bot/agents/policies.py`):**
  - **Aggressive:** Targets marquee/high-score players early with multi-step raises (`noise_pct = 0.10`).
  - **Economist:** Anchors on value-for-money and completion reserves (`noise_pct = 0.05`).
  - **Team Builder & Adaptive TB:** Prices off marginal Playing-7 gain, role gaps, and scarcity (`noise_pct = 0.07`).
  - **Spoiler Alpha & Spoiler Beta:** Split-personality hybrids (`55%/30%/15%` and `65%/15%/20%` Spoiler / Team Builder / Economist) that push up prices on roles rivals urgently need.
- **RL Agents (`auction_bot/rl/`):**
  - Episodic REINFORCE linear softmax policies (`LinearPolicyGradient`, `ReinforceBidder`) with budget-pacing and quality guardrails, selectable in the **New auction** modal (**Rule-based bots** vs. **Trained RL bots**).
- **Live Web UI (`auction_bot/web/index.html`):**
  - **Current Pool Bar** highlighting the active player (`Now`), next player (`Next`), and completed (`sold`/`unsold`) lots.
  - **End-of-Auction Report Card:** Ranked standings for all 7 teams, **Best Playing 7**, bench players, `pts/Cr`, **Top Buy**, and **Best Value Pick**.

---

## Quick Start

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Validate the player dataset
python -m auction_bot.main mini_ipl_auction_players_70_ipl_stats_2026.csv

# 3. Run the test suite
pytest -q

# 4. Launch the local auction web app
python -m auction_bot.localhost
# Or start directly with trained RL bots:
python -m auction_bot.localhost --bots rl
```

### Retrain RL Models

```powershell
python -m auction_bot.rl.train --episodes 60 --batch-size 10 --eval-episodes 15 --personality all
```

---

## Auction Rules

- **Starting Purse:** ₹50 Cr per team
- **Squad Size:** 9–11 players (`Playing 7`: at least 3 batting-capable, 3 bowling-capable, 1 wicketkeeper)
- **Base Price Tiers:** `< 70` → ₹0.20 Cr · `70–79` → ₹1.00 Cr · `80+` → ₹2.00 Cr
- **Bid Increments:** ₹0.10 Cr (`< ₹2 Cr`) · ₹0.20 Cr (`₹2–5 Cr`) · ₹0.25 Cr (`≥ ₹5 Cr`)

---

## Suggested Improvements (Planned — Not Yet Implemented)

> **Note:** The items below are future enhancements and have **not** been implemented yet.

1. **UX & Controls:**
   - One-click quick-bid buttons (`Bid Min`, `+0.50 Cr`, `+1.00 Cr`) for faster bidding on the 5-second clock.
   - Pause / clock-speed toggle (`5s` / `10s`) to inspect career stats without rushing.
   - Accelerated unsold round at the end of Round 7 so teams under 9 players can complete valid squads.
2. **Smarter Bot Valuation & Metadata:**
   - Factor `PlayerCareerStats` sample size (`batting_innings`, `overs_bowled`), `strike_rate`, and `economy` directly into bot valuations.
   - Add **last-year form** and domestic blends (Ranji / Vijay Hazare) as optional metadata weighted differently by each bot personality.
   - Upgrade RL bots from a linear `5×26` policy to a 2-layer MLP / actor-critic with per-lot reward shaping and self-play.
3. **Part 2 — Probabilistic Post-Auction Match Simulator:**
   - Simulate a full mini-season & playoffs using each team's **Best Playing 7** with a probabilistic performance model (player skill + team balance/conditions + luck variance), complete with match scorecards and a Season Champion.
