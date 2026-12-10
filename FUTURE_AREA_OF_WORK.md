# Future Area of Work

> **Status:** Planned design & roadmap — **not yet implemented**.

---

## 1. Making the Auction Model Probabilistic (20%–30%+ Output Variance on Fixed Data)

Currently, even with a fresh `random_seed` shuffling lot order within rounds, the bots are largely deterministic:
- `StrategicBot` in `auction_bot/agents/policies.py` has no randomness in `choose_action` (hard `minimum <= willingness` cutoff).
- Perception noise in `auction_bot/core/runner.py` is capped at `±10%` (`max_bot_rating_noise_pct = 0.10`).
- RL bots in `auction_bot/localhost.py` run greedily (`stochastic=False`).

To achieve **20%–30%+ variance in final squads, prices, and standings** across repeated runs on the exact same fixed dataset (while still maintaining valid 9–11 player squads and sane price caps):

### A. Pre-Auction Strategy & Role-Appetite Draw (Per-Game Variance)
At the start of each auction, each bot samples a **game-specific strategic profile**:
- **Role appetite multipliers** (`0.85×` to `1.25×` for Batsmen, Bowlers, All-rounders, Wicketkeepers) so bots prioritize different team shapes across runs.
- **Purse-pacing style** (`star-heavy` vs. `depth-first`), shifting which rounds each bot spends aggressively in.

### B. Softmax / Logistic Bidding Around Valuation (Per-Lot Variance)
Replace the hard `if minimum <= willingness: bid else: pass` cutoff with probabilistic decision-making:
- **Lot-level valuation jitter:** `±12–15%` random mood per lot.
- **Logistic bid probability near ceiling:**
  $$P(\text{bid}) = \frac{1}{1 + \exp\left(\frac{\text{minimum} - \text{willingness}}{\tau}\right)}$$
  Near their cap, bots sometimes push 1–2 extra increments and sometimes back out early, creating realistic ripple effects on remaining budgets and later lots.
- **Probabilistic jump-bidding:** Sample `1-step` vs. `2-step` raises instead of deterministic thresholds.
- **Temperature-scaled RL sampling:** In `LinearPolicyGradient` (`auction_bot/rl/policy.py`), add temperature `T` (`logits / T`) with `stochastic=True` inside the `effective_cap` guardrail so RL bots vary bids without overspending.

### C. Variance Verification Benchmark
Run `N = 20` auctions on the same CSV with fresh seeds and verify:
- **Squad turnover (Jaccard churn):** `30%+` average player difference per team between runs.
- **Price spread:** `20%–35%` variation in winning prices for marquee/mid-tier players.
- **Standings turnover:** Multiple different teams finishing `#1` while keeping `90%+` valid squads.

---

## 2. Metadata & Career-Stats Integration

- **Sample-size reliability:** Weight `batting_innings` and `overs_bowled` from `PlayerCareerStats` so bots discount small-sample rate outliers.
- **Phase / impact tags:** Factor `strike_rate`, `economy`, and `bowling_strike_rate` into bot role preferences.
- **Last-year form & domestic blend:** Add a `recent_form` factor (incorporating domestic tournaments such as Ranji Trophy / Vijay Hazare) with per-bot weighting.

---

## 3. Part 2 — Probabilistic Post-Auction Match Simulator

- Simulate a round-robin league + playoffs using each franchise's **Best Playing 7**.
- Model each player's match performance as a probabilistic product of **base skill × team/pitch conditions + luck variance** ($\sigma$ tailored to player role/risk profile).
- Output match scorecards, Orange/Purple Cap leaders, and the **Season Champion** on the post-auction screen.

---

## 4. UX Enhancements

- One-click quick-bid buttons (`Bid Min`, `+0.50 Cr`, `+1.00 Cr`) for the 5-second shared clock.
- Pause / clock-speed toggle (`5s` / `10s`) to inspect career stats.
- Optional **Accelerated Unsold Round** after Round 7 for teams still below 9 players.
