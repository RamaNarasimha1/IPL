# Mini IPL Auction Bot System

> **Purpose:** Build intelligent AI-controlled teams for a friend's multiplayer IPL-style auction website. The bots should make the auction enjoyable and competitive when only a small number of human players are present.

## 1. Project status

The rule-based simulator, three bot personalities, opponent tracking, small RL experiment, and local browser auction are implemented. The default local game now uses real IPL career totals through 2026 and role-based scores derived from those stats. There is no live website integration; use the localhost mock.

## 2. Files in this project folder

The user has saved the following files in:

```text
C:\Users\krama\Downloads\IPL
```

Expected files:

```text
mini_ipl_auction_dataset_v02_real_names.xlsx                 # original source workbook
mini_ipl_auction_players_70_real_names.csv                   # legacy synthetic demo pool
mini_ipl_auction_players_70_ipl_stats_2026.csv               # default local-auction roster
outputs/ipl-real-stats-20261210/mini_ipl_auction_real_stats_through_2026.xlsx
README_IPL_Auction_Bot.md
```

- **Real-stats workbook and CSV:** the local auction roster with IPL career stats through 2026.
- **Legacy CSV:** retained for reproducibility of old synthetic-data experiments; it is no longer the local-auction default.
- **This README:** project context, constraints, architecture direction, and next steps.

The app, simulation runner, validator, and RL trainer default to `mini_ipl_auction_players_70_ipl_stats_2026.csv`.

## 3. What we are building

A mini IPL auction with four teams/seats:

1. Aggressive bot
2. Economist bot
3. Team-builder bot
4. A human participant **or** a bot randomly selected from the three bot personalities

The fourth seat should be configurable. Do not assume that it is always a human or always a bot.

The bots should have distinct strategic styles, but they should all obey the same auction rules and budget/squad constraints.

### Bot personalities

**Aggressive**
- Actively targets high-impact and marquee players.
- Is more willing to bid early and compete for priority targets.
- Can accept a premium for a player who materially improves its team.
- Uses occasional multi-step challenge raises on top players, with a hard value and squad-completion ceiling.
- Must still respect its budget and squad constraints; it should not bid recklessly on every lot.

**Economist**
- Focuses on value for money and budget efficiency.
- Avoids paying substantially more than its estimated player value.
- Keeps enough budget to complete a valid squad.
- May pass on a popular player if the price becomes unattractive.
- Notices persistent high-pressure opponents and can make a measured challenge raise, then stops at its own value cap.

**Team Builder**
- Evaluates the team's current gaps and role balance.
- Prioritizes players who improve the best possible playing XI (in this mini-game, the playing team has seven players).
- Values a player differently depending on the team's existing composition.
- Avoids buying several players who add little marginal value to the same role.
- Makes a stronger challenge raise when a scarce player fills an unmet lineup requirement.

**Important design distinction:** personality is a strategic preference, not a separate hard-coded auction engine. Prefer one shared policy/agent implementation whose parameters or personality input determine its style.

## 4. Final mini-auction rules

Use these as the source of truth unless the project owner explicitly changes them.

```python
MIN_SQUAD_SIZE = 9
MAX_SQUAD_SIZE = 11
PLAYING_TEAM_SIZE = 7

MIN_BATTING_OPTIONS = 3
MIN_BOWLING_OPTIONS = 3
MIN_WICKETKEEPERS = 1
```

### Player-role capabilities

| Primary role | Batting capable | Bowling capable | Wicketkeeper |
|---|---:|---:|---:|
| Batsman | Yes | No | No |
| Bowler | No | Yes | No |
| All-rounder | Yes | Yes | No |
| Wicketkeeper | Yes | No | Yes |

Each player occupies **one squad slot**, even if they contribute to more than one skill requirement.

### Squad and playing-team validation

- A completed squad must contain between **9 and 11 players**, inclusive.
- The selected playing team must contain **exactly 7 players**.
- The selected seven must include at least **3 batting-capable players**.
- The selected seven must include at least **3 bowling-capable players**.
- The selected seven must include at least **1 wicketkeeper**.
- A player can satisfy multiple capability requirements, but still occupies only one of the seven playing-team slots.
- There is no overseas-player restriction in this version.

For example, this seven-player composition is valid:

- 2 batsmen
- 2 bowlers
- 2 all-rounders
- 1 wicketkeeper

It has five batting-capable players, four bowling-capable players, and one wicketkeeper.

**Important:** Do not mistakenly enforce six batters and six bowlers. The playing team has seven players, not twelve. Also distinguish between validating the full squad and selecting/validating the best seven-player playing team.

## 5. Player dataset

The current dataset has **70 real Indian cricketer names**, distributed as follows:

| Primary role | Number of players |
|---|---:|
| Batsmen | 20 |
| Bowlers | 20 |
| All-rounders | 15 |
| Wicketkeepers | 15 |
| **Total** | **70** |

The players are divided into seven auction rounds, with ten players in each round:

1. R1 — Marquee
2. R2 — Specialist batters
3. R3 — Specialist bowlers
4. R4 — All-rounder showcase
5. R5 — Wicketkeeper showcase
6. R6 — Experienced performers
7. R7 — Emerging / young prospects

The round distributions are designed to add up to the role totals above.

### Dataset fields

The default CSV contains roster metadata plus actual IPL career totals: batting innings, runs, balls faced, batting average, strike rate, high score, boundaries, fifties, hundreds, bowling overs, wickets, economy, bowling average/strike rate, catches, run-outs, and stumpings. Stats are through IPL 2026 and derived from Cricsheet deliveries. A missing IPL appearance is represented by zero count stats and blank undefined rates. Match count is not included in the underlying aggregate.

The app derives four 0–100 scores from the stats:

- **Batting:** 40% runs percentile + 35% average percentile + 25% strike-rate percentile among batting-capable players.
- **Bowling:** 40% wickets percentile + 25% economy percentile + 20% bowling-average percentile + 15% bowling-strike-rate percentile among bowling-capable players.
- **Short samples:** batting rate stats are neutral under 10 batting innings; bowling rate stats are neutral under 20 overs.
- **Fielding:** 60% catches + 20% run-outs + 20% stumpings percentiles across the pool.
- **Overall blend:** batter = batting score; bowler = bowling score; all-rounder = 55% batting + 45% bowling; wicketkeeper = 75% batting + 25% fielding. The displayed overall score is `25 + 0.9 × blend`, capped at 100; a player with no IPL appearance scores 0.
- Scores are relative to this 70-player pool. They are simple auction estimates, not official player ratings or predictions of future performance.

### Data quality warning

- Career statistics in the default pool are real Cricsheet-derived IPL totals through 2026; player age, recent form, potential, and official market value are not inferred from them.
- The legacy CSV still contains synthetic fields and should only be selected intentionally with `--csv`.
- Primary-role labels are simplified for this game and may not represent every player's full real-world skill set.
- The list may include retired or no-longer-active players. Do not assume all players are currently active.
- Do not present the derived 0–100 scores as official ratings; the raw career totals are shown beside them in the local app.

## 6. Recommended system architecture

Build the project in independent layers. Keep the auction engine separate from the agent strategies.

```text
IPL/
├── README.md
├── mini_ipl_auction_dataset_v02_real_names.xlsx
├── mini_ipl_auction_players_70_real_names.csv
└── auction_bot/
    ├── data/
    ├── core/
    ├── agents/
    ├── evaluation/
    ├── experiments/
    ├── tests/
    └── main.py
```

This is a suggested structure, not a requirement to create every file immediately.

### Core components

**1. Data loader**
- Load the CSV with pandas.
- Validate required columns, unique player IDs, valid roles, and expected player count.
- Convert each row into a player object or a consistent dictionary/dataclass.
- Keep source data unchanged; derive runtime values separately.

**2. Auction engine**
- Own the auction sequence, current lot, current bid, minimum bid increment, active bidders, sold/unsold result, and budget deductions.
- Enforce the auction rules centrally.
- Do not put personality-specific logic inside the engine.
- Make the engine deterministic for a fixed random seed where possible.

**3. Team / squad model**
- Store each team's budget, purchased players, and remaining squad slots.
- Validate that a team cannot exceed its budget or maximum squad size.
- Provide methods to calculate role coverage and select the best valid seven-player playing team.

**4. Player and team evaluator**
- Estimate a player's value from the supplied ratings.
- Evaluate a team based on its best valid seven-player lineup, role coverage, and balance.
- Calculate a player's marginal value to a team:

  `marginal_value = team_value(team + player) - team_value(team)`

- Do not evaluate a team merely by summing every player's overall rating. A squad needs a valid and balanced playing team.

**5. Agents**
- Give each agent the same observation format and legal action interface.
- The agent should return an action such as `BID(amount)` or `PASS`.
- Keep personality parameters separate from the auction engine.
- Ensure agents cannot access hidden information that a human player would not have.

**6. Opponent modelling**
- Track observable behaviour such as:
  - bidding frequency
  - average winning price relative to base price or estimated value
  - roles/categories targeted
  - maximum observed bids
  - budget usage over the auction
- Use these observations to adjust later decisions.
- Start with simple statistics and rules. Do not start with a complex neural network.

**7. Evaluation and experiments**
- Run many auctions with different random seeds and seating/order permutations.
- Compare the personalities against each other and against simple baseline agents.
- Record team quality, role balance, spending, overpayment, unsold players, and win rates.
- Report averages and variation across runs, not just one lucky auction.

## 7. How to think about player value and bidding

Keep valuation and bidding decisions separate.

A simple initial risk-adjusted player value can be:

```text
risk_adjusted_value = expected_value - risk_aversion * uncertainty
```

A player's value should also depend on the team's needs. For example, a team with no wicketkeeper should value a wicketkeeper more than a team that already has a suitable one.

A useful concept is **marginal team value**:

```text
marginal_value(player, team)
    = evaluate(team + player) - evaluate(team)
```

A bid policy can then consider:

- marginal value to the team
- estimated player value
- current bid and minimum increment
- remaining budget
- number of squad slots still to fill
- remaining players in relevant roles
- personality parameters
- opponent behaviour observed so far

Do not let an agent spend its entire budget on an early star and become unable to complete a valid squad. Include a budget-reserve or completion-feasibility check.

Do not reward an agent merely for pushing up another team's price. Reward only outcomes that genuinely improve its own strategic position.

## 8. Implementation roadmap — do this in order

### Phase 1 — Inspect and validate the data

1. Inspect the project folder and confirm the CSV and Excel filenames.
2. Load the CSV.
3. Check there are 70 unique player IDs.
4. Check role counts are exactly 20 / 20 / 15 / 15.
5. Check every player's capability flags agree with the agreed role mapping.
6. Check all synthetic ratings and base prices are numeric and within sensible configured ranges.
7. Print a concise data-validation report.

**Deliverable (complete):** `auction_bot/data/loader.py` provides the CSV loader and validator; `auction_bot/tests/` contains passing validation tests; `python -m auction_bot.main` prints the validation report. Run tests with `python -m unittest discover -s auction_bot\tests -v`.

### Phase 2 — Build the rule-based auction simulator

1. Implement `Player`, `Team`, `AuctionState`, and `AuctionEngine` (dataclasses are suitable).
2. Implement budgets and a configurable minimum bid increment.
3. Implement player-lot progression and sold/unsold outcomes.
4. Implement legal `BID` and `PASS` actions.
5. Enforce budget and squad-size constraints in the engine.
6. Implement squad validation and best-valid-seven selection.
7. Add unit tests for edge cases: insufficient budget, full squad, duplicate purchase, unsold player, and invalid playing-team composition.

**Deliverable (complete):** `auction_bot/core/` contains the player/team/state models, auction engine, legal bid/pass actions, and an agent runner that passes a public-only observation to each policy. `auction_bot/config.py` holds the confirmed rules; `auction_bot/tests/test_engine.py` covers auction and squad edge cases. Run all tests with `python -m unittest discover -s auction_bot\tests -v`.

The runner accepts one callable or agent object per team. The default roster gives the human exact career stats and derived scores. Bot policies receive their own reproducible, per-bot/player/score noise bounded to ±10%; future lots remain hidden. Public bid, budget, role, and team summaries are shared.

**Confirmed auction configuration:**

- Budget: ₹50 Cr per team.
- Opening base price uses the derived `overall_score`: below 70 → ₹0.20 Cr; 70–79 → ₹1 Cr; 80 and above → ₹2 Cr.
- Minimum raise: ₹0.10 Cr (₹10L) while the current bid is below ₹2 Cr; ₹0.20 Cr (₹20L) from ₹2 Cr to below ₹5 Cr; ₹0.25 Cr (₹25L) at ₹5 Cr and above.
- Bidding is open ascending. Seats act clockwise, and the starting seat rotates by one for each new lot. A raise must meet or exceed the current minimum. Passing withdraws that team from the current lot. The highest bidder wins once all other teams pass; if every team passes without a bid, the player is unsold.
- Prices are represented to ₹0.01 Cr (₹1 lakh) precision.
- Player order is shuffled within each round while rounds remain in order. Set `AuctionConfig.random_seed` to reproduce an order; leave it `None` for a fresh random order each auction. The engine exposes the generated value as `engine.seed_used` for replay.
- Local mock: one human and three bots. Each human turn lasts five seconds and the clock resets on each human turn. Bot turns advance asynchronously with a short visible pause so the browser can show each bid/pass before the next action. A fixed bottom action dock keeps the amount field, bid/pass buttons, and human timer visible while scrolling; the live bidding timeline highlights the latest action.

### Phase 3 — Implement baseline agents

Implemented in `auction_bot/agents/policies.py`:

- Random legal bidder (baseline only)
- Aggressive
- Economist
- Team Builder

The personalities use one shared policy interface with different value ceilings and role-need weights. Every bot reserves enough budget for low-base-price players to complete a nine-player squad and avoids purchases that leave too few slots to satisfy the seven-player role requirements. The fourth seat can receive a human callback or a seeded random choice of one of the three personalities.

Derived scores receive independent multiplicative noise from -10% to +10% per bot, player, and score. The perturbation is stable for an auction seed and clamped to 0–100. The human sees exact scores and career stats; opening base prices use the exact score pool.

Run repeatable experiments with `python -m auction_bot.evaluation.simulation --seed 42 --runs 30`. Add `--fourth-bot random_legal` to compare against the random legal baseline, and `--show-actions` to print bid/pass reasons. The report includes valid squad counts, best-seven score, spending, and win counts; each lot result also retains its action log.

**Deliverable (complete):** tested rule-based policies and a multi-seed simulation runner with decision logs and summary metrics.

### Phase 4 — Add adaptive opponent modelling

Implemented in `auction_bot/core/runner.py` and `auction_bot/agents/policies.py`:

1. Track each opponent's observed bid/pass frequency, roles bid on, role-specific bid-to-base ratios, winning-price-to-base ratio, maximum observed bid, wins, and current budget use.
2. Update the public profile after every action and lot outcome.
3. `AdaptiveTeamBuilderBidder` uses role interest and observed bid pressure to adjust its willingness to pay, with a minimum five-action history, confidence shrinkage, and a 10% premium cap.
4. Profiles use only public actions, lot results, base prices, and budgets; no private policy values are shared.

Compare the standard and adaptive Team Builder against the same Aggressive, Economist, and Random Legal opponents with paired seeds:

```powershell
python -m auction_bot.evaluation.opponent_comparison --seed 500 --runs 30
```

**Deliverable (complete):** observable adaptive behavior and a before/after runner. In the initial 30-seed comparison, both policies completed valid squads in 30/30 runs. Before Phase 5 changed the evaluator and Team Builder policy, the standard version averaged 565.3 ± 11.4 raw overall-rating points and 24.16 Cr spent, with 7 wins. The adaptive version averaged 565.4 ± 11.4 points and 24.41 Cr spent, with 8 wins; its score was higher in 8/30 paired runs. This was only a small difference, so the first model remains a baseline rather than evidence of a reliable gain.

### Phase 5 — Improve valuation and team strategy

Implemented across `auction_bot/core/models.py`, `auction_bot/core/runner.py`, `auction_bot/agents/policies.py`, and `auction_bot/evaluation/simulation.py`:

1. Value estimates combine role skill, overall career score, and fielding from the noisy bot view.
2. Each observation reports remaining player counts by role, capability, and round. Team Builder applies a small scarcity premium when an unmet role has few remaining players.
3. Team Builder uses `evaluate(team + player) - evaluate(team)` for a noisy, team-specific estimate of the candidate's marginal value.
4. Bots reserve funds for the minimum squad and reject purchases if the remaining role supply and squad slots cannot produce a valid seven-player lineup.
5. The evaluator selects the highest-scoring valid seven using batting, bowling, fielding, and overall career scores. Incomplete or invalid squads receive explicit role-gap penalties.

The previously recorded 30-seed result used synthetic ratings and is not comparable to the real-stat scores. Re-run simulations against the real-stat roster before using old win-rate or quality figures.

```powershell
python -m auction_bot.evaluation.simulation --seed 300 --runs 30 --fourth-bot random_legal
```

**Deliverable (complete):** role-aware marginal valuation, supply and completion checks, a best-valid-seven evaluator, and repeatable before/after metrics.

### Phase 6 — Small reinforcement-learning experiment

Implemented as three separate experimental linear softmax policies, one each for Aggressive, Economist, and Team Builder, trained with episodic REINFORCE in `auction_bot/rl/`. Each learner faces a rotating mix of the rule-based personalities. Training rotates the learner's seat and opponent order. The public state includes the current player's noisy career scores, price, budget, role gaps, remaining supply, opponent summaries, marginal team value, and auction progress as a time-pressure signal. Each learner can pass or choose a legal raise of 1, 2, 4, or 8 bid steps. Each personality uses a different training reward: Aggressive values competitive team quality, Economist values quality per rupee, and Team Builder prioritizes role-complete squads. All three retain hard squad and purse-completion safeguards.

Train and compare against Team Builder on the training opponent mix and an unseen mix (Adaptive Team Builder plus Random Legal):

```powershell
python -m auction_bot.rl.train --personality all --episodes 200 --batch-size 10 --eval-episodes 30 --seed 900
```

The default run writes separate checkpoints named `policy_aggressive_real_stats.json`, `policy_economist_real_stats.json`, and `policy_team_builder_real_stats.json`, preserving older checkpoints. The old checkpoint was trained on synthetic-rating features and is not compatible with the current real-stat features or expanded action set. Use `--personality` to train one policy or `--output` to choose an output path. Install dependencies with `python -m pip install -r requirements.txt`.

The recorded 200-episode results used the old synthetic-rating roster and are historical only. They do not describe the new real-stat valuation. Keep each learned policy experimental unless it beats its matching rule-based personality across held-out seeds while still completing valid squads.

**Personality-policy pilot (100 episodes per personality, 20 held-out seeds each):** Aggressive scored below its rule-based baseline (−67.2 known / −133.1 unseen paired points), with valid squads in 17/20 and 13/20 games. Economist also scored below baseline (−41.9 / −51.5; 18/20 valid in both). Team Builder was below baseline on known opponents (−30.3) and slightly above on unseen opponents (+7.8), with 18/20 and 20/20 valid squads. These small, noisy pilots do not establish a reliable gain. The three checkpoints remain experimental and are not enabled in the localhost game.

### Phase 7 — Local browser mock auction

The project does not include an existing website, so the first playable interface is a local-only browser app. Start it from the project folder with:

```powershell
python -m auction_bot.localhost
```

It opens `http://127.0.0.1:8000` with one human-controlled team and three bots. By default, each new game gets a fresh random seed, shuffled player order within rounds, and refreshed independent bot rating noise. Enter a fixed seed only when you want to replay an order. The app uses the auction engine for legal bids, budgets, lot order, and purchases. Bots act one at a time with a visible pause, and the page polls their actions into a live bidding timeline. Each human turn has a five-second countdown that resets when you get the next turn; if time expires, the app passes for you. A fixed bottom bid dock keeps the minimum raise, amount field, bid/pass buttons, and timer visible while you scroll. The current bid is labeled as yours or another team's, and the leading franchise is highlighted.

Older spending and sale-price diagnostics used the synthetic roster and should not be read as expected outcomes for the real-stat pool. Use **New auction** to choose a repeatable seed. Press Ctrl+C in the terminal to stop the local server.

The server binds only to loopback, so it is available on this computer and is not deployed or exposed as a public website. Multi-device access and public hosting can be considered later if needed.

## 9. Metrics to track

Do not rely on win rate alone.

- **Team quality:** quality of the best valid seven-player playing team.
- **Role balance:** batting, bowling, and wicketkeeper requirements satisfied.
- **Budget efficiency:** team quality relative to money spent.
- **Overpayment:** winning price compared with the agent's estimated value.
- **Completion feasibility:** ability to fill the remaining squad slots with the remaining budget.
- **Acquisition quality:** marginal value gained from purchased players.
- **Behavioural diversity:** whether the three personalities make meaningfully different decisions.
- **Win rate:** across many auctions, with seats/order rotated.

Also inspect auction-level experience metrics later, such as auction duration, whether humans remain engaged, and whether bot behaviour feels understandable and competitive.

## 10. Engineering principles

- Build the simulator before integrating with the website.
- Keep the auction engine, evaluator, and agents independent.
- Keep all changeable rules and auction parameters in configuration.
- Use deterministic random seeds in tests and experiments.
- Log each bot's decision and a concise explanation.
- Make illegal actions impossible or reject them centrally.
- Test edge cases before adding complexity.
- Keep a simple baseline so improvements can be measured.
- Never describe synthetic dataset values as real player statistics.
- Avoid premature RL; rule-based agents and opponent statistics are the first milestone.

## 11. Current status and next step

Phases 1 through 7 are implemented. The local browser app defaults to the 70-player Cricsheet-derived career-stat roster through 2026, derives role-based scores, uses those scores for base-price tiers and bot valuations, and shows the raw stats and rules to the human. Each bot sees independent noise up to ±10%. The old synthetic CSV and RL checkpoint are retained only for compatibility and historical comparison; retrain RL before using it with the real-stat feature schema. The original source workbook and legacy CSV remain unchanged.

---

**Current milestone:** Real-stat local mock app ready at `http://127.0.0.1:8000`; one human versus three bots, with a fixed bid dock and live one-at-a-time bot bidding.  
**Long-term goal:** a fun, competitive, explainable bot-assisted multiplayer IPL auction.
