"""Run a local browser auction with one human team and three bots."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import threading
import time
from urllib.parse import urlparse

from auction_bot.agents import (
    AdaptiveTeamBuilderBidder, AggressiveBidder, EconomistBidder,
    SpoilerHybridAlpha, SpoilerHybridBeta, TeamBuilderBidder,
)
from auction_bot.config import DEFAULT_AUCTION_CONFIG
from auction_bot.core.engine import AuctionEngine, BidAction, PassAction
from auction_bot.core.models import players_from_records
from auction_bot.core.runner import OpponentTracker, make_observation
from auction_bot.data.loader import load_players
from auction_bot.rl.policy import LinearPolicyGradient, ReinforceBidder

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "mini_ipl_auction_players_70_ipl_stats_2026.csv"
HUMAN_TEAM_ID = "T1"
COMMON_TURN_SECONDS = 5
BOT_TURN_DELAY_SECONDS = (0.35, 0.65)
STATIC_DIR = Path(__file__).resolve().parent / "web"
RL_DIR = Path(__file__).resolve().parent / "rl"
RL_CHECKPOINTS = {
    "T2": RL_DIR / "policy_aggressive_real_stats.json",
    "T3": RL_DIR / "policy_economist_real_stats.json",
    "T4": RL_DIR / "policy_team_builder_real_stats.json",
    "T5": RL_DIR / "policy_team_builder_real_stats.json",
    "T6": RL_DIR / "policy_spoiler_alpha_real_stats.json",
    "T7": RL_DIR / "policy_spoiler_beta_real_stats.json",
}


class LocalAuction:
    """Owns one local game and advances bot turns between human actions."""

    def __init__(self, csv_path: Path = DEFAULT_CSV, seed: int | None = None, bot_mode: str = "rules"):
        self.csv_path = csv_path
        self.lock = threading.RLock()
        self._game_generation = 0
        self._bot_worker_token = 0
        self._bot_worker_running = False
        self.bot_mode = "rules"
        self.new_game(seed, bot_mode)

    def new_game(self, seed: int | None = None, bot_mode: str | None = None) -> None:
        with self.lock:
            mode = bot_mode or self.bot_mode
            if mode not in ("rules", "rl"):
                raise ValueError("Bot mode must be 'rules' or 'rl'")
            self.bot_mode = mode
            self._game_generation += 1
            self._bot_worker_token += 1
            self._bot_worker_running = False
            config = replace(DEFAULT_AUCTION_CONFIG, random_seed=seed)
            frame = load_players(self.csv_path)
            players = players_from_records(frame.to_dict("records"))
            names = (
                "Your Team", "Aggressive", "Economist", "Team Builder",
                "Adaptive TB", "Spoiler Alpha", "Spoiler Beta",
            )
            self.engine = AuctionEngine(players, AuctionEngine.make_teams(config, names), config)
            self.seed = self.engine.seed_used
            if self.bot_mode == "rl":
                self.agents = {
                    team_id: ReinforceBidder(
                        LinearPolicyGradient.load(
                            path if path.exists() else RL_DIR / "policy_team_builder_real_stats.json",
                            seed=self.seed + idx,
                        ),
                        config,
                        training=False,
                        stochastic=False,
                    )
                    for idx, (team_id, path) in enumerate(RL_CHECKPOINTS.items(), start=1)
                }
            else:
                self.agents = {
                    "T2": AggressiveBidder(config),
                    "T3": EconomistBidder(config),
                    "T4": TeamBuilderBidder(config),
                    "T5": AdaptiveTeamBuilderBidder(config),
                    "T6": SpoilerHybridAlpha(config),
                    "T7": SpoilerHybridBeta(config),
                }
            self.tracker = OpponentTracker(tuple(t.team_id for t in self.engine.teams), config.starting_budget_cr)
            self._turn_deadline: float | None = None
            self._notice = ""
            self._skipped_rounds: set[str] = set()
            state = self.engine.start_next_lot()
            if state is not None:
                self._turn_deadline = time.time() + COMMON_TURN_SECONDS
                self._launch_bot_worker()

    def _record_action(self, team_id: str, action) -> None:
        state = self.engine.current_lot
        role = state.player.primary_role
        base = self.engine.config.base_price_for(state.player)
        self.engine.submit_action(team_id, action)
        self.tracker.observe_action(team_id, role, base, action)
        if state.result and state.result.winner_team_id and state.result.price_cr is not None:
            self.tracker.observe_winning_lot(state.result.winner_team_id, role, base, state.result.price_cr)

    def _launch_bot_worker(self) -> None:
        if self._bot_worker_running:
            return
        self._bot_worker_running = True
        self._bot_worker_token += 1
        token = self._bot_worker_token
        generation = self._game_generation
        threading.Thread(target=self._advance_bots, args=(generation, token), daemon=True).start()

    def _finish_bot_worker(self, token: int) -> None:
        if token == self._bot_worker_token:
            self._bot_worker_running = False

    def _advance_bots(self, generation: int, token: int) -> None:
        """Play bot turns on a shared 5-second auction floor."""
        try:
            bot_cursor = 0
            bot_ids = tuple(t.team_id for t in self.engine.teams if t.team_id != HUMAN_TEAM_ID)
            while True:
                with self.lock:
                    if generation != self._game_generation or self.engine.finished:
                        self._finish_bot_worker(token)
                        return
                    state = self.engine.current_lot
                    if state is None or state.status != "bidding":
                        self._turn_deadline = None
                        state = self.engine.start_next_lot()
                        if state is None:
                            self._finish_bot_worker(token)
                            return
                        if state.player.auction_round in self._skipped_rounds:
                            state.opted_out_team_ids.add(HUMAN_TEAM_ID)
                            if HUMAN_TEAM_ID in state.active_team_ids:
                                state.active_team_ids.remove(HUMAN_TEAM_ID)
                            state.action_log.append({
                                "team_id": HUMAN_TEAM_ID,
                                "action": "PASS",
                                "reason": f"Human skipped {state.player.auction_round}",
                            })
                        self._turn_deadline = time.time() + COMMON_TURN_SECONDS
                    if self._expire_lot_timer():
                        continue
                    eligible_bots = [
                        bot_ids[(bot_cursor + offset) % len(bot_ids)]
                        for offset in range(len(bot_ids))
                        if bot_ids[(bot_cursor + offset) % len(bot_ids)] in state.active_team_ids
                        and bot_ids[(bot_cursor + offset) % len(bot_ids)] != state.leading_team_id
                    ]
                    if not eligible_bots:
                        if state.leading_team_id == HUMAN_TEAM_ID or HUMAN_TEAM_ID in state.opted_out_team_ids:
                            self._close_current_lot()
                            continue
                        sleep_for = 0.15
                        actor_id = None
                    else:
                        actor_id = eligible_bots[0]
                        bot_cursor = (bot_ids.index(actor_id) + 1) % len(bot_ids)
                        sleep_for = 0.03 if HUMAN_TEAM_ID in state.opted_out_team_ids else random.uniform(*BOT_TURN_DELAY_SECONDS)
                time.sleep(sleep_for)
                if actor_id is None:
                    continue
                with self.lock:
                    if generation != self._game_generation or self.engine.finished:
                        self._finish_bot_worker(token)
                        return
                    state = self.engine.current_lot
                    if state is None or state.status != "bidding":
                        continue
                    if self._expire_lot_timer():
                        continue
                    if actor_id not in state.active_team_ids or actor_id == state.leading_team_id:
                        continue
                    state.current_actor_id = actor_id
                    agent = self.agents[actor_id]
                    observation = make_observation(
                        self.engine,
                        getattr(agent, "rating_noise_pct", 0.0),
                        self.tracker,
                        include_marginal=getattr(agent, "uses_marginal_value", False),
                    )
                    action = agent.choose_action(observation)
                    self._record_action(actor_id, action)
                    if state.status == "bidding" and isinstance(action, BidAction):
                        self._turn_deadline = time.time() + COMMON_TURN_SECONDS
                    elif state.status != "bidding":
                        self._turn_deadline = None
        except Exception as exc:
            with self.lock:
                if generation == self._game_generation:
                    self._notice = f"Bot turn stopped: {exc}"
                self._finish_bot_worker(token)

    def _close_current_lot(self) -> None:
        state = self.engine.current_lot
        if state is None or state.status != "bidding":
            return
        role = state.player.primary_role
        base = self.engine.config.base_price_for(state.player)
        self.engine.close_current_lot()
        if state.result and state.result.winner_team_id and state.result.price_cr is not None:
            self.tracker.observe_winning_lot(state.result.winner_team_id, role, base, state.result.price_cr)
        self._turn_deadline = None

    def _expire_lot_timer(self) -> bool:
        state = self.engine.current_lot
        if (self._turn_deadline is None or time.time() < self._turn_deadline
                or state is None or state.status != "bidding"):
            return False
        self._close_current_lot()
        if state.result and state.result.status == "sold":
            winner_name = next(t.display_name for t in self.engine.teams if t.team_id == state.result.winner_team_id)
            self._notice = f"Hammer fell! {state.player.player_name} sold to {winner_name} for ₹{state.result.price_cr:.2f} Cr."
        else:
            self._notice = f"Time expired! {state.player.player_name} went unsold."
        return True

    def human_action(self, action_name: str, amount: str | None = None) -> None:
        with self.lock:
            if self._expire_lot_timer():
                self._launch_bot_worker()
                return
            state = self.engine.current_lot
            if self.engine.finished or state is None:
                raise ValueError("The auction has finished")
            if state.status != "bidding":
                raise ValueError("This lot has already closed")
            if action_name in ("skip", "skip_pool"):
                if state.leading_team_id == HUMAN_TEAM_ID:
                    raise ValueError("You cannot skip while your bid is leading")
                if action_name == "skip_pool":
                    self._skipped_rounds.add(state.player.auction_round)
                if HUMAN_TEAM_ID not in state.opted_out_team_ids:
                    if HUMAN_TEAM_ID not in state.active_team_ids:
                        state.active_team_ids.append(HUMAN_TEAM_ID)
                    state.current_actor_id = HUMAN_TEAM_ID
                    reason = (
                        f"Human skipped {state.player.auction_round}"
                        if action_name == "skip_pool"
                        else "Human skipped lot"
                    )
                    self._record_action(HUMAN_TEAM_ID, PassAction(reason, permanent=True))
                self._notice = (
                    f"Skipping {state.player.auction_round} — bots are finishing this pool."
                    if action_name == "skip_pool"
                    else ""
                )
                self._launch_bot_worker()
                return
            if action_name == "bid":
                if HUMAN_TEAM_ID in state.opted_out_team_ids:
                    raise ValueError("You skipped this lot")
                if state.leading_team_id == HUMAN_TEAM_ID:
                    raise ValueError("Your bid is already leading")
                try:
                    bid_amount = Decimal(str(amount))
                except (InvalidOperation, TypeError):
                    raise ValueError("Enter a valid bid amount in Cr") from None
                if HUMAN_TEAM_ID not in state.active_team_ids:
                    state.active_team_ids.append(HUMAN_TEAM_ID)
                state.current_actor_id = HUMAN_TEAM_ID
                self._notice = ""
                self._record_action(HUMAN_TEAM_ID, BidAction(bid_amount, "Human bid"))
                if state.status == "bidding":
                    self._turn_deadline = time.time() + COMMON_TURN_SECONDS
                else:
                    self._turn_deadline = None
                self._launch_bot_worker()
                return
            raise ValueError("Choose bid or skip")

    @staticmethod
    def _team_counts(team) -> dict:
        return {
            "batting": sum(p.batting_capable for p in team.squad),
            "bowling": sum(p.bowling_capable for p in team.squad),
            "keepers": sum(p.is_wicketkeeper for p in team.squad),
        }

    def view(self) -> dict:
        with self.lock:
            if self._expire_lot_timer():
                self._launch_bot_worker()
            state = self.engine.current_lot
            current = None
            if state is not None:
                legal = (
                    self.engine.legal_actions(HUMAN_TEAM_ID, ignore_turn=True)
                    if state.status == "bidding" and HUMAN_TEAM_ID not in state.opted_out_team_ids
                    else {}
                )
                player = state.player
                active_team_ids = tuple(state.active_team_ids)
                turns_until_human = (active_team_ids.index(HUMAN_TEAM_ID)
                                     if HUMAN_TEAM_ID in active_team_ids else None)
                results_by_id = {r.player_id: r for r in self.engine.results}
                next_player_id = self.engine.future_players[0].player_id if self.engine.future_players else None
                pool = []
                for p_item in self.engine.players:
                    if p_item.auction_round != player.auction_round:
                        continue
                    if p_item.player_id == player.player_id:
                        p_state = "current"
                    elif p_item.player_id in results_by_id:
                        p_state = results_by_id[p_item.player_id].status
                    elif p_item.player_id == next_player_id:
                        p_state = "next"
                    else:
                        p_state = "upcoming"
                    pool.append({
                        "name": p_item.player_name,
                        "role": p_item.primary_role,
                        "state": p_state,
                    })
                current = {
                    "player": player.player_name,
                    "role": player.primary_role,
                    "round": player.auction_round,
                    "pool": pool,
                    "overall": round(player.ratings.overall_score, 1),
                    "ratings": {
                        "Batting score": round(player.ratings.batting_score, 1),
                        "Bowling score": round(player.ratings.bowling_score, 1),
                        "Fielding score": round(player.ratings.fielding_score, 1),
                    },
                    "stats": ({
                        "batting_innings": player.career_stats.batting_innings,
                        "runs": player.career_stats.runs,
                        "balls_faced": player.career_stats.balls_faced,
                        "average": player.career_stats.batting_average,
                        "strike_rate": player.career_stats.strike_rate,
                        "high_score": player.career_stats.high_score,
                        "fours": player.career_stats.fours,
                        "sixes": player.career_stats.sixes,
                        "fifties": player.career_stats.fifties,
                        "hundreds": player.career_stats.hundreds,
                        "overs_bowled": player.career_stats.overs_bowled,
                        "wickets": player.career_stats.wickets,
                        "economy": player.career_stats.economy,
                        "bowling_average": player.career_stats.bowling_average,
                        "bowling_strike_rate": player.career_stats.bowling_strike_rate,
                        "catches": player.career_stats.catches,
                        "run_outs": player.career_stats.run_outs,
                        "stumpings": player.career_stats.stumpings,
                    } if player.career_stats else None),
                    "base_price": str(self.engine.config.base_price_for(player)),
                    "minimum_increment": str(self.engine.config.increment_for(state.current_bid_cr or Decimal("0"))),
                    "current_bid": str(state.current_bid_cr) if state.current_bid_cr is not None else None,
                    "leader": next((t.display_name for t in self.engine.teams
                                     if t.team_id == state.leading_team_id), None),
                    "leader_id": state.leading_team_id,
                    "actor": state.current_actor_id,
                    "actor_name": next((t.display_name for t in self.engine.teams
                                        if t.team_id == state.current_actor_id), None),
                    "status": state.status,
                    "active_team_ids": active_team_ids,
                    "turns_until_human": turns_until_human,
                    "human_still_active": HUMAN_TEAM_ID in active_team_ids,
                    "human_opted_out": HUMAN_TEAM_ID in state.opted_out_team_ids,
                    "human_skipped_pool": player.auction_round in self._skipped_rounds,
                    "can_bid": legal.get("can_bid", False),
                    "minimum_bid": str(legal.get("minimum_bid_cr")) if legal.get("minimum_bid_cr") else None,
                    "deadline_at": self._turn_deadline if state.status == "bidding" else None,
                    "actions": [
                        {"team": next(t.display_name for t in self.engine.teams if t.team_id == item["team_id"]),
                         "action": item["action"],
                         "amount": str(item["amount_cr"]) if "amount_cr" in item else None,
                         "reason": item.get("reason", "")}
                        for item in state.action_log
                    ],
                }
            team_data = []
            for team in self.engine.teams:
                valid_seven = team.best_valid_seven_score(self.engine.config)
                best_seven_players = team.select_best_valid_seven(self.engine.config) if self.engine.finished else None
                best_seven_ids = {p.player_id for p in best_seven_players} if best_seven_players else set()
                team_data.append({
                    "id": team.team_id,
                    "name": team.display_name,
                    "spent": str(team.spent_cr),
                    "remaining": str(team.remaining_budget_cr),
                    "squad_size": len(team.squad),
                    "counts": self._team_counts(team),
                    "score": round(valid_seven, 1) if valid_seven is not None else None,
                    "value_per_cr": round(valid_seven / float(team.spent_cr), 2) if (valid_seven is not None and team.spent_cr > 0) else None,
                    "best_seven": [f"{p.player_name} ({p.primary_role})" for p in best_seven_players] if best_seven_players else [],
                    "bench": [f"{p.player_name} ({p.primary_role})" for p in team.squad if p.player_id not in best_seven_ids] if best_seven_players else [],
                    "validation": team.validate_completed_squad(self.engine.config) if self.engine.finished else [],
                    "squad": [p.player_name for p in team.squad],
                })
            summary = None
            if self.engine.finished:
                sold_results = [r for r in self.engine.results if r.status == "sold" and r.price_cr is not None]
                player_by_id = {p.player_id: p for p in self.engine.players}
                team_name_by_id = {t.team_id: t.display_name for t in self.engine.teams}
                top_buy = max(sold_results, key=lambda r: r.price_cr, default=None)
                best_value = max(
                    sold_results,
                    key=lambda r: player_by_id[r.player_id].overall_rating / float(r.price_cr),
                    default=None,
                )
                summary = {
                    "sold": len(sold_results),
                    "unsold": len(self.engine.results) - len(sold_results),
                    "top_buy": ({
                        "player": top_buy.player_name,
                        "winner": team_name_by_id.get(top_buy.winner_team_id, ""),
                        "price": str(top_buy.price_cr),
                    } if top_buy else None),
                    "best_value": ({
                        "player": best_value.player_name,
                        "winner": team_name_by_id.get(best_value.winner_team_id, ""),
                        "price": str(best_value.price_cr),
                        "overall": round(player_by_id[best_value.player_id].overall_rating, 1),
                    } if best_value else None),
                }
            recent_results = [
                {"player": r.player_name, "status": r.status,
                 "winner": next((t.display_name for t in self.engine.teams if t.team_id == r.winner_team_id), None),
                 "price": str(r.price_cr) if r.price_cr is not None else None}
                for r in self.engine.results[-12:]
            ]
            return {
                "seed": self.seed,
                "bot_mode": self.bot_mode,
                "finished": self.engine.finished,
                "lots_done": len(self.engine.results),
                "total_lots": len(self.engine.players),
                "notice": self._notice,
                "current": current,
                "teams": team_data,
                "summary": summary,
                "recent_results": recent_results,
                "data_source": "IPL career totals through 2026 (Cricsheet-derived)" if all(p.career_stats for p in self.engine.players)
                               else "Legacy synthetic demo data",
                "rating_formula": "Scores are role-relative 0–100 percentiles from career IPL totals. Bot estimates receive stable noise up to ±10%; the human view is exact.",
                "increment_rule": "₹10L below ₹2Cr · ₹20L from ₹2Cr to below ₹5Cr · ₹25L at ₹5Cr and above",
            }


GAME: LocalAuction | None = None


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "LocalAuction/1.0"

    def log_message(self, fmt: str, *args) -> None:
        print(f"[localhost] {self.address_string()} - {fmt % args}")

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        size = int(self.headers.get("Content-Length", "0"))
        if size > 16_384:
            raise ValueError("Request is too large")
        return json.loads(self.rfile.read(size) or b"{}")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/state":
            if GAME is None:
                self._json(503, {"error": "Auction server has not been initialized"})
                return
            self._json(200, GAME.view())
            return
        if path in ("/", "/index.html"):
            body = (STATIC_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
            if GAME is None:
                self._json(503, {"error": "Auction server has not been initialized"})
                return
            if path == "/api/action":
                GAME.human_action(payload.get("action"), payload.get("amount"))
            elif path == "/api/new":
                raw_seed = payload.get("seed")
                seed = int(raw_seed) if raw_seed not in (None, "") else None
                bot_mode = payload.get("bot_mode")
                GAME.new_game(seed, bot_mode)
            else:
                self._json(404, {"error": "Not found"})
                return
            self._json(200, GAME.view())
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # Keep the local UI alive and return actionable engine errors.
            self._json(400, {"error": str(exc)})


def main() -> int:
    import argparse
    import webbrowser

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=None,
                        help="Optional fixed seed; omit for a fresh randomized order and bot perception each game")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--bots", choices=("rules", "rl"), default="rules",
                        help="Bot backend to use: rule-based heuristics or trained RL policies")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser automatically")
    args = parser.parse_args()
    global GAME
    GAME = LocalAuction(args.csv, args.seed, bot_mode=args.bots)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), RequestHandler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Local IPL auction ready at {url} (seed {GAME.seed}). Press Ctrl+C to stop.", flush=True)
    try:
        if not args.no_browser:
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local auction server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
