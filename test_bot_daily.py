"""Offline checks; never call Telegram, PitchAPI, or The Odds API."""
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import bot
from telegram.error import TelegramError


class SelectionCriteriaTests(unittest.TestCase):
    def test_positive_ev_cannot_select_a_draw_leaning_match(self):
        probabilities = {'HOME': 0.40, 'DRAW': 0.36, 'AWAY': 0.24}
        self.assertIsNone(bot.decisive_win_outcome(probabilities, probabilities, probabilities))

    def test_draw_risk_above_28_percent_skips_the_whole_match(self):
        probabilities = {'HOME': 0.50, 'DRAW': 0.29, 'AWAY': 0.21}
        self.assertIsNone(bot.decisive_win_outcome(probabilities, probabilities, probabilities))

    def test_model_and_market_must_support_the_same_winner(self):
        dc = {'HOME': 0.20, 'DRAW': 0.20, 'AWAY': 0.60}
        market = {'HOME': 0.60, 'DRAW': 0.20, 'AWAY': 0.20}
        blended = {'HOME': 0.34, 'DRAW': 0.20, 'AWAY': 0.46}
        self.assertIsNone(bot.decisive_win_outcome(dc, market, blended))

    def test_decisive_home_win_can_pass(self):
        probabilities = {'HOME': 0.55, 'DRAW': 0.25, 'AWAY': 0.20}
        self.assertEqual(bot.decisive_win_outcome(probabilities, probabilities, probabilities), 'HOME')

    def test_h2h_is_capped_at_ten_percent(self):
        dc = {'HOME': 0.50, 'DRAW': 0.30, 'AWAY': 0.20}
        market = {'HOME': 0.40, 'DRAW': 0.35, 'AWAY': 0.25}
        h2h = {
            'total_matches': 10,
            'probabilities': {'HOME': 1.0, 'DRAW': 0.0, 'AWAY': 0.0},
        }
        blended = bot.blend_probabilities(dc, market, h2h)
        self.assertAlmostEqual(blended['HOME'], 0.52)
        self.assertAlmostEqual(blended['DRAW'], 0.285)
        self.assertAlmostEqual(blended['AWAY'], 0.195)
        self.assertAlmostEqual(sum(blended.values()), 1.0)

    def test_h2h_is_ignored_below_three_meetings(self):
        dc = {'HOME': 0.50, 'DRAW': 0.30, 'AWAY': 0.20}
        market = {'HOME': 0.40, 'DRAW': 0.35, 'AWAY': 0.25}
        h2h = {
            'total_matches': 2,
            'probabilities': {'HOME': 1.0, 'DRAW': 0.0, 'AWAY': 0.0},
        }
        blended = bot.blend_probabilities(dc, market, h2h)
        self.assertAlmostEqual(blended['HOME'], 0.465)
        self.assertAlmostEqual(blended['DRAW'], 0.3175)

    def test_h2h_unbeaten_run_handles_reversed_home_and_away_sides(self):
        data = {
            'home_team': {'id': 'city', 'name': 'Manchester City'},
            'away_team': {'id': 'ipswich', 'name': 'Ipswich Town'},
            'home_wins': 8,
            'draws': 2,
            'away_wins': 0,
            'recent_matches': [
                {
                    'time_utc': '2025-01-01T15:00:00Z',
                    'home': {'id': 'ipswich', 'name': 'Ipswich Town'},
                    'away': {'id': 'city', 'name': 'Manchester City'},
                    'score_home': 0,
                    'score_away': 3,
                    'finished': True,
                },
                {
                    'time_utc': '2024-01-01T15:00:00Z',
                    'home': {'id': 'city', 'name': 'Manchester City'},
                    'away': {'id': 'ipswich', 'name': 'Ipswich Town'},
                    'score_home': 2,
                    'score_away': 0,
                    'finished': True,
                },
                {
                    'time_utc': '2027-01-01T15:00:00Z',
                    'home': {'id': 'city', 'name': 'Manchester City'},
                    'away': {'id': 'ipswich', 'name': 'Ipswich Town'},
                    'score_home': None,
                    'score_away': None,
                    'finished': False,
                },
            ],
        }
        summary = bot.summarize_head_to_head(data, 'Manchester City', 'Ipswich Town')
        self.assertEqual(summary['total_matches'], 10)
        self.assertEqual(summary['home_unbeaten'], 2)
        self.assertEqual(summary['away_unbeaten'], 0)
        self.assertIn('unbeaten in last 2 H2H meetings', bot.format_h2h(summary, 'HOME'))


class DailyDeliveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'history.json'
        self.sender = AsyncMock()
        self.sender.__aenter__.return_value = self.sender
        self.now = dt.datetime(2026, 12, 11, 9, 0, tzinfo=bot.EAT)
        replacements = {
            'HISTORY_FILE': self.path,
            'TELEGRAM_BOT_TOKEN': 'offline-test-token',
            'TELEGRAM_CHAT_ID': 'offline-test-chat',
            'PITCHAPI_API_KEY': 'offline-test-pitch',
            'ODDS_API_KEY': 'offline-test-odds',
        }
        for name, value in replacements.items():
            patcher = patch.object(bot, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for patcher in (
            patch.object(bot, 'Bot', return_value=self.sender),
            patch.object(bot, 'now_eat', return_value=self.now),
            patch.object(bot, 'settle_pending_slips', return_value=[]),
            patch.object(bot, 'fetch_head_to_head', return_value=None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def fixture_and_model(self):
        kickoff = (dt.datetime.now(bot.UTC) + dt.timedelta(hours=3)).isoformat()
        fixture = {
            'id': 'offline-match', 'status': 'not_started', 'time_utc': kickoff,
            'league': {'id': 'offline-league', 'name': 'Premier League'},
            'home_team': {'name': 'Home United'}, 'away_team': {'name': 'Away City'},
        }
        model = {
            'converged': True, 'attack': {'Home United': 0.3, 'Away City': 0.0},
            'defense': {'Home United': 0.0, 'Away City': 0.0},
            'home_adv': 0.2, 'rho': -0.05,
            'team_games': {'Home United': 12, 'Away City': 12},
        }
        return fixture, model

    async def run_with_market(self, market):
        fixture, model = self.fixture_and_model()
        with patch.object(bot, 'fetch_pitchapi_matches', side_effect=[[fixture], []]), \
             patch.object(bot, 'fit_league_models', return_value={'offline-league': model}), \
             patch.object(bot, 'fetch_odds_for_sport', return_value=[]), \
             patch.object(bot, 'get_market_odds', return_value=market):
            await bot.main()

    async def test_daily_message_sent_once_with_persisted_history(self):
        with patch.object(bot, 'build_daily_slip', return_value=(None, '2026-12-11', 'No qualifying picks.')) as generate:
            await bot.main()
            await bot.main()
        self.sender.send_message.assert_awaited_once()
        generate.assert_called_once()
        self.assertIn('2026-12-11', json.loads(self.path.read_text())['daily_deliveries'])

    async def test_prediction_flows_through_model_message_and_saved_history(self):
        market = {'best_odds': {'HOME': 2.2, 'DRAW': 3.2, 'AWAY': 3.2},
                  'fair_probs': {'HOME': 0.45, 'DRAW': 0.28, 'AWAY': 0.27}}
        await self.run_with_market(market)
        self.sender.send_message.assert_awaited_once()
        saved = json.loads(self.path.read_text())
        pick = saved['slips']['2026-12-11']['picks'][0]
        self.assertEqual(pick['outcome'], 'HOME')
        self.assertEqual(pick['id'], 'offline-match')
        self.assertGreaterEqual(pick['ev'], 0.04)
        self.assertLessEqual(pick['draw_probability'], 0.28)
        self.assertIn('not a guaranteed win', self.sender.send_message.await_args.kwargs['text'])

    async def test_positive_ev_draw_is_never_posted(self):
        market = {'best_odds': {'HOME': 3.0, 'DRAW': 2.4, 'AWAY': 3.0},
                  'fair_probs': {'HOME': 0.45, 'DRAW': 0.45, 'AWAY': 0.10}}
        with patch.object(bot, 'predict_match_dc', return_value={
            'home_xg': 1.0, 'away_xg': 1.0,
            'probabilities': {'HOME': 0.10, 'DRAW': 0.45, 'AWAY': 0.45},
            'data_games_home': 12, 'data_games_away': 12,
        }):
            await self.run_with_market(market)
        self.assertEqual(json.loads(self.path.read_text())['slips'], {})
        self.assertIn('No decisive home/away picks', self.sender.send_message.await_args.kwargs['text'])

    async def test_positive_ev_underdog_without_market_agreement_is_not_posted(self):
        dc_probs = {'HOME': 0.15, 'DRAW': 0.20, 'AWAY': 0.65}
        market = {'best_odds': {'HOME': 1.8, 'DRAW': 3.0, 'AWAY': 2.5},
                  'fair_probs': {'HOME': 0.65, 'DRAW': 0.20, 'AWAY': 0.15}}
        with patch.object(bot, 'predict_match_dc', return_value={
            'home_xg': 1.0, 'away_xg': 2.0,
            'probabilities': dc_probs,
            'data_games_home': 12, 'data_games_away': 12,
        }):
            await self.run_with_market(market)
        self.assertEqual(json.loads(self.path.read_text())['slips'], {})
        self.assertIn('No decisive home/away picks', self.sender.send_message.await_args.kwargs['text'])

    async def test_failed_telegram_send_is_retryable_and_fails_job(self):
        self.sender.send_message.side_effect = TelegramError('offline failure')
        with patch.object(bot, 'build_daily_slip', return_value=(None, '2026-12-11', 'No qualifying picks.')):
            with self.assertRaisesRegex(RuntimeError, 'Telegram prediction delivery failed'):
                await bot.main()
        self.assertNotIn('2026-12-11', bot.load_history().get('daily_deliveries', {}))
        self.sender.send_message.side_effect = None
        with patch.object(bot, 'build_daily_slip', return_value=(None, '2026-12-11', 'No qualifying picks.')):
            await bot.main()
        self.assertIn('2026-12-11', bot.load_history()['daily_deliveries'])

    async def test_generation_failure_is_not_recorded_as_success(self):
        with patch.object(bot, 'build_daily_slip', side_effect=RuntimeError('offline API failure')):
            with self.assertRaisesRegex(RuntimeError, 'Prediction generation failed'):
                await bot.main()
        self.sender.send_message.assert_awaited_once()
        self.assertNotIn('2026-12-11', bot.load_history().get('daily_deliveries', {}))

    async def test_odds_key_is_required_to_generate_value_picks(self):
        with patch.object(bot, 'ODDS_API_KEY', ''):
            with self.assertRaisesRegex(RuntimeError, 'ODDS_API_KEY'):
                await bot.main()
        self.sender.send_message.assert_not_awaited()

    def test_schedule_is_9_am_nairobi(self):
        workflow = (Path(__file__).resolve().parents[1] / '.github/workflows/daily-predictions.yml').read_text()
        self.assertIn("cron: '0 6 * * *'", workflow)
        self.assertEqual(self.now.astimezone(bot.UTC).hour, 6)


if __name__ == '__main__':
    unittest.main()
