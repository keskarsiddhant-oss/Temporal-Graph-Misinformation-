# =====================================================================
# MuMiN PARSER TESTS -- REMOVED FROM ACTIVE SCOPE (2026-07-08)
#
# MuMiN was removed from the active core dataset set this session
# (README Stage Log). This entire test module is commented out, not
# deleted -- preserved for the record and for git history. Do not
# delete this file. Do not uncomment without first re-adding MuMiN
# to the active scope in README Section 3 and un-commenting
# src/datasets/mumin_parser.py.
# =====================================================================

# """
# Unit tests for src/datasets/mumin_parser.py (README Section 7.3).
#
# Uses small REAL data, not synthetic fixtures -- two real claims (323929,
# 323943) and their real associated tweets/replies/retweets, extracted
# directly from the acquired MuMiN small-variant dataframes (via
# `mumin`'s `_load_dataset()`+`_shrink_dataset()`, the confirmed-safe,
# non-hydration-dependent path) into `tests/fixtures/mumin/*.csv`.
#
# Claim 323929 has exactly one discussed tweet (5 retweets, 1 reply, 1
# quote) -- the simple case. Claim 323943 has TWO discussed tweets --
# exercises the synthetic claim-root, multi-tweet-per-claim structure
# (README Section 3.1's documented real structural difference from
# PHEME/Twitter15/16).
# """
#
# from pathlib import Path
#
# import pandas as pd
# import pytest
#
# from src.datasets.mumin_parser import parse_claim, parse_dataset
#
# FIXTURES_ROOT = Path(__file__).parent.parent / "fixtures" / "mumin"
#
#
# def _load_fixtures():
#     claims = pd.read_csv(FIXTURES_ROOT / "claim.csv")
#     td = pd.read_csv(FIXTURES_ROOT / "tweet_discusses_claim.csv")
#     rt = pd.read_csv(FIXTURES_ROOT / "user_retweeted_tweet.csv")
#     rr = pd.read_csv(FIXTURES_ROOT / "reply_reply_to_tweet.csv")
#     rq = pd.read_csv(FIXTURES_ROOT / "reply_quote_of_tweet.csv")
#     return claims, td, rt, rr, rq
#
#
# class TestParseClaimSingleTweet:
#     """Claim 323929: one discussed tweet, 5 retweets, 1 reply, 1 quote."""
#
#     def test_root_is_synthetic_claim_node_with_no_text(self):
#         claims, td, rt, rr, rq = _load_fixtures()
#         claim_row = claims[claims.id == 323929].iloc[0].to_dict()
#         tweet_ids = td[td.tgt == 323929]["src"].astype(int).tolist()
#
#         record = parse_claim(
#             claim_id=323929,
#             claim_row=claim_row,
#             discussed_tweet_ids=tweet_ids,
#             retweets=list(rt[rt.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None)),
#             reply_to_edges=list(rr[rr.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None)),
#             quote_of_edges=list(rq[rq.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None)),
#         )
#         root = next(n for n in record.nodes if n.parent_id is None)
#         assert root.node_id == "claim:323929"
#         assert root.text is None
#         assert root.relative_time == 0.0
#
#     def test_every_node_has_text_none(self):
#         """Structure-only by construction, not by data-availability
#         accident -- enforced for every node, no exceptions."""
#         claims, td, rt, rr, rq = _load_fixtures()
#         claim_row = claims[claims.id == 323929].iloc[0].to_dict()
#         tweet_ids = td[td.tgt == 323929]["src"].astype(int).tolist()
#
#         record = parse_claim(
#             claim_id=323929,
#             claim_row=claim_row,
#             discussed_tweet_ids=tweet_ids,
#             retweets=list(rt[rt.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None)),
#             reply_to_edges=list(rr[rr.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None)),
#             quote_of_edges=list(rq[rq.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None)),
#         )
#         assert all(n.text is None for n in record.nodes)
#
#     def test_non_root_relative_time_is_nan(self):
#         """No per-tweet timestamp exists in this dataset (README Section
#         3.1) -- every non-root node must be NaN, not a fabricated 0.0 or
#         any other placeholder that could be mistaken for real timing."""
#         claims, td, rt, rr, rq = _load_fixtures()
#         claim_row = claims[claims.id == 323929].iloc[0].to_dict()
#         tweet_ids = td[td.tgt == 323929]["src"].astype(int).tolist()
#
#         record = parse_claim(
#             claim_id=323929,
#             claim_row=claim_row,
#             discussed_tweet_ids=tweet_ids,
#             retweets=list(rt[rt.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None)),
#             reply_to_edges=list(rr[rr.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None)),
#             quote_of_edges=list(rq[rq.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None)),
#         )
#         non_root = [n for n in record.nodes if n.parent_id is not None]
#         assert len(non_root) > 0
#         assert all(n.relative_time != n.relative_time for n in non_root)  # NaN != NaN
#
#     def test_node_counts_match_real_fixture(self):
#         """1 claim root + 1 tweet + 5 retweets + 1 reply_to + 1 quote_of = 9."""
#         claims, td, rt, rr, rq = _load_fixtures()
#         claim_row = claims[claims.id == 323929].iloc[0].to_dict()
#         tweet_ids = td[td.tgt == 323929]["src"].astype(int).tolist()
#         assert tweet_ids == [1376965991050182667]
#
#         retweets = list(rt[rt.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None))
#         reply_to = list(rr[rr.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None))
#         quotes = list(rq[rq.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None))
#         assert len(retweets) == 5
#         assert len(reply_to) == 1
#         assert len(quotes) == 1
#
#         record = parse_claim(323929, claim_row, tweet_ids, retweets, reply_to, quotes)
#         assert len(record.nodes) == 1 + 1 + 5 + 1 + 1  # claim + tweet + 5rt + 1reply + 1quote
#
#     def test_official_masks_are_threaded_through(self):
#         claims, td, rt, rr, rq = _load_fixtures()
#         claim_row = claims[claims.id == 323929].iloc[0].to_dict()
#         tweet_ids = td[td.tgt == 323929]["src"].astype(int).tolist()
#         record = parse_claim(323929, claim_row, tweet_ids, [], [], [])
#         assert record.official_masks is not None
#         assert record.official_masks["test_mask"] is True
#         assert record.official_masks["train_mask"] is False
#         assert record.official_masks["val_mask"] is False
#
#     def test_label_mapping(self):
#         claims, td, rt, rr, rq = _load_fixtures()
#         claim_row = claims[claims.id == 323929].iloc[0].to_dict()
#         tweet_ids = td[td.tgt == 323929]["src"].astype(int).tolist()
#         record = parse_claim(323929, claim_row, tweet_ids, [], [], [])
#         assert record.native_label == claim_row["label"]
#         assert record.primary_label in (0, 1)
#
#
# class TestParseClaimMultiTweet:
#     """Claim 323943: TWO discussed tweets under one claim -- the real
#     structural difference from PHEME/Twitter15/16's single-rooted trees."""
#
#     def test_two_tweets_both_attach_to_the_synthetic_claim_root(self):
#         claims, td, rt, rr, rq = _load_fixtures()
#         claim_row = claims[claims.id == 323943].iloc[0].to_dict()
#         tweet_ids = td[td.tgt == 323943]["src"].astype(int).tolist()
#         assert len(tweet_ids) == 2
#
#         retweets = list(rt[rt.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None))
#         reply_to = list(rr[rr.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None))
#         quotes = list(rq[rq.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None))
#
#         record = parse_claim(323943, claim_row, tweet_ids, retweets, reply_to, quotes)
#         tweet_nodes = [n for n in record.nodes if n.node_id.startswith("tweet:")]
#         assert len(tweet_nodes) == 2
#         assert all(n.parent_id == "claim:323943" for n in tweet_nodes)
#
#
# class TestRetweetCompositeKey:
#     """Regression-style test mirroring the Twitter15/16 discovery: a
#     single tweet can be retweeted by many users, so retweet node
#     identity must be a composite (user_id, tweet_id) key, not bare
#     tweet_id, or distinct retweets would collapse into one node."""
#
#     def test_multiple_retweets_of_same_tweet_stay_distinct(self):
#         claims, td, rt, rr, rq = _load_fixtures()
#         claim_row = claims[claims.id == 323929].iloc[0].to_dict()
#         tweet_ids = td[td.tgt == 323929]["src"].astype(int).tolist()
#         retweets = list(rt[rt.tgt.isin(tweet_ids)][["src", "tgt"]].astype(int).itertuples(index=False, name=None))
#         assert len(retweets) == 5  # 5 distinct real retweets of the same tweet
#
#         record = parse_claim(323929, claim_row, tweet_ids, retweets, [], [])
#         retweet_node_ids = {n.node_id for n in record.nodes if n.node_id.startswith("retweet:")}
#         assert len(retweet_node_ids) == 5  # must stay distinct, not collapse to 1
#
#
# class TestParseClaimSkipsUnknownParent:
#     def test_retweet_targeting_undiscussed_tweet_is_skipped_not_crashed(self):
#         claims, td, rt, rr, rq = _load_fixtures()
#         claim_row = claims[claims.id == 323929].iloc[0].to_dict()
#         tweet_ids = td[td.tgt == 323929]["src"].astype(int).tolist()
#         # a retweet targeting a tweet NOT in discussed_tweet_ids
#         bogus_retweets = [(999, 88888888888)]
#         record = parse_claim(323929, claim_row, tweet_ids, bogus_retweets, [], [])
#         assert not any(n.node_id.startswith("retweet:999") for n in record.nodes)
#
#
# class FakeMuminDataset:
#     """Minimal stand-in exposing .nodes/.rels the way a real, shrunk
#     MuminDataset does, built from the real CSV fixtures -- used only to
#     test parse_dataset's per-claim-loop and schema-check logic without
#     needing the full ~200MB real dataset loaded for every test run."""
#
#     def __init__(self):
#         claims, td, rt, rr, rq = _load_fixtures()
#         self.nodes = {
#             "tweet": pd.DataFrame({"tweet_id": td["src"].unique()}),
#             "claim": claims,
#             "reply": pd.DataFrame({"tweet_id": pd.concat([rr["src"], rq["src"]]).unique()}),
#             "user": pd.DataFrame({"user_id": rt["src"].unique()}),
#             "article": pd.DataFrame({"id": [], "url": []}),
#         }
#         self.rels = {
#             ("user", "follows", "user"): pd.DataFrame({"src": [], "tgt": []}),
#             ("user", "retweeted", "tweet"): rt,
#             ("reply", "reply_to", "tweet"): rr,
#             ("reply", "quote_of", "tweet"): rq,
#             ("tweet", "discusses", "claim"): td,
#             ("article", "discusses", "claim"): pd.DataFrame({"src": [], "tgt": []}),
#         }
#
#
# class TestParseDataset:
#     def test_parses_both_fixture_claims(self):
#         records = parse_dataset(FakeMuminDataset(), size="small")
#         cascade_ids = {r.cascade_id for r in records}
#         assert cascade_ids == {"323929", "323943"}
#
#     def test_no_schema_warning_for_expected_types(self, capsys):
#         parse_dataset(FakeMuminDataset(), size="small")
#         captured = capsys.readouterr()
#         assert "differ from the confirmed schema" not in captured.out
#
#     def test_flags_unexpected_node_type(self, capsys):
#         fake = FakeMuminDataset()
#         fake.nodes["image"] = pd.DataFrame({"id": [1]})  # not in confirmed schema
#         parse_dataset(fake, size="small")
#         captured = capsys.readouterr()
#         assert "node types" in captured.out
#         assert "differ from the confirmed schema" in captured.out
#
#     def test_flags_missing_mask(self, capsys):
#         fake = FakeMuminDataset()
#         fake.nodes["claim"] = fake.nodes["claim"].copy()
#         fake.nodes["claim"]["small_train_mask"] = False
#         fake.nodes["claim"]["small_val_mask"] = False
#         fake.nodes["claim"]["small_test_mask"] = False
#         parse_dataset(fake, size="small")
#         captured = capsys.readouterr()
#         assert "no official small train/val/test mask" in captured.out
#

# =====================================================================
# END OF COMMENTED-OUT MuMiN PARSER TESTS
# =====================================================================