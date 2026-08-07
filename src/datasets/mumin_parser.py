# =====================================================================
# MuMiN PARSER -- REMOVED FROM ACTIVE SCOPE (2026-07-08)
#
# MuMiN was removed from the active core dataset set this session
# (README Stage Log). This entire module is commented out, not
# deleted -- the full investigation (schema, timestamp findings,
# synthetic claim-root design, the mumin package bug workaround) is
# preserved below and in git history. Do not delete this file. Do
# not uncomment without first re-adding MuMiN to the active scope in
# README Section 3.
# =====================================================================

# """
# MuMiN dataset parser (README Section 3.1, Section 7.2).
#
# STRUCTURE-ONLY, BY CONSTRUCTION -- not by data-availability accident.
# Per the settled MuMiN scope decision (Section 3.1), every node this
# parser produces gets `text=None`, regardless of whether any text-like
# field is technically present in the loaded dataframes (it isn't, in the
# non-hydrated small variant used here, but this parser enforces the
# scope decision either way, not the absence of data).
#
# REAL STRUCTURAL DIFFERENCES FROM PHEME/TWITTER15/16 (discovered
# 2026-07-08 via live use of the `mumin` package, not previously known):
#
# 1. No per-tweet or per-reply timestamp exists anywhere in the
#    non-hydrated data -- only a per-CLAIM `date` field. PHEME and
#    Twitter15/16 both have per-post timing; MuMiN structurally does not,
#    without paid hydration (out of scope, Section 3.1). Every non-root
#    node's `relative_time` is therefore `float("nan")`, not a real
#    relative-to-root value -- this is a genuine dataset limitation, not a
#    parser gap, and callers must treat MuMiN's temporal signal as absent,
#    not just noisy.
#
# 2. A MuMiN claim is not a single-rooted propagation tree the way a PHEME
#    thread or a Twitter15/16 claim is -- a claim can be `discusses`ed by
#    MULTIPLE distinct tweets (confirmed: 5,261 discusses edges across
#    2,183 small-variant claims). To keep one CascadeRecord per claim
#    (consistent with the other three parsers) while still representing
#    this real one-to-many structure, this parser introduces a SYNTHETIC
#    claim-root node (`node_id="claim:<id>"`, `text=None`,
#    `relative_time=0.0`) and attaches every discussed tweet as a direct
#    child of it. This is a deliberate structural adaptation, documented
#    here rather than silently forced into a single-tweet-root shape it
#    doesn't have.
#
# 3. Retweets are edges from a `user` to a `tweet`
#    (`(user, retweeted, tweet)`), and the same tweet can be retweeted by
#    many distinct users -- exactly the tid-collapse risk found in
#    Twitter15/16 (Section 3.3/3.4), so retweet node identity here is also
#    a composite key, `"retweet:<user_id>:<tweet_id>"`, not the bare
#    tweet_id.
#
# 4. Replies (`reply` node type) attach directly to a `tweet` node via
#    `reply_to`/`quote_of` edges -- never to another `reply` -- so no
#    reply-to-reply nesting exists in this schema, unlike PHEME's genuine
#    multi-level reply chains.
#
# 5. `(user, follows, user)` is a general social-network relation, not
#    scoped to any particular claim's discussion -- it is deliberately NOT
#    included in per-claim CascadeRecords, since it doesn't belong to the
#    rumour-cascade definition (Section 2.2) for any single claim.
#
# ACQUISITION NOTE: the installed `mumin` package (v1.10.0)'s public
# `compile()` method has a confirmed real bug/regression -- it requires a
# Twitter bearer token even to finish building a non-hydrated,
# structure-only dataset (contradicting the documented "works without a
# token for pre-compiled data" feature, Section 3.1). This parser
# therefore operates on dataframes produced by the package's lower-level,
# confirmed-safe-without-hydration methods (`_load_dataset()` then
# `_shrink_dataset()`) rather than the broken public `compile()`. The
# package's own `_filter_relations()`/`_remove_islands()`/
# `_filter_node_features()` were tested and found to assume post-hydration
# state (they index nodes by hydration-assigned IDs that don't exist yet)
# -- calling them here would silently destroy almost all data, so this
# parser does its own ID-based relation-to-node filtering instead.
# """
#
# from __future__ import annotations
#
# from typing import Any
#
# from src.datasets.label_mapping import map_to_primary_binary
# from src.datasets.schema import CascadeNode, CascadeRecord
#
# DATASET_NAME = "mumin"
#
#
# def parse_claim(
#     claim_id: int,
#     claim_row: dict[str, Any],
#     discussed_tweet_ids: list[int],
#     retweets: list[tuple[int, int]],
#     reply_to_edges: list[tuple[int, int]],
#     quote_of_edges: list[tuple[int, int]],
# ) -> CascadeRecord:
#     """
#     Parses one claim's structure into a CascadeRecord.
#
#     claim_row: a dict with at least "label" and the three official mask
#         keys "small_train_mask"/"small_val_mask"/"small_test_mask".
#     discussed_tweet_ids: tweet IDs from (tweet, discusses, claim) whose
#         tgt is this claim.
#     retweets: (user_id, tweet_id) pairs from (user, retweeted, tweet)
#         whose tgt is one of this claim's discussed tweets.
#     reply_to_edges / quote_of_edges: (reply_tweet_id, target_tweet_id)
#         pairs from (reply, reply_to, tweet) / (reply, quote_of, tweet)
#         whose tgt is one of this claim's discussed tweets.
#
#     Every node gets `text=None` -- structure-only by construction (see
#     module docstring). Every non-root node gets `relative_time=float("nan")`
#     -- no per-tweet timestamp exists in this dataset (see module docstring).
#     """
#     claim_key = f"claim:{claim_id}"
#     nodes = [
#         CascadeNode(node_id=claim_key, parent_id=None, relative_time=0.0, text=None)
#     ]
#
#     tweet_keys: dict[int, str] = {}
#     for tweet_id in discussed_tweet_ids:
#         tweet_key = f"tweet:{tweet_id}"
#         tweet_keys[tweet_id] = tweet_key
#         nodes.append(
#             CascadeNode(
#                 node_id=tweet_key,
#                 parent_id=claim_key,
#                 relative_time=float("nan"),
#                 text=None,
#             )
#         )
#
#     for user_id, tweet_id in retweets:
#         parent_key = tweet_keys.get(tweet_id)
#         if parent_key is None:
#             # A retweet targeting a tweet not in this claim's discussed
#             # set should never happen given the caller pre-filters by
#             # discussed_tweet_ids, but guarded rather than assumed.
#             continue
#         nodes.append(
#             CascadeNode(
#                 node_id=f"retweet:{user_id}:{tweet_id}",
#                 parent_id=parent_key,
#                 relative_time=float("nan"),
#                 text=None,
#             )
#         )
#
#     for reply_tweet_id, target_tweet_id in reply_to_edges + quote_of_edges:
#         parent_key = tweet_keys.get(target_tweet_id)
#         if parent_key is None:
#             continue
#         nodes.append(
#             CascadeNode(
#                 node_id=f"reply:{reply_tweet_id}",
#                 parent_id=parent_key,
#                 relative_time=float("nan"),
#                 text=None,
#             )
#         )
#
#     native_label = claim_row["label"]
#     primary_label = map_to_primary_binary(DATASET_NAME, native_label)
#
#     masks = {
#         "train_mask": bool(claim_row["small_train_mask"]),
#         "val_mask": bool(claim_row["small_val_mask"]),
#         "test_mask": bool(claim_row["small_test_mask"]),
#     }
#
#     # The official masks are a hard constraint (Section 3.1) -- passed
#     # through CascadeRecord's dedicated `official_masks` field so
#     # downstream splitting code can never substitute a random split even
#     # by omission.
#     return CascadeRecord(
#         dataset=DATASET_NAME,
#         cascade_id=str(claim_id),
#         nodes=nodes,
#         native_label=native_label,
#         primary_label=primary_label,
#         official_masks=masks,
#     )
#
#
# def parse_dataset(dataset, size: str = "small") -> list[CascadeRecord]:
#     """
#     Parses an entire (already `_load_dataset()`+`_shrink_dataset()`-ed)
#     `MuminDataset` object into a list of CascadeRecords, one per claim.
#
#     Flags (prints a warning for, rather than silently dropping) any
#     claim missing an official mask assignment, and any node/relation
#     type encountered that isn't in the confirmed schema (README Section
#     3.1) -- checked explicitly, not assumed stable across package
#     versions.
#     """
#     expected_node_types = {"tweet", "claim", "reply", "user", "article"}
#     expected_rel_types = {
#         ("user", "follows", "user"),
#         ("user", "retweeted", "tweet"),
#         ("reply", "reply_to", "tweet"),
#         ("reply", "quote_of", "tweet"),
#         ("tweet", "discusses", "claim"),
#         ("article", "discusses", "claim"),
#     }
#
#     actual_node_types = set(dataset.nodes.keys())
#     actual_rel_types = set(dataset.rels.keys())
#
#     if actual_node_types != expected_node_types:
#         print(
#             f"WARNING (mumin): node types {actual_node_types} differ from "
#             f"the confirmed schema {expected_node_types} -- "
#             f"unexpected: {actual_node_types - expected_node_types}, "
#             f"missing: {expected_node_types - actual_node_types}. "
#             "Needs manual review before trusting this parser's output."
#         )
#     if actual_rel_types != expected_rel_types:
#         print(
#             f"WARNING (mumin): relation types {actual_rel_types} differ "
#             f"from the confirmed schema {expected_rel_types} -- "
#             f"unexpected: {actual_rel_types - expected_rel_types}, "
#             f"missing: {expected_rel_types - actual_rel_types}. "
#             "Needs manual review before trusting this parser's output."
#         )
#
#     claims = dataset.nodes["claim"]
#     td = dataset.rels[("tweet", "discusses", "claim")]
#     rt = dataset.rels[("user", "retweeted", "tweet")]
#     rr = dataset.rels[("reply", "reply_to", "tweet")]
#     rq = dataset.rels[("reply", "quote_of", "tweet")]
#
#     mask_col_train = f"{size}_train_mask"
#     mask_col_val = f"{size}_val_mask"
#     mask_col_test = f"{size}_test_mask"
#
#     records: list[CascadeRecord] = []
#     unmasked_claims: list[int] = []
#
#     for _, claim in claims.iterrows():
#         claim_id = int(claim["id"])
#
#         has_mask = bool(
#             claim[mask_col_train] or claim[mask_col_val] or claim[mask_col_test]
#         )
#         if not has_mask:
#             unmasked_claims.append(claim_id)
#
#         discussed_tweet_ids = td[td.tgt == claim_id]["src"].astype(int).tolist()
#
#         retweets = list(
#             rt[rt.tgt.isin(discussed_tweet_ids)][["src", "tgt"]]
#             .astype(int)
#             .itertuples(index=False, name=None)
#         )
#         reply_to_edges = list(
#             rr[rr.tgt.isin(discussed_tweet_ids)][["src", "tgt"]]
#             .astype(int)
#             .itertuples(index=False, name=None)
#         )
#         quote_of_edges = list(
#             rq[rq.tgt.isin(discussed_tweet_ids)][["src", "tgt"]]
#             .astype(int)
#             .itertuples(index=False, name=None)
#         )
#
#         claim_row = {
#             "label": claim["label"],
#             "small_train_mask": claim[mask_col_train],
#             "small_val_mask": claim[mask_col_val],
#             "small_test_mask": claim[mask_col_test],
#         }
#
#         record = parse_claim(
#             claim_id=claim_id,
#             claim_row=claim_row,
#             discussed_tweet_ids=discussed_tweet_ids,
#             retweets=retweets,
#             reply_to_edges=reply_to_edges,
#             quote_of_edges=quote_of_edges,
#         )
#         records.append(record)
#
#     if unmasked_claims:
#         print(
#             f"WARNING (mumin): {len(unmasked_claims)} claim(s) have no "
#             f"official {size} train/val/test mask assigned: "
#             f"{unmasked_claims[:10]}{'...' if len(unmasked_claims) > 10 else ''}"
#         )
#
#     return records
#

# =====================================================================
# END OF COMMENTED-OUT MuMiN PARSER
# =====================================================================