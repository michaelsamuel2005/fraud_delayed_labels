"""
graph_features.py — network features for fraud detection.

Links transactions by shared customer, card, and merchant, then computes:
  1. Entity-level aggregate stats (transaction counts, fraud rates)
  2. Graph topology features (connected-component size, hops to nearest fraud node)

All features are computed with **temporal correctness**: when building features
for a given split, only labels from transactions whose timestamps are before
the delayed-label cutoff are used — exactly as in the training pipeline.

Usage
-----
    from src.graph_features import build_graph_features, GraphFeatureBuilder

    builder = GraphFeatureBuilder()
    builder.fit(train_delayed_df)           # learn entity stats from labelled training data
    X_graph_train = builder.transform(train_delayed_df)
    X_graph_val   = builder.transform(val_df)
    X_graph_test  = builder.transform(test_df)

    # merge with features from Project A
    X_train_full = pd.concat([X_a_train, X_graph_train], axis=1)
"""

from __future__ import annotations

import warnings
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------- config

GRAPH_FEATURE_COLS = [
    # entity aggregate stats
    "cust_tx_count",
    "cust_fraud_count",
    "cust_fraud_rate",
    "card_tx_count",
    "card_fraud_count",
    "card_fraud_rate",
    "merchant_tx_count",
    "merchant_fraud_count",
    "merchant_fraud_rate",
    # graph topology
    "cust_component_size",
    "merchant_component_size",
    "cust_hops_to_fraud",
    "merchant_hops_to_fraud",
    "cust_fraud_neighbour",    # 1 if any direct merchant-neighbour of this customer is fraud-associated
    "merchant_fraud_neighbour", # 1 if any direct customer-neighbour of this merchant is fraud-associated
]

_LARGE_HOPS = 99  # sentinel when no path to any fraud node


# ------------------------------------------------------------------- internals

def _node_id(entity_type: str, value) -> str:
    return f"{entity_type}::{value}"


def _bfs_distance_from_fraud_set(
    G: nx.Graph,
    fraud_nodes: set,
    node_type_prefix: str,
) -> Dict[str, int]:
    """
    Multi-source BFS from all fraud_nodes simultaneously.

    Returns a dict  node → min_hops  for every node in G whose id starts
    with node_type_prefix.  Nodes unreachable from any fraud node get
    _LARGE_HOPS.
    """
    # Only consider reachable from fraud sources that are actually in the graph
    sources = [n for n in fraud_nodes if G.has_node(n)]
    if not sources:
        return {n: _LARGE_HOPS for n in G.nodes if n.startswith(node_type_prefix)}

    # multi-source BFS
    dist: Dict[str, int] = {}
    queue: deque = deque()
    for s in sources:
        dist[s] = 0
        queue.append(s)

    while queue:
        node = queue.popleft()
        for nbr in G.neighbors(node):
            if nbr not in dist:
                dist[nbr] = dist[node] + 1
                queue.append(nbr)

    result = {}
    for n in G.nodes:
        if n.startswith(node_type_prefix):
            result[n] = dist.get(n, _LARGE_HOPS)
    return result


# --------------------------------------------------------------- main class

class GraphFeatureBuilder:
    """
    Fits on a labelled training dataframe; transforms any dataframe.

    Parameters
    ----------
    min_tx_for_rate : int
        Minimum transactions an entity must have before a fraud rate is
        reported (avoids noisy rates on new entities).  Below this, the
        rate is set to the global training fraud rate.
    """

    def __init__(self, min_tx_for_rate: int = 3):
        self.min_tx_for_rate = min_tx_for_rate
        self._fitted = False

        # entity stats  (populated by fit)
        self._cust_stats: pd.DataFrame = pd.DataFrame()
        self._card_stats: pd.DataFrame = pd.DataFrame()
        self._merchant_stats: pd.DataFrame = pd.DataFrame()
        self._global_fraud_rate: float = 0.0

        # graph topology  (populated by fit)
        self._G: Optional[nx.Graph] = None
        self._cust_component: Dict[str, int] = {}
        self._merchant_component: Dict[str, int] = {}
        self._cust_hops: Dict[str, int] = {}
        self._merchant_hops: Dict[str, int] = {}
        self._cust_fraud_nbr: Dict[str, int] = {}
        self._merchant_fraud_nbr: Dict[str, int] = {}

    # ---------------------------------------------------------------- fit

    def fit(self, df: pd.DataFrame) -> "GraphFeatureBuilder":
        """
        Learn entity statistics and graph topology from df.

        df is typically the delayed-label training split (isFraud may be
        0 for the last DELAY_DAYS — that is intentional; we only use
        labels that were available at training time).
        """
        df = df.copy()
        df["isFraud"] = df["isFraud"].fillna(0).astype(int)
        self._global_fraud_rate = float(df["isFraud"].mean())

        # --- entity aggregate stats
        self._cust_stats = self._aggregate(df, "customerId")
        self._card_stats = self._aggregate(df, "cardLast4Digits")
        self._merchant_stats = self._aggregate(df, "merchantName")

        # --- build bipartite graph: customer ↔ merchant nodes
        #     edges created for every transaction
        self._G = nx.Graph()
        for _, row in df.iterrows():
            c_node = _node_id("cust", row["customerId"])
            m_node = _node_id("merchant", row["merchantName"])
            self._G.add_edge(c_node, m_node)

        # mark fraud-associated nodes (entities that appear in ≥1 fraud tx)
        fraud_df = df[df["isFraud"] == 1]
        fraud_cust_nodes = {_node_id("cust", v) for v in fraud_df["customerId"].unique()}
        fraud_merch_nodes = {_node_id("merchant", v) for v in fraud_df["merchantName"].unique()}

        # --- connected component sizes (by entity type)
        for component in nx.connected_components(self._G):
            size = len(component)
            for n in component:
                if n.startswith("cust::"):
                    self._cust_component[n] = size
                elif n.startswith("merchant::"):
                    self._merchant_component[n] = size

        # --- BFS from fraud nodes → hop distances
        self._cust_hops = _bfs_distance_from_fraud_set(
            self._G, fraud_cust_nodes, "cust::"
        )
        self._merchant_hops = _bfs_distance_from_fraud_set(
            self._G, fraud_merch_nodes, "merchant::"
        )

        # --- direct fraud neighbourhood flags
        for n in self._G.nodes:
            if n.startswith("cust::"):
                # direct neighbours are merchant nodes; flag if any is fraud-associated
                self._cust_fraud_nbr[n] = int(
                    any(nbr in fraud_merch_nodes for nbr in self._G.neighbors(n))
                )
            elif n.startswith("merchant::"):
                self._merchant_fraud_nbr[n] = int(
                    any(nbr in fraud_cust_nodes for nbr in self._G.neighbors(n))
                )

        self._fitted = True
        return self

    # ---------------------------------------------------------------- transform

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame with GRAPH_FEATURE_COLS columns, indexed like df.
        Unknown entities (not seen at fit time) get sensible defaults.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        out = pd.DataFrame(index=df.index)
        gr = self._global_fraud_rate

        # --- entity aggregate stats
        out = self._join_stats(out, df, "customerId",     self._cust_stats,     "cust",     gr)
        out = self._join_stats(out, df, "cardLast4Digits",self._card_stats,     "card",     gr)
        out = self._join_stats(out, df, "merchantName",   self._merchant_stats, "merchant", gr)

        # --- graph topology: map via node id
        cust_nodes     = df["customerId"].map(lambda v: _node_id("cust", v))
        merchant_nodes = df["merchantName"].map(lambda v: _node_id("merchant", v))

        out["cust_component_size"] = cust_nodes.map(
            lambda n: self._cust_component.get(n, 1)
        ).astype(float)
        out["merchant_component_size"] = merchant_nodes.map(
            lambda n: self._merchant_component.get(n, 1)
        ).astype(float)
        out["cust_hops_to_fraud"] = cust_nodes.map(
            lambda n: self._cust_hops.get(n, _LARGE_HOPS)
        ).astype(float)
        out["merchant_hops_to_fraud"] = merchant_nodes.map(
            lambda n: self._merchant_hops.get(n, _LARGE_HOPS)
        ).astype(float)
        out["cust_fraud_neighbour"] = cust_nodes.map(
            lambda n: self._cust_fraud_nbr.get(n, 0)
        ).astype(float)
        out["merchant_fraud_neighbour"] = merchant_nodes.map(
            lambda n: self._merchant_fraud_nbr.get(n, 0)
        ).astype(float)

        assert list(out.columns) == GRAPH_FEATURE_COLS, (
            f"Column mismatch: {list(out.columns)}"
        )
        return out

    # ---------------------------------------------------------------- helpers

    def _aggregate(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """Compute tx_count, fraud_count, fraud_rate per entity value."""
        agg = (
            df.groupby(col)
            .agg(tx_count=("isFraud", "count"), fraud_count=("isFraud", "sum"))
            .reset_index()
        )
        agg["fraud_rate"] = np.where(
            agg["tx_count"] >= self.min_tx_for_rate,
            agg["fraud_count"] / agg["tx_count"],
            self._global_fraud_rate,
        )
        return agg.set_index(col)

    def _join_stats(
        self,
        out: pd.DataFrame,
        df: pd.DataFrame,
        entity_col: str,
        stats: pd.DataFrame,
        prefix: str,
        global_fraud_rate: float,
    ) -> pd.DataFrame:
        joined = df[[entity_col]].join(stats, on=entity_col, how="left")
        out[f"{prefix}_tx_count"]    = joined["tx_count"].fillna(0).astype(float).values
        out[f"{prefix}_fraud_count"] = joined["fraud_count"].fillna(0).astype(float).values
        out[f"{prefix}_fraud_rate"]  = joined["fraud_rate"].fillna(global_fraud_rate).astype(float).values
        return out

    # ---------------------------------------------------------------- persistence

    def to_dict(self) -> dict:
        """Serialise stats (not the graph) for lightweight saving."""
        return {
            "global_fraud_rate": self._global_fraud_rate,
            "min_tx_for_rate":   self.min_tx_for_rate,
            "cust_stats":    self._cust_stats.reset_index().to_dict(orient="records"),
            "card_stats":    self._card_stats.reset_index().to_dict(orient="records"),
            "merchant_stats":self._merchant_stats.reset_index().to_dict(orient="records"),
            "cust_component":    self._cust_component,
            "merchant_component":self._merchant_component,
            "cust_hops":         self._cust_hops,
            "merchant_hops":     self._merchant_hops,
            "cust_fraud_nbr":    self._cust_fraud_nbr,
            "merchant_fraud_nbr":self._merchant_fraud_nbr,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GraphFeatureBuilder":
        obj = cls(min_tx_for_rate=d["min_tx_for_rate"])
        obj._global_fraud_rate = d["global_fraud_rate"]
        obj._cust_stats     = pd.DataFrame(d["cust_stats"]).set_index("customerId")
        obj._card_stats     = pd.DataFrame(d["card_stats"]).set_index("cardLast4Digits")
        obj._merchant_stats = pd.DataFrame(d["merchant_stats"]).set_index("merchantName")
        obj._cust_component     = d["cust_component"]
        obj._merchant_component = d["merchant_component"]
        obj._cust_hops          = d["cust_hops"]
        obj._merchant_hops      = d["merchant_hops"]
        obj._cust_fraud_nbr     = d["cust_fraud_nbr"]
        obj._merchant_fraud_nbr = d["merchant_fraud_nbr"]
        # G is not restored (not needed post-fit)
        obj._fitted = True
        return obj


# ------------------------------------------------------------------ convenience

def build_graph_features(
    train_delayed: pd.DataFrame,
    *eval_dfs: pd.DataFrame,
) -> Tuple[GraphFeatureBuilder, List[pd.DataFrame]]:
    """
    Fit on train_delayed, transform all eval_dfs.

    Returns (builder, [X_graph_train, X_graph_eval1, ...]).
    """
    builder = GraphFeatureBuilder()
    builder.fit(train_delayed)
    results = [builder.transform(df) for df in (train_delayed, *eval_dfs)]
    return builder, results
