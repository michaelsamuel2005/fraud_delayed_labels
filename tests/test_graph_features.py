"""
test_graph_features.py — 24 tests for Project B network / graph features.

TC-G01 … TC-G24

All tests use small synthetic dataframes so the suite runs in < 5 seconds
without the 786K-row dataset present.
"""

import pytest
import numpy as np
import pandas as pd

from src.graph_features import (
    GraphFeatureBuilder,
    build_graph_features,
    GRAPH_FEATURE_COLS,
    _LARGE_HOPS,
    _node_id,
)


# ===================================================================== fixtures

@pytest.fixture
def tiny_df():
    """
    30-row synthetic transaction dataframe covering:
      - 3 customers  (C1, C2, C3)
      - 3 merchants  (M1, M2, M3)
      - 3 cards      (1111, 2222, 3333)
      - Some fraud, some clean
    Layout (each tuple = customer, card, merchant, isFraud):
      C1 → M1 (fraud × 3), C1 → M2 (clean × 2)
      C2 → M2 (clean × 3), C2 → M3 (fraud × 1)
      C3 → M3 (clean × 4), C3 → M1 (clean × 2)
    """
    base_dt = pd.Timestamp("2016-01-01")
    rows = []
    specs = [
        # (cust, card, merchant, is_fraud, count)
        ("C1", "1111", "M1", 1, 3),
        ("C1", "1111", "M2", 0, 2),
        ("C2", "2222", "M2", 0, 3),
        ("C2", "2222", "M3", 1, 1),
        ("C3", "3333", "M3", 0, 4),
        ("C3", "3333", "M1", 0, 2),
    ]
    for i, (cust, card, merch, fraud, n) in enumerate(specs):
        for j in range(n):
            rows.append({
                "customerId":             cust,
                "cardLast4Digits":        card,
                "merchantName":           merch,
                "isFraud":                fraud,
                "transactionAmount":      float(10 + i),
                "transactionDateTime":    base_dt + pd.Timedelta(hours=i*10 + j),
            })
    return pd.DataFrame(rows).sort_values("transactionDateTime").reset_index(drop=True)


@pytest.fixture
def fitted_builder(tiny_df):
    b = GraphFeatureBuilder()
    b.fit(tiny_df)
    return b


@pytest.fixture
def tiny_features(fitted_builder, tiny_df):
    return fitted_builder.transform(tiny_df)


# ===================================================================== tests

class TestGraphFeatureColumns:

    def test_tc_g01_column_names_match_spec(self, tiny_features):
        """TC-G01 | columns | Output columns match GRAPH_FEATURE_COLS exactly"""
        assert list(tiny_features.columns) == GRAPH_FEATURE_COLS

    def test_tc_g02_no_null_values(self, tiny_features):
        """TC-G02 | columns | No NaN or Inf values in feature matrix"""
        assert not tiny_features.isnull().any().any()
        assert not np.isinf(tiny_features.values).any()

    def test_tc_g03_index_preserved(self, fitted_builder, tiny_df):
        """TC-G03 | columns | Output index matches input DataFrame index"""
        X = fitted_builder.transform(tiny_df)
        assert list(X.index) == list(tiny_df.index)

    def test_tc_g04_row_count_preserved(self, tiny_df, tiny_features):
        """TC-G04 | columns | Output has the same number of rows as input"""
        assert len(tiny_features) == len(tiny_df)


class TestEntityStats:

    def test_tc_g05_cust_tx_count_correct(self, tiny_df, tiny_features):
        """TC-G05 | entity_stats | Customer C1 tx_count equals C1 rows in training data"""
        c1_rows = tiny_df[tiny_df["customerId"] == "C1"]
        expected = len(c1_rows)
        actual = tiny_features.loc[c1_rows.index, "cust_tx_count"].iloc[0]
        assert actual == expected

    def test_tc_g06_cust_fraud_count_correct(self, tiny_df, tiny_features):
        """TC-G06 | entity_stats | Customer C1 fraud_count = 3"""
        c1_rows = tiny_df[tiny_df["customerId"] == "C1"]
        actual = tiny_features.loc[c1_rows.index, "cust_fraud_count"].iloc[0]
        assert actual == 3.0

    def test_tc_g07_cust_fraud_rate_in_range(self, tiny_features):
        """TC-G07 | entity_stats | All cust_fraud_rate values in [0, 1]"""
        assert (tiny_features["cust_fraud_rate"] >= 0).all()
        assert (tiny_features["cust_fraud_rate"] <= 1).all()

    def test_tc_g08_merchant_fraud_rate_m1_elevated(self, tiny_df, tiny_features):
        """TC-G08 | entity_stats | Merchant M1 fraud rate > 0 (C1 committed fraud there)"""
        m1_rows = tiny_df[tiny_df["merchantName"] == "M1"]
        rate = tiny_features.loc[m1_rows.index, "merchant_fraud_rate"].iloc[0]
        assert rate > 0.0

    def test_tc_g09_clean_merchant_low_fraud_rate(self, tiny_df, tiny_features):
        """TC-G09 | entity_stats | Merchant M2 fraud rate less than merchant M1"""
        m1_rate = tiny_features.loc[
            tiny_df[tiny_df["merchantName"] == "M1"].index, "merchant_fraud_rate"
        ].iloc[0]
        m2_rate = tiny_features.loc[
            tiny_df[tiny_df["merchantName"] == "M2"].index, "merchant_fraud_rate"
        ].iloc[0]
        assert m2_rate < m1_rate

    def test_tc_g10_card_tx_count_positive(self, tiny_features):
        """TC-G10 | entity_stats | All card_tx_count values positive"""
        assert (tiny_features["card_tx_count"] > 0).all()

    def test_tc_g11_unknown_entity_fallback(self, fitted_builder, tiny_df):
        """TC-G11 | entity_stats | Unknown customer gets global fraud rate, not NaN"""
        new_row = tiny_df.iloc[[0]].copy()
        new_row["customerId"] = "UNSEEN_CUSTOMER"
        X = fitted_builder.transform(new_row)
        global_rate = fitted_builder._global_fraud_rate
        assert not np.isnan(X["cust_fraud_rate"].iloc[0])
        assert X["cust_tx_count"].iloc[0] == 0.0
        # fraud rate should be the global fallback
        assert abs(X["cust_fraud_rate"].iloc[0] - global_rate) < 1e-9


class TestGraphTopology:

    def test_tc_g12_component_size_at_least_one(self, tiny_features):
        """TC-G12 | graph_topology | All component sizes >= 1"""
        assert (tiny_features["cust_component_size"] >= 1).all()
        assert (tiny_features["merchant_component_size"] >= 1).all()

    def test_tc_g13_fraud_customer_hops_zero(self, fitted_builder, tiny_df):
        """TC-G13 | graph_topology | Fraud-associated customer node has hops_to_fraud == 0"""
        c1_node = _node_id("cust", "C1")
        hops = fitted_builder._cust_hops.get(c1_node, _LARGE_HOPS)
        # C1 is a fraud customer, so BFS from fraud set → distance 0
        assert hops == 0

    def test_tc_g14_clean_customer_nonzero_hops(self, fitted_builder, tiny_df):
        """TC-G14 | graph_topology | Non-fraud customer may have hops > 0"""
        c3_node = _node_id("cust", "C3")
        hops = fitted_builder._cust_hops.get(c3_node, _LARGE_HOPS)
        # C3 only transacts at M3 (C2 fraud at M3) and M1 (C1 fraud at M1)
        # so should be reachable within a few hops — just check it's not 0
        assert hops != 0

    def test_tc_g15_hops_non_negative(self, tiny_features):
        """TC-G15 | graph_topology | cust_hops_to_fraud and merchant_hops_to_fraud >= 0"""
        assert (tiny_features["cust_hops_to_fraud"] >= 0).all()
        assert (tiny_features["merchant_hops_to_fraud"] >= 0).all()

    def test_tc_g16_cust_fraud_neighbour_flag_binary(self, tiny_features):
        """TC-G16 | graph_topology | cust_fraud_neighbour is 0 or 1"""
        vals = tiny_features["cust_fraud_neighbour"].unique()
        assert all(v in {0.0, 1.0} for v in vals)

    def test_tc_g17_merchant_fraud_neighbour_m2_flagged(self, fitted_builder, tiny_df):
        """TC-G17 | graph_topology | Merchant M2 is flagged: C1 (fraud) shops there"""
        m2_node = _node_id("merchant", "M2")
        flag = fitted_builder._merchant_fraud_nbr.get(m2_node, 0)
        assert flag == 1

    def test_tc_g18_all_fraud_customers_flag_their_merchants(self, fitted_builder, tiny_df):
        """TC-G18 | graph_topology | Merchants visited by fraud customers have neighbour flag=1"""
        # C1 and C2 are fraud customers; M1, M2, M3 are their merchants
        for merch in ["M1", "M2", "M3"]:
            node = _node_id("merchant", merch)
            assert fitted_builder._merchant_fraud_nbr.get(node, 0) == 1, merch


class TestTemporalCorrectness:

    def test_tc_g19_fit_uses_only_training_labels(self, tiny_df):
        """TC-G19 | temporal | Builder fitted on subset does not leak future labels"""
        # Train on first 15 rows only; last 15 rows are "future"
        train = tiny_df.iloc[:15].copy()
        future = tiny_df.iloc[15:].copy()
        # Zero out future labels to simulate delayed labelling
        future["isFraud"] = 0
        builder = GraphFeatureBuilder()
        builder.fit(train)
        X = builder.transform(future)  # noqa: F841
        # Key check: global fraud rate computed from train only
        expected_rate = train["isFraud"].mean()
        assert abs(builder._global_fraud_rate - expected_rate) < 1e-9

    def test_tc_g20_unseen_entity_does_not_raise(self, fitted_builder, tiny_df):
        """TC-G20 | temporal | Transforming rows with new entities does not raise"""
        new_rows = tiny_df.iloc[:3].copy()
        new_rows["customerId"] = "BRAND_NEW_CUSTOMER"
        new_rows["merchantName"] = "BRAND_NEW_MERCHANT"
        X = fitted_builder.transform(new_rows)
        assert X.shape == (3, len(GRAPH_FEATURE_COLS))

    def test_tc_g21_no_data_loss_in_transform(self, fitted_builder, tiny_df):
        """TC-G21 | temporal | transform returns exactly one row per input row"""
        X = fitted_builder.transform(tiny_df)
        assert len(X) == len(tiny_df)


class TestBuildConvenienceFunction:

    def test_tc_g22_build_graph_features_returns_correct_shapes(self, tiny_df):
        """TC-G22 | api | build_graph_features returns builder + list of matching shapes"""
        train = tiny_df.iloc[:20]
        val   = tiny_df.iloc[20:]
        builder, (X_train, X_val) = build_graph_features(train, val)
        assert X_train.shape == (len(train), len(GRAPH_FEATURE_COLS))
        assert X_val.shape   == (len(val),   len(GRAPH_FEATURE_COLS))

    def test_tc_g23_serialise_and_restore(self, fitted_builder, tiny_df):
        """TC-G23 | persistence | to_dict / from_dict round-trip produces identical features"""
        import json
        d = fitted_builder.to_dict()
        # Confirm it round-trips through JSON (simulates saving to disk)
        d2 = json.loads(json.dumps(d, default=str))
        restored = GraphFeatureBuilder.from_dict(d2)
        X_original = fitted_builder.transform(tiny_df)
        X_restored  = restored.transform(tiny_df)
        pd.testing.assert_frame_equal(X_original, X_restored, check_exact=False, atol=1e-6)

    def test_tc_g24_transform_before_fit_raises(self, tiny_df):
        """TC-G24 | api | transform() before fit() raises RuntimeError"""
        builder = GraphFeatureBuilder()
        with pytest.raises(RuntimeError, match="fit"):
            builder.transform(tiny_df)
