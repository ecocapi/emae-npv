"""The on-disk pair of portfolio states."""

from factor_lab.application.deal_pair import MATURED, NEW, DealPair


def test_joins_states_and_keeps_only_filled_fields():
    with DealPair() as pair:
        assert pair.load(pair.BEFORE, [{"deal_id": "2", "a": "x"}, {"deal_id": "10", "a": "y", "b": ""}]) == 2
        # a column first seen later must not shift the earlier rows
        assert pair.load(pair.AFTER, [{"deal_id": "2", "c": "z"}, {"deal_id": "11", "a": "w"}]) == 2
        assert list(pair.pairs()) == [
            ({"deal_id": "2", "a": "x"}, {"deal_id": "2", "c": "z"}),
            ({"deal_id": "10", "a": "y"}, None),
            (None, {"deal_id": "11", "a": "w"}),
        ]
        assert pair.total() == 3
        assert list(pair.ids()) == ["10", "11", "2"]


def test_streams_deals_by_kind_and_sample():
    with DealPair() as pair:
        pair.load(pair.BEFORE, [{"deal_id": "1"}, {"deal_id": "2"}])
        pair.load(pair.AFTER, [{"deal_id": "1"}, {"deal_id": "3"}])
        pair.classify([("1", 0, 5.0, 1.0), ("2", MATURED, None, None), ("3", NEW, None, None)])
        assert pair.kinds() == {0: 1, MATURED: 1, NEW: 1}
        assert list(pair.of_kind(0)) == [({"deal_id": "1"}, {"deal_id": "1"}, 5.0, 1.0)]
        assert list(pair.of_kind(NEW)) == [(None, {"deal_id": "3"}, None, None)]
        assert list(pair.state_of_kind(pair.BEFORE, 0)) == list(pair.state_of_kind(pair.AFTER, 0)) == [{"deal_id": "1"}]
        assert list(pair.state_of_kind(pair.AFTER, MATURED)) == []
        pair.set_sample(["1", "3"])
        assert list(pair.sampled(pair.BEFORE)) == [({"deal_id": "1"}, {"deal_id": "1"})]
        assert list(pair.sampled(pair.AFTER)) == [({"deal_id": "1"}, {"deal_id": "1"}), ({"deal_id": "3"}, None)]
