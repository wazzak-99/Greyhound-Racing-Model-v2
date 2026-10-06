"""
A strategy that watches a runner's back/lay spread for a sudden WIDE -> TIGHT
collapse (e.g. 1.70-2.30 suddenly becoming 2.28-2.30) and immediately takes
the back price on offer when that happens.

Only fires when the BACK side is what moved (someone posted a generously high
back price, closing the gap towards the lay price) -- that's the side worth
backing, since it means a layer just gave away a price. If instead the LAY
side dropped down towards the back price, the back price never improved, so
there's nothing worth taking; this is a back-only strategy and that collapse
is ignored.

The market must also be observed WIDE first -- a market that is already tight
when the strategy starts watching it is left alone. Only ever places one bet
per market, then stops.
"""
from __future__ import annotations

from enum import Enum, auto

from backtest.context import MarketContext, Order, Side
from backtest.strategy import Strategy


class _SpreadState(Enum):
    WIDE = auto()
    TIGHT = auto()
    NEUTRAL = auto()


class TakeDegen(Strategy):
    def __init__(
        self,
        stake: float = 1.0,
        wide_ratio: float = 0.82,
        tight_ratio: float = 0.96,
    ):
        """
        stake:       Backing stake to place when a collapse is detected.
        wide_ratio:  back/lay price ratio at/below which a runner's spread
                     counts as "wide" (e.g. 1.70/2.30 = 0.74 <= 0.82 default).
        tight_ratio: back/lay price ratio at/above which a runner's spread
                     counts as "tight" (e.g. 2.28/2.30 = 0.99 >= 0.96 default).
        """
        self.stake = stake
        self.wide_ratio = wide_ratio
        self.tight_ratio = tight_ratio

        self._bet_placed = False
        self._prev_state: dict[int, _SpreadState] = {}
        # selection_id -> (back_price, lay_price) as of the previous snapshot
        self._prev_prices: dict[int, tuple[float, float]] = {}

    def _spread_state(self, ratio: float) -> _SpreadState:
        if ratio <= self.wide_ratio:
            return _SpreadState.WIDE
        if ratio >= self.tight_ratio:
            return _SpreadState.TIGHT
        return _SpreadState.NEUTRAL

    def on_market_open(self, ctx: MarketContext) -> None:
        self._bet_placed = False
        self._prev_state = {}
        self._prev_prices = {}

    def on_snapshot(self, ctx: MarketContext) -> list[Order]:
        if self._bet_placed:
            return []

        for runner in ctx.runners:
            top_back = runner.pull_price_size(Side.BACK, depth=1)
            top_lay = runner.pull_price_size(Side.LAY, depth=1)
            if top_back is None or top_lay is None:
                continue

            back_price, _ = top_back
            lay_price, _ = top_lay
            if lay_price <= 0:
                continue

            ratio = back_price / lay_price
            state = self._spread_state(ratio)

            prev_state = self._prev_state.get(runner.selection_id)
            prev_prices = self._prev_prices.get(runner.selection_id)

            self._prev_state[runner.selection_id] = state
            self._prev_prices[runner.selection_id] = (back_price, lay_price)

            # Only consider a WIDE -> TIGHT transition seen on consecutive
            # snapshots, i.e. the spread must *suddenly* collapse. A runner
            # with no prior WIDE reading (including one that's tight from
            # the very first snapshot) is left alone.
            if prev_state is not _SpreadState.WIDE or state is not _SpreadState.TIGHT:
                continue
            if prev_prices is None:
                continue

            prev_back, prev_lay = prev_prices
            back_delta = back_price - prev_back  # back price rising towards lay = a gift
            lay_delta = prev_lay - lay_price      # lay price dropping towards back = not our side

            # Require the back price to be the side that actually moved, and
            # to have moved by at least as much as the lay price did. If the
            # lay side is what collapsed instead, there's no improved back
            # price to take, so skip it.
            if back_delta <= 0 or back_delta < lay_delta:
                continue

            self._bet_placed = True
            print(f"[TakeDegen] {ctx.publish_time} - backing selection {runner.selection_id} @ {back_price} in market {ctx.market_id}")
            return [Order(
                market_id=ctx.market_id,
                selection_id=runner.selection_id,
                side=Side.BACK,
                price=back_price,
                stake=self.stake,
            )]

        return []
