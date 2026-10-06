"""
A simple back the favourite strategy
"""
from __future__ import annotations

from backtest.context import MarketContext, MarketType, Order, RunnerState, Side
from backtest.strategy import Strategy


class BackFavourite(Strategy):
    def __init__(self, stake: float = 1.0):
        self.stake = stake
        self._bet_placed = False
        
    def _find_favourite(self, ctx: MarketContext) -> RunnerState | None:
        best_runner = None
        best_price = None

        for runner in ctx.runners:
            top = runner.pull_price_size(Side.BACK, depth=1)
            top_lay = runner.pull_price_size(Side.LAY, depth= 1)
            if top is None or top_lay is None:
                continue
            price, _ = top
            price_lay, _ = top_lay
            if price / price_lay <= 0.80:
                continue
            if best_price is None or price < best_price:
                best_price = price
                best_runner = runner

        return best_runner

    def on_market_open(self, ctx: MarketContext) -> None:
        self._bet_placed = False

    def on_snapshot(self, ctx: MarketContext) -> list[Order]:
        if self._bet_placed:
            return []

        favourite = self._find_favourite(ctx)
        if favourite is None:
            return []

        self._bet_placed = True
        return [Order(
            market_id=ctx.market_id,
            selection_id=favourite.selection_id,
            side=Side.BACK,
            stake=self.stake,
        )]


