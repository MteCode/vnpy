"""Enforce execution-day real-share lots and budgets before native matching."""
import math

from vnpy.trader.constant import Direction

from engine import AuditedEngine


class StrictAuditedEngine(AuditedEngine):
    def add_strategy(self, strategy_class, setting, signal_df):
        super().add_strategy(strategy_class, setting, signal_df)
        self.execution_adjustments = []

    def opening_value(self):
        value = 0.0
        for symbol in self.strategy.get_pos_symbols():
            current = self.history_data.get((self.datetime, symbol))
            cached = self.bars.get(symbol)
            price = current.open_price if current and current.open_price > 0 else cached.close_price if cached else 0
            value += self.strategy.get_pos(symbol)*price*self.sizes.get(symbol, 1)
        return value

    def adjust_buy(self, order):
        bar = self.history_data.get((self.datetime, order.vt_symbol))
        if bar is None or not bar.open_price or bar.volume <= 0:
            return False
        if bar.open_interest <= 0 or bar.close_price <= 0:
            raise ValueError("Missing execution-day adjustment factor")
        factor = bar.close_price/bar.open_interest
        real_shares = order.volume*factor
        rounded = math.floor(real_shares/100+1e-8)*100
        opening_value = self.opening_value()
        equity = self.cash+opening_value
        capital = min(equity, self.strategy.allocation_cap)
        _, slot = self.strategy.calculate_position_plan(equity, self.strategy.position_scale())
        room = max(0.0, capital*self.strategy.cash_ratio-opening_value)
        budget = min(self.cash, room, slot)
        price = bar.open_price*(1+self.slippage)
        while rounded > 0:
            adjusted_quantity = rounded/factor
            amount = adjusted_quantity*price*self.sizes.get(order.vt_symbol, 1)
            fee = self.fee(amount, Direction.LONG, self.datetime.date())
            if amount+fee <= budget+1e-8:
                break
            rounded -= 100
        if rounded <= 0 or rounded/factor*price < self.strategy.min_order_value:
            self.rejects["execution_budget_or_lot"] = self.rejects.get("execution_budget_or_lot", 0)+1
            self.cancel(order)
            return False
        quantity = rounded/factor
        if abs(quantity-order.volume) > 1e-8:
            self.execution_adjustments.append({"date": self.datetime, "symbol": order.vt_symbol,
                                               "requested_adjusted": order.volume, "filled_adjusted": quantity,
                                               "real_shares": rounded})
            order.volume = quantity
        return True

    def cross_order(self):
        # Match sequentially so every later buy sees earlier fills and their fees.
        orders = list(self.active_limit_orders.items())
        self.active_limit_orders.clear()
        for order_id, order in orders:
            self.active_limit_orders[order_id] = order
            if order.direction == Direction.LONG:
                bar = self.history_data.get((self.datetime, order.vt_symbol))
                if bar is not None and bar.open_price and bar.volume > 0:
                    if not self.adjust_buy(order):
                        continue
                elif bar is not None and bar.volume <= 0:
                    self.rejects["zero_volume"] = self.rejects.get("zero_volume", 0)+1
                    self.cancel(order)
                    continue
            super().cross_order()
            if self.active_limit_orders:
                raise ValueError("Unexpected unmatched order after daily matching")
