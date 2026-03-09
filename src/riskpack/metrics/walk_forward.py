from __future__ import annotations

import numpy as np
import pandas as pd


def _ema_positions(prices: pd.Series, fast: int, slow: int) -> pd.Series:
    fast_ema = prices.ewm(span=fast, adjust=False).mean()
    slow_ema = prices.ewm(span=slow, adjust=False).mean()
    signal = np.where(fast_ema > slow_ema, 1.0, -1.0)
    return pd.Series(signal, index=prices.index)


def _strategy_returns(prices: pd.Series, fast: int, slow: int, cost_per_turn: float = 0.001) -> pd.Series:
    pos = _ema_positions(prices, fast, slow)
    ret = prices.pct_change().fillna(0.0)
    shifted_pos = pos.shift(1).fillna(0.0)

    turnover = pos.diff().abs().fillna(0.0)
    # Flip from -1 to +1 is 2 turns; this scales cost to side-based turnover.
    tx_cost = turnover * (cost_per_turn / 2.0)

    strat_ret = shifted_pos * ret - tx_cost
    strat_ret = strat_ret.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return strat_ret


def _metrics(returns: pd.Series) -> dict[str, float]:
    r = pd.to_numeric(returns, errors="coerce").fillna(0.0)
    vol = float(r.std(ddof=0))
    mean = float(r.mean())
    sharpe = float((mean / vol) * np.sqrt(252)) if vol > 1e-9 else 0.0

    equity = (1 + r).cumprod()
    running_max = equity.cummax().replace(0, np.nan)
    drawdown = (equity / running_max) - 1.0
    max_dd = float(drawdown.min()) if not drawdown.empty else 0.0

    total_return = float(equity.iloc[-1] - 1.0) if not equity.empty else 0.0
    robust_sharpe = sharpe * (1.0 + max_dd)

    return {
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "total_return": total_return,
        "robust_sharpe": robust_sharpe,
    }


def _pick_best_ema(train_prices: pd.Series, fast_grid: list[int], slow_grid: list[int], cost_per_turn: float) -> tuple[int, int, dict[str, float]]:
    best: tuple[int, int, dict[str, float]] | None = None

    for fast in fast_grid:
        for slow in slow_grid:
            if fast >= slow:
                continue
            returns = _strategy_returns(train_prices, fast=fast, slow=slow, cost_per_turn=cost_per_turn)
            score = _metrics(returns)
            if best is None or score["robust_sharpe"] > best[2]["robust_sharpe"]:
                best = (fast, slow, score)

    if best is None:
        return 5, 20, {"sharpe": 0.0, "max_drawdown": 0.0, "total_return": 0.0, "robust_sharpe": 0.0}
    return best


def run_walk_forward_ema(
    futures: pd.DataFrame,
    split_ratio: float = 0.7,
    train_windows: tuple[int, ...] = (60, 90, 120),
    test_windows: tuple[int, ...] = (20, 30, 40),
    fast_grid: tuple[int, ...] = (5, 7, 10, 14),
    slow_grid: tuple[int, ...] = (20, 28, 40, 56),
    cost_per_turn: float = 0.001,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    f = futures.copy()
    f["date"] = pd.to_datetime(f["date"])

    crude = f[(f["asset"] == "crude_oil") & (f["tenor"] == 1)][["date", "settle"]].dropna().sort_values("date")
    if crude.empty or len(crude) < 150:
        empty_grid = pd.DataFrame(columns=["train_window", "test_window", "sharpe", "max_drawdown", "total_return", "robust_sharpe"])
        empty_unseen = pd.DataFrame(columns=["date", "strategy_return", "equity"])
        empty_summary = pd.DataFrame(columns=["selected_fast", "selected_slow", "train_window", "test_window", "unseen_sharpe", "unseen_total_return", "unseen_max_drawdown"]) 
        return empty_grid, empty_unseen, empty_summary

    prices = crude.set_index("date")["settle"].astype(float)
    n = len(prices)
    split_idx = max(int(n * split_ratio), 130)
    split_idx = min(split_idx, n - 20)

    global_train = prices.iloc[:split_idx]
    unseen = prices.iloc[split_idx:]

    wf_rows: list[dict[str, float | int]] = []
    param_choice: dict[tuple[int, int], list[tuple[int, int]]] = {}

    fast_candidates = list(fast_grid)
    slow_candidates = list(slow_grid)

    for train_w in train_windows:
        for test_w in test_windows:
            if train_w < 20 or test_w < 5:
                continue

            step_returns = []
            chosen_pairs: list[tuple[int, int]] = []
            start = 0
            while start + train_w + test_w <= len(global_train):
                train_slice = global_train.iloc[start : start + train_w]
                test_slice = global_train.iloc[start + train_w : start + train_w + test_w]

                best_fast, best_slow, _ = _pick_best_ema(train_slice, fast_candidates, slow_candidates, cost_per_turn)
                chosen_pairs.append((best_fast, best_slow))
                test_returns = _strategy_returns(test_slice, fast=best_fast, slow=best_slow, cost_per_turn=cost_per_turn)
                step_returns.append(test_returns)

                start += test_w

            if not step_returns:
                continue

            joined = pd.concat(step_returns).sort_index()
            m = _metrics(joined)
            wf_rows.append(
                {
                    "train_window": int(train_w),
                    "test_window": int(test_w),
                    "sharpe": float(m["sharpe"]),
                    "max_drawdown": float(m["max_drawdown"]),
                    "total_return": float(m["total_return"]),
                    "robust_sharpe": float(m["robust_sharpe"]),
                }
            )
            param_choice[(int(train_w), int(test_w))] = chosen_pairs

    grid = pd.DataFrame(wf_rows)
    if grid.empty:
        empty_unseen = pd.DataFrame(columns=["date", "strategy_return", "equity"])
        empty_summary = pd.DataFrame(columns=["selected_fast", "selected_slow", "train_window", "test_window", "unseen_sharpe", "unseen_total_return", "unseen_max_drawdown"]) 
        return grid, empty_unseen, empty_summary

    best_row = grid.sort_values("robust_sharpe", ascending=False).iloc[0]
    tw = int(best_row["train_window"])
    vw = int(best_row["test_window"])

    chosen = param_choice.get((tw, vw), [])
    if chosen:
        # most frequent best pair in global training walk-forward
        counts = pd.Series(chosen).value_counts()
        selected_fast, selected_slow = counts.index[0]
    else:
        selected_fast, selected_slow = 7, 28

    unseen_returns = _strategy_returns(unseen, fast=int(selected_fast), slow=int(selected_slow), cost_per_turn=cost_per_turn)
    unseen_equity = (1 + unseen_returns).cumprod()
    unseen_frame = pd.DataFrame(
        {
            "date": unseen_returns.index,
            "strategy_return": unseen_returns.values,
            "equity": unseen_equity.values,
        }
    )

    unseen_m = _metrics(unseen_returns)
    summary = pd.DataFrame(
        [
            {
                "selected_fast": int(selected_fast),
                "selected_slow": int(selected_slow),
                "train_window": tw,
                "test_window": vw,
                "unseen_sharpe": float(unseen_m["sharpe"]),
                "unseen_total_return": float(unseen_m["total_return"]),
                "unseen_max_drawdown": float(unseen_m["max_drawdown"]),
                "cost_per_turn": float(cost_per_turn),
            }
        ]
    )

    numeric_cols_grid = ["sharpe", "max_drawdown", "total_return", "robust_sharpe"]
    grid[numeric_cols_grid] = grid[numeric_cols_grid].round(6)
    unseen_frame[["strategy_return", "equity"]] = unseen_frame[["strategy_return", "equity"]].round(6)
    summary[["unseen_sharpe", "unseen_total_return", "unseen_max_drawdown", "cost_per_turn"]] = summary[
        ["unseen_sharpe", "unseen_total_return", "unseen_max_drawdown", "cost_per_turn"]
    ].round(6)

    return grid, unseen_frame, summary
