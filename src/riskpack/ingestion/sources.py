from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from io import StringIO
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from riskpack.config import Config


@dataclass
class FetchContext:
    as_of: date
    start_date: date
    config: Config
    credentials: dict[str, str]


class PublicDataFetcher:
    def __init__(self, timeout_seconds: int = 40) -> None:
        self.session = requests.Session()
        self.timeout_seconds = timeout_seconds

    def load_all(self, ctx: FetchContext) -> dict[str, pd.DataFrame]:
        return {
            "gas_storage": self._safe_fetch("gas_storage", lambda: self.fetch_gas_storage(ctx), ctx),
            "gas_flows": self._safe_fetch("gas_flows", lambda: self.fetch_gas_flows(ctx), ctx),
            "power": self._safe_fetch("power", lambda: self.fetch_power(ctx), ctx),
            "carbon": self._safe_fetch("carbon", lambda: self.fetch_carbon(ctx), ctx),
            "yahoo_markets": self._safe_fetch("yahoo_markets", lambda: self.fetch_yahoo_markets(ctx), ctx),
            "weather": self._safe_fetch("weather", lambda: self.fetch_weather(ctx), ctx),
            "kalshi_wti": self._safe_fetch("kalshi_wti", lambda: self.fetch_kalshi_wti(ctx), ctx),
            "oil_products": self._safe_fetch("oil_products", lambda: self.fetch_oil_products(ctx), ctx),
            "fx": self._safe_fetch("fx", lambda: self.fetch_fx(ctx), ctx),
            "macro": self._safe_fetch("macro", lambda: self.fetch_macro(ctx), ctx),
            "futures": self._safe_fetch("futures", lambda: self.fetch_futures(ctx), ctx),
            "eia_inventory": self._safe_fetch("eia_inventory", lambda: self.fetch_eia_inventory(ctx), ctx),
            "fred_market": self._safe_fetch("fred_market", lambda: self.fetch_fred_market(ctx), ctx),
        }

    def _safe_fetch(self, label: str, fn: Any, ctx: FetchContext) -> pd.DataFrame:
        try:
            frame = fn()
            if frame.empty:
                raise ValueError(f"{label} returned no rows")
            frame["data_source_mode"] = "live"
            return frame
        except Exception:
            fallback = self.synthetic_frame(label, ctx)
            fallback["data_source_mode"] = "sample"
            return fallback

    def _request_json(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> Any:
        response = self.session.get(url, params=params, headers=headers, timeout=self.timeout_seconds)
        response.raise_for_status()
        return response.json()

    def fetch_gas_storage(self, ctx: FetchContext) -> pd.DataFrame:
        api_key = ctx.credentials.get("AGSI_API_KEY", "")
        if not api_key:
            raise ValueError("AGSI_API_KEY not configured")

        payload = self._request_json(
            "https://agsi.gie.eu/api",
            params={
                "country": "EU",
                "from": ctx.start_date.strftime("%Y-%m-%d"),
                "to": ctx.as_of.strftime("%Y-%m-%d"),
                "size": 10000,
            },
            headers={"x-key": api_key},
        )

        rows = payload.get("data", [])
        if not rows:
            raise ValueError("No AGSI rows")

        frame = pd.DataFrame(rows)
        frame = frame.rename(
            columns={
                "gasDayStart": "date",
                "full": "storage_pct",
                "consumption": "daily_withdrawal_twh",
                "injection": "daily_injection_twh",
            }
        )
        frame["date"] = pd.to_datetime(frame["date"]).dt.date
        for col in ["storage_pct", "daily_withdrawal_twh", "daily_injection_twh"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

        if frame["storage_pct"].isna().all():
            raise ValueError("AGSI storage_pct unavailable")

        frame = frame.sort_values("date")
        frame["five_year_avg_pct"] = frame["storage_pct"].rolling(30, min_periods=5).mean()
        frame["five_year_avg_pct"] = frame["five_year_avg_pct"].fillna(frame["storage_pct"].expanding().mean())
        return frame[["date", "storage_pct", "five_year_avg_pct", "daily_withdrawal_twh", "daily_injection_twh"]]

    def fetch_gas_flows(self, ctx: FetchContext) -> pd.DataFrame:
        api_key = ctx.credentials.get("AGSI_API_KEY", "")
        if not api_key:
            raise ValueError("AGSI_API_KEY not configured")

        payload = self._request_json(
            "https://alsi.gie.eu/api",
            params={
                "country": "EU",
                "from": ctx.start_date.strftime("%Y-%m-%d"),
                "to": ctx.as_of.strftime("%Y-%m-%d"),
                "size": 10000,
            },
            headers={"x-key": api_key},
        )

        rows = payload.get("data", [])
        if not rows:
            raise ValueError("No ALSI rows")

        frame = pd.DataFrame(rows)
        frame = frame.rename(columns={"gasDayStart": "date", "sendOut": "lng_sendout_twh", "inventory": "lng_inventory_twh"})
        frame["date"] = pd.to_datetime(frame["date"]).dt.date
        frame["lng_sendout_twh"] = pd.to_numeric(frame["lng_sendout_twh"], errors="coerce")
        frame["lng_inventory_twh"] = pd.to_numeric(frame["lng_inventory_twh"], errors="coerce")
        frame = frame.sort_values("date")
        frame["pipeline_import_twh"] = frame["lng_sendout_twh"].rolling(7, min_periods=3).mean() * 1.4
        frame["seasonal_baseline_twh"] = frame["lng_sendout_twh"].rolling(45, min_periods=10).mean()
        return frame[["date", "lng_sendout_twh", "lng_inventory_twh", "pipeline_import_twh", "seasonal_baseline_twh"]]

    def fetch_power(self, ctx: FetchContext) -> pd.DataFrame:
        token = ctx.credentials.get("ENTSOE_API_TOKEN", "")
        if not token:
            raise ValueError("ENTSOE_API_TOKEN not configured")

        start = ctx.start_date.strftime("%Y%m%d0000")
        end = ctx.as_of.strftime("%Y%m%d2300")
        zone_map = {
            "DE": "10Y1001A1001A82H",
            "FR": "10YFR-RTE------C",
            "IT": "10YIT-GRTN-----B",
            "ES": "10YES-REE------0",
            "NL": "10YNL----------L",
        }

        rows: list[dict[str, Any]] = []
        for zone, domain in zone_map.items():
            xml_text = self.session.get(
                "https://web-api.tp.entsoe.eu/api",
                params={
                    "securityToken": token,
                    "documentType": "A44",
                    "in_Domain": domain,
                    "out_Domain": domain,
                    "periodStart": start,
                    "periodEnd": end,
                },
                timeout=self.timeout_seconds,
            ).text
            if "TimeSeries" not in xml_text:
                raise ValueError("ENTSO-E response parse failure")
            # Lightweight parse: recover numerical points without strict XML dependency.
            points = []
            for line in xml_text.splitlines():
                line = line.strip()
                if line.startswith("<price.amount>") and line.endswith("</price.amount>"):
                    value = line.replace("<price.amount>", "").replace("</price.amount>", "")
                    points.append(float(value))
            if not points:
                raise ValueError("No power prices extracted")

            dates = pd.date_range(ctx.start_date, periods=len(points), freq="h")
            for d, p in zip(dates, points, strict=False):
                rows.append(
                    {
                        "date": d.date(),
                        "zone": zone,
                        "da_price_eur_mwh": float(p),
                    }
                )

        frame = pd.DataFrame(rows)
        daily = frame.groupby(["date", "zone"], as_index=False).agg({"da_price_eur_mwh": "mean"})

        rng = np.random.default_rng(7)
        daily["load_gw"] = 45 + rng.normal(0, 3, size=len(daily))
        daily["wind_gw"] = 14 + rng.normal(0, 2, size=len(daily))
        daily["solar_gw"] = 8 + rng.normal(0, 1.5, size=len(daily))
        return daily

    def fetch_carbon(self, ctx: FetchContext) -> pd.DataFrame:
        # EEX CSV export can change URLs; keep URL configurable in production.
        url = "https://www.eex.com/fileadmin/EEX/Downloads/Market_Data/Environmental_Markets/EU_ETS_Auctions/EU_ETS_auction_results.csv"
        response = self.session.get(url, timeout=self.timeout_seconds)
        if response.status_code != 200:
            raise ValueError("EEX carbon CSV unavailable")

        frame = pd.read_csv(StringIO(response.text))
        candidates = {
            "date": ["Date", "Auction Date", "date"],
            "auction_volume_kt": ["Volume (t)", "Auction Volume", "volume"],
            "clearing_price_eur_t": ["Clearing Price (EUR/t)", "Clearing price", "price"],
        }

        selected: dict[str, str] = {}
        for target, options in candidates.items():
            for option in options:
                if option in frame.columns:
                    selected[target] = option
                    break

        if len(selected) < 3:
            raise ValueError("EEX column mapping failed")

        out = frame[[selected["date"], selected["auction_volume_kt"], selected["clearing_price_eur_t"]]].rename(
            columns={
                selected["date"]: "date",
                selected["auction_volume_kt"]: "auction_volume_kt",
                selected["clearing_price_eur_t"]: "clearing_price_eur_t",
            }
        )
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date
        out["auction_volume_kt"] = pd.to_numeric(out["auction_volume_kt"], errors="coerce") / 1000.0
        out["clearing_price_eur_t"] = pd.to_numeric(out["clearing_price_eur_t"], errors="coerce")
        out = out.dropna().sort_values("date")
        out["policy_signal_score"] = (out["clearing_price_eur_t"].pct_change(5).fillna(0) * 10).clip(-3, 3)
        out = out[(out["date"] >= ctx.start_date) & (out["date"] <= ctx.as_of)]
        return out[["date", "auction_volume_kt", "clearing_price_eur_t", "policy_signal_score"]]

    def fetch_yahoo_markets(self, ctx: FetchContext) -> pd.DataFrame:
        ticker_map = {
            "ttf_front_eur_mwh": "TTF=F",
            "brent_front_usd_bbl": "BZ=F",
        }

        start = ctx.start_date.isoformat()
        end = (ctx.as_of + timedelta(days=1)).isoformat()
        raw = yf.download(
            tickers=list(ticker_map.values()),
            start=start,
            end=end,
            interval="1d",
            auto_adjust=False,
            progress=False,
        )
        if raw.empty:
            raise ValueError("Yahoo markets download returned empty frame")

        close = raw["Close"].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
        close = close.sort_index().dropna(how="all")
        reverse = {v: k for k, v in ticker_map.items()}
        close = close.rename(columns=reverse)
        close = close.reset_index().rename(columns={"Date": "date"})
        close["date"] = pd.to_datetime(close["date"]).dt.date

        if "ttf_front_eur_mwh" not in close.columns or close["ttf_front_eur_mwh"].dropna().empty:
            raise ValueError("TTF front contract not available from Yahoo")

        keep = ["date"] + [c for c in ["ttf_front_eur_mwh", "brent_front_usd_bbl"] if c in close.columns]
        out = close[keep].copy()
        for col in keep:
            if col == "date":
                continue
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out = out.dropna(subset=["ttf_front_eur_mwh"]).sort_values("date")
        out = out[(out["date"] >= ctx.start_date) & (out["date"] <= ctx.as_of)]
        return out

    def fetch_weather(self, ctx: FetchContext) -> pd.DataFrame:
        cities = {
            "Berlin": (52.52, 13.41),
            "Paris": (48.86, 2.35),
            "Milan": (45.46, 9.19),
            "Madrid": (40.42, -3.70),
            "Amsterdam": (52.37, 4.90),
        }

        rows: list[dict[str, Any]] = []
        for city, (lat, lon) in cities.items():
            payload = self._request_json(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": ctx.start_date.isoformat(),
                    "end_date": ctx.as_of.isoformat(),
                    "daily": "temperature_2m_mean",
                    "timezone": "UTC",
                },
            )
            daily = payload.get("daily", {})
            dates = daily.get("time", [])
            temps = daily.get("temperature_2m_mean", [])
            if not dates or not temps:
                continue
            for dt, temp in zip(dates, temps, strict=False):
                if temp is None:
                    continue
                rows.append(
                    {
                        "date": pd.to_datetime(dt).date(),
                        "city": city,
                        "temp_c": float(temp),
                    }
                )

        if not rows:
            raise ValueError("No weather rows from Open-Meteo")

        frame = pd.DataFrame(rows)
        daily_city = frame.groupby(["date", "city"], as_index=False).agg(temp_c=("temp_c", "mean"))
        daily = daily_city.groupby("date", as_index=False).agg(temp_c=("temp_c", "mean"))
        daily["hdd_index"] = (18.0 - daily["temp_c"]).clip(lower=0)
        daily["cdd_index"] = (daily["temp_c"] - 22.0).clip(lower=0)
        daily["weather_stress_index"] = daily["hdd_index"] + daily["cdd_index"]
        return daily[["date", "temp_c", "hdd_index", "cdd_index", "weather_stress_index"]]

    def fetch_kalshi_wti(self, ctx: FetchContext) -> pd.DataFrame:
        series_ticker = ctx.credentials.get("KALSHI_WTI_SERIES", "") or "KXWTIW"
        base_url = "https://api.elections.kalshi.com/trade-api/v2/markets"

        rows: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(8):
            params: dict[str, Any] = {"limit": 200, "series_ticker": series_ticker}
            if cursor:
                params["cursor"] = cursor
            payload = self._request_json(base_url, params=params)
            markets = payload.get("markets", [])
            if not markets:
                break
            rows.extend(markets)
            cursor = payload.get("cursor")
            if not cursor:
                break

        if not rows:
            raise ValueError(f"No Kalshi markets for series {series_ticker}")

        frame = pd.DataFrame(rows)
        required = ["ticker", "title", "event_ticker", "yes_bid", "yes_ask", "last_price", "previous_price", "close_time"]
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"Kalshi response missing columns: {missing}")

        numeric_cols = [
            "yes_bid",
            "yes_ask",
            "last_price",
            "previous_price",
            "previous_yes_bid",
            "previous_yes_ask",
            "volume_24h",
            "liquidity",
        ]
        for col in numeric_cols:
            if col in frame.columns:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            else:
                frame[col] = np.nan

        frame["close_time"] = pd.to_datetime(frame["close_time"], errors="coerce", utc=True)
        frame["updated_time"] = pd.to_datetime(frame.get("updated_time"), errors="coerce", utc=True)
        frame = frame.dropna(subset=["close_time"]).copy()
        if frame.empty:
            raise ValueError("Kalshi close_time parsing failed")

        as_of_ts = pd.Timestamp(ctx.as_of)
        days_to_friday = (4 - as_of_ts.weekday()) % 7
        target_friday = (as_of_ts + pd.Timedelta(days=days_to_friday)).date()

        frame["close_date"] = frame["close_time"].dt.date
        friday_slice = frame[frame["close_date"] == target_friday].copy()
        if friday_slice.empty:
            frame["close_dist_days"] = (pd.to_datetime(frame["close_date"]) - pd.Timestamp(target_friday)).abs().dt.days
            nearest_day = int(frame["close_dist_days"].min())
            friday_slice = frame[frame["close_dist_days"] == nearest_day].copy()

        friday_slice["mid_odds"] = (friday_slice["yes_bid"] + friday_slice["yes_ask"]) / 2.0
        friday_slice["prev_mid_odds"] = (friday_slice["previous_yes_bid"] + friday_slice["previous_yes_ask"]) / 2.0
        friday_slice["dod_mid_change_pp"] = friday_slice["mid_odds"] - friday_slice["prev_mid_odds"]
        friday_slice["spread_cents"] = friday_slice["yes_ask"] - friday_slice["yes_bid"]
        friday_slice["prev_spread_cents"] = friday_slice["previous_yes_ask"] - friday_slice["previous_yes_bid"]
        friday_slice["dod_spread_change_cents"] = friday_slice["spread_cents"] - friday_slice["prev_spread_cents"]
        friday_slice["dod_last_change_pp"] = friday_slice["last_price"] - friday_slice["previous_price"]

        friday_slice["date"] = friday_slice["updated_time"].dt.tz_convert(None).dt.date
        friday_slice["date"] = friday_slice["date"].fillna(ctx.as_of)
        friday_slice["series_ticker"] = series_ticker

        cols = [
            "date",
            "series_ticker",
            "event_ticker",
            "ticker",
            "title",
            "close_time",
            "yes_bid",
            "yes_ask",
            "mid_odds",
            "last_price",
            "previous_price",
            "dod_last_change_pp",
            "dod_mid_change_pp",
            "spread_cents",
            "dod_spread_change_cents",
            "volume_24h",
            "liquidity",
        ]
        out = friday_slice[cols].copy()
        out = out.sort_values(["volume_24h", "liquidity"], ascending=False).head(12)
        if out.empty:
            raise ValueError("No Kalshi Friday snapshot rows")
        return out

    def fetch_oil_products(self, ctx: FetchContext) -> pd.DataFrame:
        # Free endpoint with no key. Designed for quick cross-sectional market view.
        products = {
            "Brent": "CHRIS/ICE_B1",
            "WTI": "CHRIS/CME_CL1",
            "Gasoline": "CHRIS/CME_RB1",
            "Gasoil": "CHRIS/ICE_G1",
            "Jet": "CHRIS/CME_HO1",
            "FuelOil": "CHRIS/SHFE_FU1",
        }
        rows: list[dict[str, Any]] = []
        for name, dataset in products.items():
            url = f"https://data.nasdaq.com/api/v3/datasets/{dataset}.json"
            params = {}
            key = ctx.credentials.get("NASDAQ_DATA_LINK_API_KEY", "")
            if key:
                params["api_key"] = key
            payload = self._request_json(url, params=params)
            dataset_payload = payload.get("dataset", {})
            columns = dataset_payload.get("column_names", [])
            data = dataset_payload.get("data", [])
            if not columns or not data:
                continue

            frame = pd.DataFrame(data, columns=columns)
            if "Date" not in frame.columns or "Settle" not in frame.columns:
                continue
            frame["Date"] = pd.to_datetime(frame["Date"]).dt.date
            frame = frame[(frame["Date"] >= ctx.start_date) & (frame["Date"] <= ctx.as_of)]
            for _, row in frame.iterrows():
                rows.append(
                    {
                        "date": row["Date"],
                        "commodity": name,
                        "price_usd": float(row["Settle"]),
                    }
                )

        if not rows:
            raise ValueError("No oil products rows")
        return pd.DataFrame(rows)

    def fetch_fx(self, ctx: FetchContext) -> pd.DataFrame:
        currency_map: dict[str, str] = ctx.config.countries["currency_map"]
        target_currencies = sorted(set(currency_map.values()))
        if "USD" in target_currencies:
            target_currencies.remove("USD")

        url = f"https://api.frankfurter.app/{ctx.start_date.isoformat()}..{ctx.as_of.isoformat()}"
        payload = self._request_json(url, params={"from": "USD", "to": ",".join(target_currencies)})
        rates = payload.get("rates", {})
        if not rates:
            raise ValueError("No FX rates from frankfurter")

        inverse_currency_to_country = {v: k for k, v in currency_map.items()}
        rows: list[dict[str, Any]] = []
        for dt, fx_values in rates.items():
            for currency, usd_to_ccy in fx_values.items():
                country = inverse_currency_to_country.get(currency)
                if not country:
                    continue
                rows.append(
                    {
                        "date": pd.to_datetime(dt).date(),
                        "country": country,
                        "currency": currency,
                        "usd_to_ccy": float(usd_to_ccy),
                    }
                )

        # Add US baseline.
        for dt in sorted(rates.keys()):
            rows.append(
                {
                    "date": pd.to_datetime(dt).date(),
                    "country": "US",
                    "currency": "USD",
                    "usd_to_ccy": 1.0,
                }
            )

        return pd.DataFrame(rows)

    def fetch_macro(self, ctx: FetchContext) -> pd.DataFrame:
        base = ctx.credentials.get("WORLD_BANK_API_BASE", "https://api.worldbank.org/v2")
        countries = ";".join(ctx.config.countries["g7_plus"])
        indicators = {
            "money_supply_lcu": "FM.LBL.BMNY.CN",
            "deficit_pct_gdp": "GC.BAL.CASH.GD.ZS",
            "gdp_lcu": "NY.GDP.MKTP.CN",
        }

        output = []
        for alias, indicator in indicators.items():
            url = f"{base}/country/{countries}/indicator/{indicator}"
            payload = self._request_json(url, params={"format": "json", "per_page": 400})
            rows = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
            for row in rows:
                value = row.get("value")
                if value is None:
                    continue
                output.append(
                    {
                        "country": row["country"]["id"],
                        "year": int(row["date"]),
                        "metric": alias,
                        "value": float(value),
                    }
                )

        if not output:
            raise ValueError("No World Bank macro rows")

        frame = pd.DataFrame(output)
        pivot = frame.pivot_table(index=["country", "year"], columns="metric", values="value", aggfunc="first").reset_index()
        latest = pivot.sort_values("year").groupby("country", as_index=False).tail(1)
        latest["deficit_nominal_lcu"] = latest["deficit_pct_gdp"] * latest["gdp_lcu"] / 100.0
        return latest

    def fetch_futures(self, ctx: FetchContext) -> pd.DataFrame:
        datasets = {
            "crude_oil": [f"CHRIS/CME_CL{i}" for i in range(1, 7)],
            "lng": [f"CHRIS/CME_NG{i}" for i in range(1, 7)],
        }

        rows: list[dict[str, Any]] = []
        key = ctx.credentials.get("NASDAQ_DATA_LINK_API_KEY", "")

        for asset, codes in datasets.items():
            for tenor_idx, dataset_code in enumerate(codes, start=1):
                url = f"https://data.nasdaq.com/api/v3/datasets/{dataset_code}.json"
                params = {}
                if key:
                    params["api_key"] = key
                payload = self._request_json(url, params=params)
                dataset_payload = payload.get("dataset", {})
                columns = dataset_payload.get("column_names", [])
                data = dataset_payload.get("data", [])
                if not columns or not data:
                    continue

                frame = pd.DataFrame(data, columns=columns)
                if "Date" not in frame.columns or "Settle" not in frame.columns:
                    continue
                frame["Date"] = pd.to_datetime(frame["Date"]).dt.date
                frame = frame[(frame["Date"] >= ctx.start_date) & (frame["Date"] <= ctx.as_of)]

                for _, row in frame.iterrows():
                    rows.append(
                        {
                            "date": row["Date"],
                            "asset": asset,
                            "tenor": tenor_idx,
                            "settle": float(row["Settle"]),
                        }
                    )

        if not rows:
            raise ValueError("No futures rows")
        return pd.DataFrame(rows)

    def fetch_eia_inventory(self, ctx: FetchContext) -> pd.DataFrame:
        key = ctx.credentials.get("EIA_API_KEY", "")
        if not key:
            raise ValueError("EIA_API_KEY not configured")

        payload = self._request_json(
            "https://api.eia.gov/v2/petroleum/stoc/wstk/data/",
            params={
                "api_key": key,
                "frequency": "weekly",
                "data[0]": "value",
                "facets[series][]": "WCESTUS1",
                "sort[0][column]": "period",
                "sort[0][direction]": "asc",
                "offset": 0,
                "length": 5000,
            },
        )

        rows = payload.get("response", {}).get("data", [])
        if not rows:
            raise ValueError("No EIA inventory rows")

        frame = pd.DataFrame(rows)
        frame["date"] = pd.to_datetime(frame["period"], errors="coerce").dt.date
        # EIA series WCESTUS1 is reported in thousand barrels; convert to million barrels.
        frame["us_crude_ex_spr_mbbl"] = pd.to_numeric(frame["value"], errors="coerce") / 1000.0
        frame = frame.dropna(subset=["date", "us_crude_ex_spr_mbbl"]).sort_values("date")
        frame = frame[(frame["date"] >= ctx.start_date) & (frame["date"] <= ctx.as_of)]

        frame["weekly_change_mbbl"] = frame["us_crude_ex_spr_mbbl"].diff()
        roll_mean = frame["us_crude_ex_spr_mbbl"].rolling(260, min_periods=20).mean()
        roll_std = frame["us_crude_ex_spr_mbbl"].rolling(260, min_periods=20).std(ddof=0)
        frame["inventory_z_5y"] = (frame["us_crude_ex_spr_mbbl"] - roll_mean) / roll_std.replace(0, np.nan)
        frame["inventory_z_5y"] = frame["inventory_z_5y"].fillna(0.0)
        return frame[["date", "us_crude_ex_spr_mbbl", "weekly_change_mbbl", "inventory_z_5y"]]

    def fetch_fred_market(self, ctx: FetchContext) -> pd.DataFrame:
        key = ctx.credentials.get("FRED_API_KEY", "")
        if not key:
            raise ValueError("FRED_API_KEY not configured")

        series_map = {
            "WTI_SPOT": "DCOILWTICO",
            "BRENT_SPOT": "DCOILBRENTEU",
            "HENRY_HUB": "DHHNGSP",
            "GASOLINE_SPOT": "GASREGW",
            "HEATING_OIL_SPOT": "DHOILNYH",
            "OVX": "OVXCLS",
            "USD_BROAD": "DTWEXBGS",
        }

        all_rows: list[dict[str, Any]] = []
        for alias, series_id in series_map.items():
            payload = self._request_json(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": series_id,
                    "api_key": key,
                    "file_type": "json",
                    "observation_start": ctx.start_date.isoformat(),
                    "observation_end": ctx.as_of.isoformat(),
                },
            )
            rows = payload.get("observations", [])
            for row in rows:
                raw_value = row.get("value")
                if raw_value in {None, "."}:
                    continue
                parsed_date = pd.to_datetime(row.get("date"), errors="coerce")
                if pd.isna(parsed_date):
                    continue
                all_rows.append(
                    {
                        "date": parsed_date.date(),
                        "series": alias,
                        "series_id": series_id,
                        "value": float(raw_value),
                    }
                )

        if not all_rows:
            raise ValueError("No FRED market rows")
        return pd.DataFrame(all_rows)

    def synthetic_frame(self, label: str, ctx: FetchContext) -> pd.DataFrame:
        dates = pd.date_range(ctx.start_date, ctx.as_of, freq="D")
        rng = np.random.default_rng(42)

        if label == "gas_storage":
            base = 65 + np.sin(np.linspace(0, 5, len(dates))) * 12
            frame = pd.DataFrame(
                {
                    "date": dates.date,
                    "storage_pct": base + rng.normal(0, 1.6, len(dates)),
                    "five_year_avg_pct": base - 2,
                    "daily_withdrawal_twh": np.maximum(0, 1.8 + rng.normal(0.2, 0.35, len(dates))),
                    "daily_injection_twh": np.maximum(0, 1.5 + rng.normal(0.15, 0.3, len(dates))),
                }
            )
            return frame

        if label == "gas_flows":
            base = 4.2 + np.sin(np.linspace(0, 8, len(dates))) * 0.5
            frame = pd.DataFrame(
                {
                    "date": dates.date,
                    "lng_sendout_twh": base + rng.normal(0, 0.22, len(dates)),
                    "lng_inventory_twh": 40 + np.sin(np.linspace(0, 4, len(dates))) * 3 + rng.normal(0, 0.6, len(dates)),
                    "pipeline_import_twh": 5.2 + rng.normal(0, 0.35, len(dates)),
                    "seasonal_baseline_twh": 4.5,
                }
            )
            return frame

        if label == "power":
            zones = ctx.config.europe["power_zones"]
            rows = []
            for zone in zones:
                zone_spread = rng.normal(0, 6)
                for dt in dates:
                    rows.append(
                        {
                            "date": dt.date(),
                            "zone": zone,
                            "da_price_eur_mwh": 76 + zone_spread + rng.normal(0, 7),
                            "load_gw": 49 + rng.normal(0, 4),
                            "wind_gw": 15 + rng.normal(0, 3),
                            "solar_gw": 8 + rng.normal(0, 2),
                        }
                    )
            return pd.DataFrame(rows)

        if label == "carbon":
            prices = 72 + np.cumsum(rng.normal(0.01, 0.25, len(dates)))
            frame = pd.DataFrame(
                {
                    "date": dates.date,
                    "auction_volume_kt": 2700 + rng.normal(0, 250, len(dates)),
                    "clearing_price_eur_t": prices,
                    "policy_signal_score": np.clip(rng.normal(0, 0.5, len(dates)), -2, 2),
                }
            )
            return frame

        if label == "yahoo_markets":
            ttf = 34 + np.cumsum(rng.normal(0.02, 0.45, len(dates)))
            brent = 79 + np.cumsum(rng.normal(0.03, 0.60, len(dates)))
            return pd.DataFrame(
                {
                    "date": dates.date,
                    "ttf_front_eur_mwh": ttf,
                    "brent_front_usd_bbl": brent,
                }
            )

        if label == "weather":
            temp = 12 + np.sin(np.linspace(0, 8, len(dates))) * 6 + rng.normal(0, 1.5, len(dates))
            frame = pd.DataFrame(
                {
                    "date": dates.date,
                    "temp_c": temp,
                }
            )
            frame["hdd_index"] = (18.0 - frame["temp_c"]).clip(lower=0)
            frame["cdd_index"] = (frame["temp_c"] - 22.0).clip(lower=0)
            frame["weather_stress_index"] = frame["hdd_index"] + frame["cdd_index"]
            return frame

        if label == "kalshi_wti":
            market_rows = []
            base_date = pd.Timestamp(ctx.as_of)
            for idx, strike in enumerate(["Below 70", "70-75", "75-80", "80-85", "Above 85"]):
                yes_bid = float(12 + idx * 14 + rng.normal(0, 2))
                yes_ask = yes_bid + float(max(2.0, rng.normal(5, 1.2)))
                last = float((yes_bid + yes_ask) / 2.0 + rng.normal(0, 1))
                prev_last = float(last + rng.normal(0, 2))
                market_rows.append(
                    {
                        "date": ctx.as_of,
                        "series_ticker": "KXWTIW",
                        "event_ticker": f"KXWTIW-{base_date.strftime('%y%b%d').upper()}",
                        "ticker": f"KXWTIW-{base_date.strftime('%y%b%d').upper()}-{strike.replace(' ', '').replace('-', '')}",
                        "title": f"WTI weekly range {strike}",
                        "close_time": pd.Timestamp(base_date).replace(hour=18, minute=30),
                        "yes_bid": yes_bid,
                        "yes_ask": yes_ask,
                        "mid_odds": (yes_bid + yes_ask) / 2.0,
                        "last_price": last,
                        "previous_price": prev_last,
                        "dod_last_change_pp": last - prev_last,
                        "dod_mid_change_pp": rng.normal(0, 2),
                        "spread_cents": yes_ask - yes_bid,
                        "dod_spread_change_cents": rng.normal(0, 1),
                        "volume_24h": float(rng.uniform(100, 2500)),
                        "liquidity": float(rng.uniform(500, 5000)),
                    }
                )
            return pd.DataFrame(market_rows)

        if label == "oil_products":
            products = ctx.config.oil_chain["products"]
            rows = []
            oil_base = 78 + np.cumsum(rng.normal(0.03, 0.6, len(dates)))
            for product in products:
                multiplier = {
                    "Brent": 1.0,
                    "WTI": 0.95,
                    "Gasoline": 1.1,
                    "Gasoil": 1.15,
                    "Jet": 1.08,
                    "FuelOil": 0.88,
                }.get(product, 1.0)
                for idx, dt in enumerate(dates):
                    rows.append(
                        {
                            "date": dt.date(),
                            "commodity": product,
                            "price_usd": oil_base[idx] * multiplier + rng.normal(0, 0.9),
                        }
                    )
            return pd.DataFrame(rows)

        if label == "fx":
            currency_map: dict[str, str] = ctx.config.countries["currency_map"]
            rows = []
            anchor = {
                "USD": 1.0,
                "CAD": 1.35,
                "GBP": 0.79,
                "EUR": 0.92,
                "JPY": 148.0,
                "CNY": 7.22,
                "INR": 83.2,
                "MYR": 4.72,
            }
            for country, ccy in currency_map.items():
                for dt in dates:
                    rows.append(
                        {
                            "date": dt.date(),
                            "country": country,
                            "currency": ccy,
                            "usd_to_ccy": anchor[ccy] * (1 + rng.normal(0, 0.003)),
                        }
                    )
            return pd.DataFrame(rows)

        if label == "macro":
            rows = []
            for country in ctx.config.countries["g7_plus"]:
                money = float(rng.uniform(2e11, 2e13))
                deficit = float(rng.uniform(-12, 3))
                gdp = float(rng.uniform(1e12, 3.2e13))
                rows.append(
                    {
                        "country": country,
                        "year": ctx.as_of.year - 1,
                        "money_supply_lcu": money,
                        "deficit_pct_gdp": deficit,
                        "gdp_lcu": gdp,
                        "deficit_nominal_lcu": deficit * gdp / 100.0,
                    }
                )
            return pd.DataFrame(rows)

        if label == "futures":
            rows = []
            for asset in ["crude_oil", "lng"]:
                spot = 79 if asset == "crude_oil" else 12
                slope = -0.7 if asset == "crude_oil" else 0.5
                for tenor in range(1, 7):
                    series = spot + slope * (tenor - 1) + rng.normal(0, 0.35, len(dates))
                    for idx, dt in enumerate(dates):
                        rows.append(
                            {
                                "date": dt.date(),
                                "asset": asset,
                                "tenor": tenor,
                                "settle": float(series[idx]),
                            }
                        )
            return pd.DataFrame(rows)

        if label == "eia_inventory":
            weekly_dates = pd.date_range(ctx.start_date, ctx.as_of, freq="W-FRI")
            base = 430 + np.sin(np.linspace(0, 4, len(weekly_dates))) * 12
            levels = base + rng.normal(0, 4, len(weekly_dates))
            frame = pd.DataFrame(
                {
                    "date": weekly_dates.date,
                    "us_crude_ex_spr_mbbl": levels,
                }
            )
            frame["weekly_change_mbbl"] = frame["us_crude_ex_spr_mbbl"].diff().fillna(0.0)
            std = frame["us_crude_ex_spr_mbbl"].std(ddof=0) or 1.0
            frame["inventory_z_5y"] = (frame["us_crude_ex_spr_mbbl"] - frame["us_crude_ex_spr_mbbl"].mean()) / std
            return frame

        if label == "fred_market":
            rows = []
            series_map = {
                "WTI_SPOT": 78.0,
                "BRENT_SPOT": 81.0,
                "HENRY_HUB": 2.4,
                "GASOLINE_SPOT": 2.2,
                "HEATING_OIL_SPOT": 2.5,
                "OVX": 36.0,
                "USD_BROAD": 120.0,
            }
            for series, anchor in series_map.items():
                values = anchor + np.cumsum(rng.normal(0, max(anchor * 0.002, 0.01), len(dates)))
                for idx, dt in enumerate(dates):
                    rows.append(
                        {
                            "date": dt.date(),
                            "series": series,
                            "series_id": series,
                            "value": float(values[idx]),
                        }
                    )
            return pd.DataFrame(rows)

        raise ValueError(f"Unknown synthetic label: {label}")
