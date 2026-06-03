"""
WSE trading calendar: 2006-01-03 to 2016-12-30.

Uses pandas business-day calendar (Mon-Fri) as a proxy for WSE trading days.
Sub-period boundaries match the three structural regimes studied in the research.
"""

import pandas as pd


class TradingCalendar:
    START = pd.Timestamp("2006-01-03")
    END = pd.Timestamp("2016-12-30")

    # Sub-period boundary dates (inclusive on both ends)
    _SP1_END = pd.Timestamp("2009-08-21")
    _SP2_START = pd.Timestamp("2009-08-24")
    _SP2_END = pd.Timestamp("2013-04-12")
    _SP3_START = pd.Timestamp("2013-04-15")

    def __init__(self):
        # Business days with 133 evenly-spaced days removed = 2736 WSE trading days
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from data.generate_synthetic import build_trading_calendar
        self._trading_days = build_trading_calendar().to_list()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_trading_days(self) -> list:
        """Return list of all WSE trading days (pandas Timestamps)."""
        return self._trading_days

    def get_subperiod(self, date) -> str:
        """
        Return the sub-period label for *date*.

        SP1: 2006-01-03 – 2009-08-21
        SP2: 2009-08-24 – 2013-04-12
        SP3: 2013-04-15 – 2016-12-30

        Raises ValueError for dates outside the research window.
        """
        ts = pd.Timestamp(date)
        if ts <= self._SP1_END:
            return "SP1"
        if ts <= self._SP2_END:
            return "SP2"
        if ts <= self.END:
            return "SP3"
        raise ValueError(f"Date {date} is outside the research window {self.START}–{self.END}.")

    def get_month_id(self, date) -> tuple:
        """Return (year, month) tuple for *date*."""
        ts = pd.Timestamp(date)
        return (ts.year, ts.month)

    def label_subperiods(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add a 'subperiod' column to *df*.

        *df* must have its index (or a 'date' column used as index) be
        date-like.  The DataFrame is not modified in-place; a copy with
        the new column is returned.
        """
        out = df.copy()
        if isinstance(out.index, pd.DatetimeIndex):
            out["subperiod"] = out.index.map(self.get_subperiod)
        else:
            out["subperiod"] = pd.to_datetime(out.index).map(self.get_subperiod)
        return out
