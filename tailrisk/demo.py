"""Generate a reproducible, clearly labeled sample for offline demos and CI."""

from io import StringIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import pandas as pd

DEMO_SOURCE = "synthetic://tailrisk/demo-v1"
INDUSTRIES = "NoDur Durbl Manuf Enrgy HiTec Telcm Shops Hlth Utils Other".split()


def write_demo_zip(path: Path, *, seed: int = 20201215) -> Path:
    dates = pd.bdate_range("2000-01-03", "2025-12-31")
    rng = np.random.default_rng(seed)
    cycle = 0.75 + 0.2 * np.sin(np.arange(len(dates)) / 46)
    for start, end, volatility in [
        ("2008-09-01", "2009-04-30", 2.7),
        ("2020-02-21", "2020-04-30", 3.5),
        ("2022-01-03", "2022-12-30", 1.65),
    ]:
        cycle[(dates >= start) & (dates <= end)] *= volatility
    market = 0.032 + cycle * rng.standard_t(7, size=len(dates))
    sector_noise = rng.normal(0, 0.55, (len(dates), len(INDUSTRIES)))
    returns = market[:, None] * np.linspace(0.72, 1.28, len(INDUSTRIES)) + sector_noise
    frame = pd.DataFrame(returns, index=dates.strftime("%Y%m%d"), columns=INDUSTRIES)
    frame.loc["20200316"] = [-7.5, -13.4, -9.7, -15.1, -12.0, -8.7, -10.0, -7.1, -8.0, -11.8]
    payload = StringIO()
    payload.write("TailRisk synthetic demo. Business-day calendar and artificial returns.\n\n")
    payload.write("  Average Value Weighted Returns -- Daily\n")
    frame.to_csv(payload, float_format="%.4f", lineterminator="\n")
    payload.write("\n  Average Equal Weighted Returns -- Daily\n")
    frame.head(1).to_csv(payload, float_format="%.4f", lineterminator="\n")
    payload.write("\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    member = ZipInfo("10_Industry_Portfolios_Daily.csv", (2026, 1, 1, 0, 0, 0))
    # Keep the snapshot hash identical when examples move from Windows to Linux.
    member.create_system = 3
    member.compress_type = ZIP_STORED
    with ZipFile(path, "w") as archive:
        archive.writestr(member, payload.getvalue())
    return path
