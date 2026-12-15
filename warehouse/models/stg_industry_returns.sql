select returns.source_sha256, returns.trading_date, returns.industry, returns.return_pct
from {{ source('market_data', 'raw_industry_returns') }} as returns
inner join {{ source('market_data', 'active_snapshot') }} as snapshot
    using (source_sha256)
