select
    source_sha256,
    trading_date,
    industry,
    return_pct,
    0.10::double as weight,
    -0.10 * return_pct as loss_contribution
from {{ ref('stg_industry_returns') }}
