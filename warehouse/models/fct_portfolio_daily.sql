select
    source_sha256,
    trading_date,
    sum(loss_contribution) as actual_loss,
    stddev_samp(return_pct) as actual_dispersion
from {{ ref('fct_contributions') }}
where trading_date >= date '2000-01-01'
group by source_sha256, trading_date
