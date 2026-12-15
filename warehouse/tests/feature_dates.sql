with prior_dates as (
    select source_sha256, trading_date,
        lag(trading_date) over (partition by source_sha256 order by trading_date) as prior_date
    from {{ ref('fct_portfolio_daily') }}
)
select features.source_sha256, features.target_date, features.latest_input_date, dates.prior_date
from {{ ref('mart_features') }} as features
left join prior_dates as dates
    on features.source_sha256 = dates.source_sha256
    and features.target_date = dates.trading_date
where dates.prior_date is distinct from features.latest_input_date
   or features.latest_input_date >= features.target_date
