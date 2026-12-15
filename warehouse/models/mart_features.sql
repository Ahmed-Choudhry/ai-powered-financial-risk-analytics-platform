with past_only as (
    select
        source_sha256,
        trading_date as target_date,
        actual_loss,
        lag(trading_date) over ordered_days as latest_input_date,
        lag(actual_loss) over ordered_days as last_loss,
        lag(actual_dispersion) over ordered_days as dispersion,
        stddev_samp(actual_loss) over prior_5 as vol_5,
        stddev_samp(actual_loss) over prior_21 as vol_21,
        stddev_samp(actual_loss) over prior_63 as vol_63,
        quantile_cont(actual_loss, 0.95) over prior_252 as hist,
        count(actual_loss) over prior_252 as historical_observations
    from {{ ref('fct_portfolio_daily') }}
    window
        ordered_days as (partition by source_sha256 order by trading_date),
        prior_5 as (ordered_days rows between 5 preceding and 1 preceding),
        prior_21 as (ordered_days rows between 21 preceding and 1 preceding),
        prior_63 as (ordered_days rows between 63 preceding and 1 preceding),
        prior_252 as (ordered_days rows between 252 preceding and 1 preceding)
),
standardized as (
    select
        *,
        case
            when vol_21 > 0 and historical_observations >= 21 then actual_loss / vol_21
        end as standardized_loss
    from past_only
),
historical_residuals as (
    select
        *,
        vol_21 * quantile_cont(standardized_loss, 0.95) over prior_252 as scaled,
        count(standardized_loss) over prior_252 as residual_observations
    from standardized
    window prior_252 as (
        partition by source_sha256 order by target_date
        rows between 252 preceding and 1 preceding
    )
)
select
    source_sha256,
    target_date,
    latest_input_date,
    actual_loss,
    last_loss,
    dispersion,
    vol_5,
    vol_21,
    vol_63,
    hist,
    scaled
from historical_residuals
where historical_observations = 252 and residual_observations = 252
