with reconciliation as (
    select
        source_sha256,
        trading_date,
        sum(weight) as total_weight,
        sum(loss_contribution) as attributed_loss,
        -avg(return_pct) as equal_weight_loss
    from {{ ref('fct_contributions') }}
    group by source_sha256, trading_date
)
select *
from reconciliation
where abs(total_weight - 1.0) > 1e-9 or abs(attributed_loss - equal_weight_loss) > 1e-9
