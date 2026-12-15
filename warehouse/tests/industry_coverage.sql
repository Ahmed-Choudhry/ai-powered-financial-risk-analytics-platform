select source_sha256, trading_date
from {{ ref('stg_industry_returns') }}
group by source_sha256, trading_date
having count(*) <> 10
    or count(distinct industry) <> 10
    or count(*) filter (
        where industry not in ('NoDur', 'Durbl', 'Manuf', 'Enrgy', 'HiTec', 'Telcm',
            'Shops', 'Hlth', 'Utils', 'Other')
           or not isfinite(return_pct)
           or return_pct in (-99.99, -999)
    ) <> 0
