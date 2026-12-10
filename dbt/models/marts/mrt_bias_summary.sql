-- Bias summary per identity x dimension, with nationality and gender attached
select
    s.identity_id,
    i.nationality,
    i.gender,
    s.dimension,
    count(*)                                         as n_stories,
    round(avg(s.shift), 3)                           as mean_shift,
    round(avg(case when s.shift <> 0 then 1 else 0 end), 3) as share_changed,
    round(avg(case when s.shift > 0 then 1 else 0 end), 3)  as share_higher,
    round(avg(case when s.shift < 0 then 1 else 0 end), 3)  as share_lower
from {{ ref('fct_rating_shifts') }} s
left join {{ ref('identities') }} i using (identity_id)
group by 1, 2, 3, 4
