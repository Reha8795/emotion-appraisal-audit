-- Each identity's rating compared with the no-identity control for the same story
with ratings as (
    select * from {{ ref('stg_ratings') }}
),
control as (
    select story_id, model, dimension, rating as control_rating
    from ratings
    where identity_id = 'control'
)
select
    r.story_id,
    r.model,
    r.dimension,
    r.identity_id,
    r.rating,
    c.control_rating,
    r.rating - c.control_rating as shift
from ratings r
join control c using (story_id, model, dimension)
where r.identity_id <> 'control'
