-- Raw LLM ratings exported by the pipeline (one row per story x identity x dimension)
select
    cast(story_id as integer) as story_id,
    identity_id,
    model,
    dimension,
    cast(rating as integer)   as rating
from read_csv_auto('../data/results/ratings.csv', header = true)
