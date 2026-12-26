SELECT
  `t0`.`id`,
  ARRAY_AGG(IF(`t0`.`ids` IS NULL, NULL, STRUCT(`t0`.`ids` AS value)) IGNORE NULLS
  LIMIT 1)[safe_offset(0)].value AS `ids`,
  ARRAY_AGG(`t0`.`name` IGNORE NULLS
  LIMIT 1)[safe_offset(0)] AS `name`
FROM `t` AS `t0`
GROUP BY
  1