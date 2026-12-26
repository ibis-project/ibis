SELECT
  `t0`.`id`,
  ARRAY_REVERSE(
    ARRAY_AGG(IF(`t0`.`ids` IS NULL, NULL, STRUCT(`t0`.`ids` AS value)) IGNORE NULLS)
  )[safe_offset(0)].value AS `ids`,
  ARRAY_REVERSE(ARRAY_AGG(`t0`.`name` IGNORE NULLS))[safe_offset(0)] AS `name`
FROM `t` AS `t0`
GROUP BY
  1