SELECT
  `t1`.`seq`,
  ARRAY(
    SELECT
      __ibis_param_x__
    FROM UNNEST(`t1`.`ibis_window_0`) AS __ibis_param_x__ WITH OFFSET AS __ibis_param_i__
    WHERE
      __ibis_param_x__ IS NOT NULL
    ORDER BY
      __ibis_param_i__
  ) AS `vals`,
  ARRAY(
    SELECT
      __ibis_param_x__
    FROM UNNEST(`t1`.`ibis_window_1`) AS __ibis_param_x__ WITH OFFSET AS __ibis_param_i__
    WHERE
      __ibis_param_x__ IS NOT NULL
    ORDER BY
      __ibis_param_i__
  ) AS `filtered`
FROM (
  SELECT
    `t0`.`seq`,
    `t0`.`v`,
    ARRAY_AGG(`t0`.`v`) OVER (ORDER BY `t0`.`seq` ASC ROWS BETWEEN 1 preceding AND CURRENT ROW) AS `ibis_window_0`,
    ARRAY_AGG(IF(`t0`.`v` > 2, `t0`.`v`, NULL)) OVER (ORDER BY `t0`.`seq` ASC ROWS BETWEEN 1 preceding AND CURRENT ROW) AS `ibis_window_1`
  FROM `readings` AS `t0`
) AS `t1`