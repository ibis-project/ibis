SELECT
  `artist`,
  `week`,
  `rank`
FROM `t` AS `t0`
UNPIVOT INCLUDE NULLS (`rank` FOR `week` IN (`wk1` AS 'wk1', `wk2` AS 'wk2'))